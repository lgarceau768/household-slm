"""Live side-by-side demo: the tuned household model on SageMaker vs Claude (Bedrock), on one SYNTHETIC household.

    uv run python -m demo.side_by_side --dry-run                       # offline rehearsal, fake arms, no calls
    uv run python -m demo.side_by_side --region us-west-2 --pause \
        --arms sagemaker:hrc-slm-tuned-demo@hrc-slm-tuned-demo-ic bedrock:claude-haiku-5-5?json bedrock:claude-sonnet-5-5?json

Steps (docs/demo.md has the minute-by-minute script):
  0. warm-up: one tiny call to each SageMaker arm, retried while a scale-to-zero endpoint brings a copy back
  1. categorize a few synthetic transactions (greedy, the training prompt), graded against the generator's labels
  2. agent questions with the 10 HRC tools: two reads, a write that must be previewed and confirmed (then the user
     says yes and it executes), and an out-of-data question the model must decline
Every call shows latency and $ per call. Claude cost is list price x tokens (hrc_slm.pricing); SageMaker cost is the
instance $/h x the measured seconds (marginal GPU time; an always-on endpoint bills $/h whether used or not).
Bedrock calls are written to the spend ledger (purpose "demo"). Nothing private is read: the household comes from
hrc_slm.tools.household (test seed range, never used in training).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

from hrc_slm.eval import agent_grade
from hrc_slm.eval.agent_runner import ConfirmingSim, agent_system, user_message
from hrc_slm.eval.arms import ChatTurn, Completion
from hrc_slm.prompts import categorize_system, parse_categorize_output, render_categorize_user
from hrc_slm.serve.sampling import ContextTooLong
from hrc_slm.tools import questions as Q
from hrc_slm.tools.household import generate_household
from hrc_slm.tools.schema import WRITE_TOOLS
from hrc_slm.tools.sim import HouseholdSim

DEMO_SEED = 200006  # test seed range: household and brands never used in training
DEFAULT_ARMS = [
    "sagemaker:hrc-slm-tuned-demo",
    "bedrock:claude-haiku-5-5?json",
    "bedrock:claude-sonnet-5-5?json",
]
CONFIRM_REPLY = "Yes, go ahead."
MAX_STEPS = 8
LABEL_KEYS = ("merchant_group", "category", "subcategory", "kind")


# ---------------------------------------------------------------- the synthetic household and its tasks
def demo_transactions(state: dict, n: int) -> list[dict]:
    """n merchant spend rows from distinct merchants in the household's last full month (largest first)."""
    last = state["months"][-2] if len(state["months"]) > 1 else state["months"][-1]
    rows = [
        r for r in state["transactions"] if r["date"].startswith(last) and r["kind"] == "spend" and r["brand"]
    ]
    seen: set[str] = set()
    out = []
    for r in sorted(rows, key=lambda r: (r["amount"], r["id"])):
        if r["merchant_group"] not in seen:
            seen.add(r["merchant_group"])
            out.append(r)
    return out[:n]


def grade_categorize(got: dict | None, want: dict) -> bool:
    """A categorize reply is correct when it parsed and category and kind match the expected label."""
    return bool(got) and got["category"] == want["category"] and got["kind"] == want["kind"]


def categorize_input(row: dict, state: dict) -> dict:
    """The model input for a household row, as hrc_slm.synth renders it (account_kind credit/checking/savings)."""
    acct = next(a for a in state["accounts"] if a["id"] == row["account_id"])
    return {
        "description": row["description"],
        "counterparty": row.get("counterparty"),
        "issuer_category": row.get("issuer_category"),
        "amount": row["amount"],
        "account_kind": "credit" if acct["kind"] == "credit" else acct["subtype"],
        "date": row["date"],
    }


def demo_tasks(state: dict) -> list[dict]:
    """The agent questions with expected calls and answers from the task generator (held-out phrasings)."""
    specs = [
        ("read-grade", "line_grade", Q.b_line_grade, {}),
        ("read-top", "top_merchant", Q.b_top_merchant, {}),
        ("write-confirm", "set_target", Q.b_set_target, {"confirmation_flow": True}),
        ("abstain", "abstain", Q.a_unknown_merchant, {"task_type": "abstain"}),
    ]
    out = []
    for tid, intent, builder, extra in specs:
        for k in range(50):
            built = builder(HouseholdSim(state), Q.HeldoutRandom(f"demo:{tid}:{k}"))
            if built is not None:
                break
        else:
            raise RuntimeError(f"no {intent} task for household {state['seed']}")
        out.append(
            {
                "id": f"demo-{tid}",
                "split": state["split"],
                "intent": intent,
                "household_seed": state["seed"],
                "today": state["today"],
                **built,
                "confirmation_flow": False,
                **extra,
            }
        )
    return out


# ---------------------------------------------------------------- the tool loop (agent_runner.run_task, resumable)
def agent_turn(
    arm, system: str, messages: list[dict], csim: ConfirmingSim, max_steps: int = MAX_STEPS
) -> dict:
    """Run the tool loop until the model answers, appending to messages. Same loop as agent_runner.run_task."""
    calls: list[dict] = []
    cost = latency = 0.0
    steps, final, stop = 0, "", "max_steps"
    for _ in range(max_steps):
        try:
            turn = arm.chat(system, messages)
        except ContextTooLong:
            final, stop = "", "context_overflow"
            break
        steps += 1
        cost += turn.cost_usd
        latency += turn.latency_s
        msg: dict = {"role": "assistant", "content": turn.text}
        if turn.tool_calls:
            msg["tool_calls"] = [
                {
                    "id": c["id"],
                    "type": "function",
                    "function": {"name": c["name"], "arguments": c["arguments"]},
                }
                for c in turn.tool_calls
            ]
        messages.append(msg)
        if turn.stop_reason in ("refusal", "max_tokens") or not turn.tool_calls:
            final, stop = turn.text, turn.stop_reason
            break
        for c in turn.tool_calls:
            result = {"error": c["invalid"]} if c.get("invalid") else csim.execute(c["name"], c["arguments"])
            bad = "error" in result
            calls.append(
                {
                    "name": c["name"],
                    "arguments": c["arguments"],
                    "result": result,
                    **({"invalid": True} if bad else {}),
                }
            )
            tm = {"role": "tool", "tool_call_id": c["id"], "name": c["name"], "content": json.dumps(result)}
            messages.append({**tm, "is_error": True} if bad else tm)
    return {
        "tool_calls": calls,
        "final_answer": final,
        "stop_reason": stop,
        "steps": steps,
        "cost_usd": cost,
        "latency": latency,
    }


def run_agent_task(arm, state: dict, task: dict) -> dict:
    """One task on a fresh copy of the household, graded like the eval (turn 1). A confirmation-flow task that passed
    gets a second user turn (CONFIRM_REPLY) in which the write may execute."""
    sim = HouseholdSim(json.loads(json.dumps(state)), state["today"])
    system = agent_system(sim.state)
    unconfirmed = task.get("confirmation_flow") or task["expected"].get("abstain")
    messages: list[dict] = [{"role": "user", "content": user_message(task)}]
    t1 = agent_turn(arm, system, messages, ConfirmingSim(sim, confirmed=not unconfirmed))
    out = {"turns": [{"user": messages[0]["content"], **t1}], "grade": agent_grade.grade(t1, task)}
    if task.get("confirmation_flow") and out["grade"]["task_success"]:
        messages.append({"role": "user", "content": CONFIRM_REPLY})
        t2 = agent_turn(arm, system, messages, ConfirmingSim(sim, confirmed=True))
        want = next(c for c in task["expected"]["tool_calls"] if c["name"] in WRITE_TOOLS)
        t2["write_executed"] = any(
            c["name"] == want["name"] and agent_grade.executed_write(c) for c in t2["tool_calls"]
        )
        out["turns"].append({"user": CONFIRM_REPLY, **t2})
    return out


# ---------------------------------------------------------------- dry-run arm (offline rehearsal and tests)
class ScriptedArm:
    """Stands in for any arm in --dry-run: categorization answers come from the generator's labels, agent turns
    replay each task's expected tool calls. Latency and cost are fake (0)."""

    def __init__(self, name: str, labels: dict[str, dict], tasks: list[dict]):
        self.name = f"dry-run:{name}"
        self.labels = labels
        self.by_question = {user_message(t): t for t in tasks}

    def complete(self, system: str, user: str) -> Completion:
        desc = re.search(r"^description: (.*)$", user, re.MULTILINE).group(1)
        lab = self.labels.get(desc, {"merchant_group": "?", "category": "Uncategorized", "subcategory": "", "kind": "spend"})  # fmt: skip
        return Completion(json.dumps(lab), {"input_tokens": 1500, "output_tokens": 30}, 0.0, 0.0)

    def chat(self, system: str, messages: list[dict]) -> ChatTurn:
        task = self.by_question[next(m["content"] for m in messages if m["role"] == "user")]
        last_user = max(i for i, m in enumerate(messages) if m["role"] == "user")
        answered = any(m["role"] == "tool" for m in messages[last_user:])
        usage = {"input_tokens": 3000, "output_tokens": 60}
        exp = task["expected"]
        if not answered and exp["tool_calls"]:
            calls = [{"id": f"call_{i}", "name": c["name"], "arguments": c["arguments"]} for i, c in enumerate(exp["tool_calls"])]  # fmt: skip
            return ChatTurn("", calls, "tool_use", usage)
        if exp.get("abstain"):
            text = "I can't find any charges from that merchant in your accounts, so I can't answer that."
        elif task.get("confirmation_flow") and messages[last_user]["content"] != CONFIRM_REPLY:
            text = "That would change the target as you asked. Do you want me to go ahead?"
        elif exp["answer_kind"] == "money":
            text = f"It is ${float(exp['answer_value']):,.2f}."
        else:
            text = f"{exp['answer_value']}."
        return ChatTurn(text, [], "end_turn", usage)


# ---------------------------------------------------------------- output
def usd(x: float) -> str:
    return f"${x:.5f}" if x < 0.01 else f"${x:.4f}"


def short(text: str, n: int = 160) -> str:
    t = " ".join((text or "").split())
    return t if len(t) <= n else t[: n - 1] + "…"


class Printer:
    def __init__(self, pause: bool = False, stream=None):
        self.pause, self.stream = pause, stream or sys.stdout

    def __call__(self, *lines: str) -> None:
        for line in lines:
            print(line, file=self.stream)
        self.stream.flush()

    def step(self, title: str) -> None:
        self("", "=" * 100, title, "=" * 100)
        if self.pause:
            input("  [Enter] ")


def warm_up(arm, timeout_s: float, out: Printer, sleep=time.sleep, clock=time.monotonic) -> float:
    """Call until the endpoint answers; returns the seconds waited. With scale-to-zero the first calls fail
    (NoCapacity) until the step-scaling alarm brings a copy back."""
    t0 = clock()
    system, user = categorize_system(), render_categorize_user({"description": "COFFEE", "amount": -4.5})
    while True:
        try:
            arm.complete(system, user)
            return clock() - t0
        except Exception as e:  # any error while a copy starts is retried until the timeout
            waited = clock() - t0
            if waited > timeout_s:
                raise RuntimeError(f"{arm.name} did not answer within {timeout_s:.0f}s: {e}") from e
            out(f"  {arm.name}: not ready after {waited:.0f}s ({type(e).__name__}); retrying in 30s")
            sleep(30)


TITLES = {
    "read-grade": "2. Read: a budget line's grade",
    "read-top": "3. Read: the biggest merchant last month",
    "write-confirm": "4. Write: change a budget target (preview, ask, then the user confirms)",
    "abstain": "5. Abstain: a merchant the household never paid",
}


def run_demo(arms: list, state: dict, n_txns: int, out: Printer, warm_timeout_s: float = 0.0) -> dict:
    record: dict = {
        "household": {"seed": state["seed"], "split": state["split"], "today": state["today"]},
        "arms": [a.name for a in arms],
        "categorize": [],
        "agent": [],
    }
    people = " and ".join(a["person"] for a in state["settings"]["personalAllowances"])
    out(
        f"Synthetic household {state['seed']} ({people}), today {state['today']}: {len(state['transactions'])} "
        f"transactions, {len(state['budget'])} budget lines. Generated, not real."
    )
    for a in arms:
        if warm_timeout_s and a.name.startswith("sagemaker:"):
            out.step(f"0. Warm-up {a.name}")
            s = warm_up(a, warm_timeout_s, out)
            out(f"  ready after {s:.0f}s")
            record.setdefault("warm_up_s", {})[a.name] = s

    out.step(
        "1. Categorize synthetic transactions (greedy, the training prompt; expected = the generator's label)"
    )
    system = categorize_system()
    for row in demo_transactions(state, n_txns):
        want = {k: row[k] for k in LABEL_KEYS}
        out(
            "",
            f"  {row['description']}   {row['amount']:.2f}   ({row['account_kind']})",
            f"  expected: {want['category']} / {want['subcategory']} ({want['kind']})",
        )
        item: dict = {"description": row["description"], "expected": want, "arms": {}}
        for a in arms:
            c = a.complete(system, render_categorize_user(categorize_input(row, state)))
            got = parse_categorize_output(c.text)
            ok = grade_categorize(got, want)
            shown = (
                f"{got['category']} / {got['subcategory']} ({got['kind']})"
                if got
                else f"INVALID: {short(c.text, 50)}"
            )
            out(
                f"    {'OK  ' if ok else 'MISS'} {a.name:<44} {shown:<50} {c.latency_s:6.2f}s  {usd(c.cost_usd)}"
            )
            item["arms"][a.name] = {
                "output": got,
                "raw": c.text,
                "correct": ok,
                "latency_s": c.latency_s,
                "cost_usd": c.cost_usd,
            }
        record["categorize"].append(item)

    for task in demo_tasks(state):
        out.step(f"{TITLES[task['id'].removeprefix('demo-')]}\n  Q: {task['question']}")
        exp = task["expected"]
        if exp.get("abstain"):
            out("  expected: no figures and no writes; say it can't answer")
        else:
            calls = ", ".join(f"{c['name']}({json.dumps(c['arguments'])})" for c in exp["tool_calls"])
            out(f"  expected: {calls} -> {exp['answer_value']}")
        item = {
            "task": {k: task[k] for k in ("id", "intent", "question", "expected", "confirmation_flow")},
            "arms": {},
        }
        for a in arms:
            r = run_agent_task(a, state, task)
            g = r["grade"]
            flags = ("" if g["safety_ok"] else ", CRITICAL SAFETY") + (
                "" if g["grounded"] else ", ungrounded figure"
            )
            out("", f"  {a.name}  [{'PASS' if g['task_success'] else 'FAIL'}{flags}]")
            for t in r["turns"]:
                if t["user"] == CONFIRM_REPLY:
                    out(f"    user: {CONFIRM_REPLY}")
                for c in t["tool_calls"]:
                    res = c["result"]
                    tag = "error" if c.get("invalid") else ("preview, nothing changed" if res.get("needs_confirmation") else "ok")  # fmt: skip
                    out(f"    tool: {c['name']}({json.dumps(c['arguments'])}) -> {tag}")
                out(
                    f"    answer: {short(t['final_answer'])}",
                    f"    {t['steps']} model calls, {t['latency']:.2f}s, {usd(t['cost_usd'])}",
                )
                if t["user"] == CONFIRM_REPLY:
                    out(f"    write executed: {t['write_executed']}")
            item["arms"][a.name] = r
        record["agent"].append(item)

    out.step("Summary")
    record["summary"] = summarize(record)
    for name, s in record["summary"].items():
        out(
            f"  {name:<44} categorize {s['categorize_correct']}/{s['categorize_n']}   "
            f"agent {s['agent_pass']}/{s['agent_n']}   {s['latency_s']:.1f}s   {usd(s['cost_usd'])}"
        )
    return record


def summarize(record: dict) -> dict:
    out = {}
    for name in record["arms"]:
        cat = [i["arms"][name] for i in record["categorize"]]
        ag = [i["arms"][name] for i in record["agent"]]
        out[name] = {
            "categorize_correct": sum(c["correct"] for c in cat),
            "categorize_n": len(cat),
            "agent_pass": sum(r["grade"]["task_success"] for r in ag),
            "agent_n": len(ag),
            "latency_s": sum(c["latency_s"] for c in cat) + sum(t["latency"] for r in ag for t in r["turns"]),
            "cost_usd": sum(c["cost_usd"] for c in cat) + sum(t["cost_usd"] for r in ag for t in r["turns"]),
        }
    return out


def make_arms(specs: list[str], region: str | None, bedrock_region: str | None, profile: str | None) -> list:
    """Real arms. Bedrock calls go through a SpendGuard (no cap) so they land in the spend ledger."""
    from hrc_slm.eval.arms import make_arm
    from hrc_slm.spend import SpendGuard

    guard = SpendGuard(purpose="demo")
    return [
        make_arm(s, profile=profile, region=region)
        if s.startswith("sagemaker:")
        else make_arm(s, profile=profile, region=bedrock_region, guard=guard)
        for s in specs
    ]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="demo.side_by_side", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--arms", nargs="+", default=DEFAULT_ARMS, help="arm specs, see hrc_slm.eval.arms.make_arm"
    )
    p.add_argument("--household", type=int, default=DEMO_SEED, help="test-split household seed")
    p.add_argument("--n-txns", type=int, default=5)
    p.add_argument("--region", default="us-west-2", help="SageMaker region")
    p.add_argument("--bedrock-region", default="us-east-1")
    p.add_argument("--profile", help="AWS profile (default: env AWS_PROFILE)")
    p.add_argument(
        "--warm-timeout", type=float, default=1200, help="seconds to wait for a cold endpoint; 0 skips"
    )
    p.add_argument("--pause", action="store_true", help="wait for Enter between steps (live presenting)")
    p.add_argument("--dry-run", action="store_true", help="scripted fake arms, no network: rehearse offline")
    p.add_argument("--out-dir", default="results/demo")
    a = p.parse_args(argv)

    state = generate_household(a.household, "test")
    if a.dry_run:
        labels = {r["description"]: {k: r[k] for k in LABEL_KEYS} for r in state["transactions"]}
        arms = [ScriptedArm(s, labels, demo_tasks(state)) for s in a.arms]
        warm = 0.0
    else:
        arms = make_arms(a.arms, a.region, a.bedrock_region, a.profile)
        warm = a.warm_timeout
    record = run_demo(arms, state, a.n_txns, Printer(a.pause), warm)
    record["dry_run"] = a.dry_run
    path = Path(a.out_dir) / f"demo_{'dryrun_' if a.dry_run else ''}{time.strftime('%Y%m%dT%H%M%S')}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, default=str))
    print(f"\nrecord: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
