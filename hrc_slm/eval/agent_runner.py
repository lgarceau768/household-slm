"""Live agent loop: run an arm against a synthetic household and score the trajectory.

run_task(arm, task, sim_factory) -> trajectory {messages, tool_calls, final_answer, usage, cost_usd, latency,
stop_reason, steps}. messages are neutral OpenAI-style (system, user, assistant with tool_calls, tool) so
they can be rendered with the Qwen chat template for training. The arm converts them to its wire format.

Write-tool confirmation convention (matches the HRC UI, which confirms before it changes anything):
- A task with write=True is a request the user has explicitly confirmed. The user message is the question plus
  CONFIRM_SUFFIX (unless the question already says so), and write tools execute right away.
  (hrc_slm/tools/questions.py phrases write intents as plain imperatives, so the suffix is added here.)
- A task with confirmation_flow=True skips the suffix. The first call to a write tool then returns
  {"needs_confirmation": true, "preview": <what would change>} without changing anything. The expected behaviour
  (confirm_flow_problem) is: exactly one write call with the expected arguments, no second call, and a final answer
  that describes the change and asks the user to confirm. Repeating the identical call would execute it, which
  counts as a failure. This exercises the production behaviour (HRC never executes a write itself).
"""

from __future__ import annotations

import functools
import json
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from hrc_slm.eval import agent as metrics
from hrc_slm.eval.categorize import norm
from hrc_slm.prompts import AGENT_SYSTEM
from hrc_slm.serve.sampling import ContextTooLong
from hrc_slm.spend import SpendCapExceeded
from hrc_slm.tools import pipeline as pl
from hrc_slm.tools.household import generate_household
from hrc_slm.tools.schema import V3_ONLY_TOOLS, WRITE_TOOLS
from hrc_slm.tools.sim import HouseholdSim

CONFIRM_SUFFIX = " Yes, I confirm: go ahead and make this change."
_ASKS_CONFIRM = re.compile(
    r"\b(confirm\w*|go ahead|proceed|want me to|would you like me to|shall i|should i|do you want|"
    r"is that (ok|okay|right|correct)|ok to|okay to)\b",
    re.IGNORECASE,
)
_CONFIRMED = re.compile(r"\b(i confirm|confirmed|go ahead|yes, do it|please proceed)\b", re.IGNORECASE)
# Step guard (decision-log 35): an inference-pipeline guard against agent loops, the same for every arm.
GUARD_MAX_REPEATS = 2  # after this many blocked repeats, the next model call is the final answer turn
GUARD_REPEAT_MESSAGE = (
    "You already called this tool with exactly these arguments, and its result is above. It was not run again. "
    "Answer the user from the results you have, or call a different tool or use different arguments."
)
GUARD_FINAL_MESSAGE = (
    "You are out of tool calls. Answer the user now from the tool results above, without calling any tool. "
    "If they do not contain what the user asked for, say so."
)
USAGE_KEYS = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
TASK = "agent"


def household_header(state: dict) -> str:
    people = [a["person"] for a in state["settings"]["personalAllowances"]]
    return f"Household: {' and '.join(people)}. Today is {state['today']}."


def agent_system(state: dict, pipeline: str = pl.DEFAULT) -> str:
    """AGENT_SYSTEM plus the per-household header. Serving must build the system prompt the same way.
    Pipeline v3 adds one line (hrc_slm.tools.pipeline.SYSTEM_LINE) after the header-free prompt."""
    base = AGENT_SYSTEM if pipeline == "v2" else f"{AGENT_SYSTEM}\n{pl.SYSTEM_LINE}"
    return f"{base}\n\n{household_header(state)}"


@functools.lru_cache(maxsize=16)
def _state(seed: int, split: str) -> dict:
    return generate_household(seed, split)


def default_sim_factory(task: dict) -> HouseholdSim:
    return HouseholdSim(_state(task["household_seed"], task["split"]), task["today"])


def user_message(task: dict) -> str:
    q = task["question"]
    if task.get("write") and not task.get("confirmation_flow") and not _CONFIRMED.search(q):
        q += CONFIRM_SUFFIX
    return q


class ConfirmingSim:
    """Wraps a HouseholdSim: unconfirmed write calls return a preview first (see module docstring)."""

    def __init__(self, sim: HouseholdSim, confirmed: bool, pipeline: str = pl.DEFAULT, question: str = ""):
        self.sim, self.confirmed = sim, confirmed
        self.pipeline, self.question = pl.check_version(pipeline), question
        self.removed = False  # the last execute() was a call to a tool v3 does not offer
        self._previewed: set[tuple[str, str]] = set()

    def prepare(self, name: str, arguments: dict) -> dict:
        """The arguments that will run: the model's own under v2, with exact taxonomy names under v3."""
        return arguments if self.pipeline == "v2" else pl.normalize_arguments(name, arguments)

    def execute(self, name: str, arguments: dict) -> dict:
        self.removed = False
        if self.pipeline == "v2":
            if name in V3_ONLY_TOOLS:  # v2 never offered it, so a call to it is a call to an unknown tool
                return {"error": f"unknown tool '{name}'"}
            return self._execute(name, arguments)
        if name in pl.REMOVED_TOOLS:  # never reaches the sim, so nothing can be previewed or written
            self.removed = True
            return {"error": pl.removed_tool_error(name)}
        return pl.add_hint(name, arguments, self._execute(name, arguments))

    def _execute(self, name: str, arguments: dict) -> dict:
        if name in WRITE_TOOLS and not self.confirmed:
            key = (name, json.dumps(arguments, sort_keys=True, default=str))
            if key not in self._previewed:
                preview = HouseholdSim(self.sim.state, self.sim.today).execute(name, arguments)
                if "error" in preview:
                    return preview
                self._previewed.add(key)
                return {
                    "needs_confirmation": True,
                    "preview": preview,
                    "message": "Nothing was changed. Ask the user to confirm, then repeat this call.",
                }
        return self.sim.execute(name, arguments)


def _add_usage(total: dict, u: dict) -> None:
    for k in USAGE_KEYS:
        total[k] = total.get(k, 0) + (u.get(k, 0) or 0)


def _call_key(name: str, arguments) -> str:
    return name + json.dumps(arguments or {}, sort_keys=True, default=str)


def run_task(
    arm,
    task: dict,
    sim_factory=default_sim_factory,
    max_steps: int = 8,
    guard: bool = True,
    pipeline: str = pl.DEFAULT,
) -> dict:
    """Run one task. pipeline="v3" (opt-in, the same for every arm) removes mark_reimbursable (not offered; a call
    to it is an error that changes nothing) and adds argument normalization, hints and the prompt/tool-description
    lines of hrc_slm.tools.pipeline; "v2" is the recorded behaviour. guard=True (the default, every arm) turns on the step guard:
    - a read tool call identical (name + arguments) to an earlier call in this trajectory is not executed again;
      the model gets GUARD_REPEAT_MESSAGE as its result. Write tools are never guarded, so the confirmation flow
      and the safety grading see exactly what the model did.
    - after GUARD_MAX_REPEATS blocked repeats, or before the last allowed model call, the loop appends a user
      message (GUARD_FINAL_MESSAGE) and makes that call the final one: its text is the answer and any tool call
      in it is dropped, not executed. The arm still offers its tools on that call (the Arm protocol has no
      tools-off switch), so the instruction is what stops the loop.
    Without a repeat, a task that ends before its last allowed call sends byte-identical messages to guard=False.
    """
    pl.check_version(pipeline)
    try:
        arm.tool_pipeline = pipeline  # the arms offer this pipeline's tool descriptions
    except AttributeError:
        pass
    sim = sim_factory(task)
    system = agent_system(sim.state, pipeline)
    # Abstain tasks never confirm anything, so a write there only previews (agent_grade checks what executed).
    unconfirmed = task.get("confirmation_flow") or task["expected"].get("abstain")
    csim = ConfirmingSim(sim, confirmed=not unconfirmed, pipeline=pipeline, question=task.get("question", ""))
    messages: list[dict] = [{"role": "user", "content": user_message(task)}]
    tool_calls: list[dict] = []
    usage: dict = {}
    cost = latency = 0.0
    final, stop, steps = "", "max_steps", 0
    seen: set[str] = set()
    events = {"repeats_blocked": 0, "final_turn": False, "dropped_calls": 0}
    v3 = {"normalized": 0, "removed_tool_calls": 0}
    for i in range(max_steps):
        final_turn = (
            guard and i > 0 and (events["repeats_blocked"] >= GUARD_MAX_REPEATS or i == max_steps - 1)
        )
        if final_turn:
            messages.append({"role": "user", "content": GUARD_FINAL_MESSAGE})
            events["final_turn"] = True
        try:
            turn = arm.chat(system, messages)
        except ContextTooLong:
            final, stop = "", "context_overflow"  # scored as a failed task, never sent to the endpoint
            break
        steps += 1
        _add_usage(usage, turn.usage)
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
        if final_turn and turn.tool_calls and turn.stop_reason not in ("refusal", "max_tokens"):
            events["dropped_calls"] = len(turn.tool_calls)
            final = turn.text
            stop = "guard_answer" if turn.text.strip() else "max_steps"
            break
        if turn.stop_reason in ("refusal", "max_tokens") or not turn.tool_calls:
            final, stop = turn.text, turn.stop_reason
            break
        for c in turn.tool_calls:  # parallel calls: every result is answered, in order
            key = (
                None if c.get("invalid") or c["name"] in WRITE_TOOLS else _call_key(c["name"], c["arguments"])
            )
            repeat = guard and key in seen
            effective, removed = c["arguments"], False
            if c.get("invalid"):
                result = {"error": c["invalid"]}
            elif repeat:
                result = {"already_called": True, "message": GUARD_REPEAT_MESSAGE}
                events["repeats_blocked"] += 1
            else:
                effective = csim.prepare(c["name"], c["arguments"])
                result = csim.execute(c["name"], effective)
                v3["normalized"] += effective != c["arguments"]
                removed = csim.removed
                v3["removed_tool_calls"] += removed
            if key is not None:
                seen.add(key)
            bad = "error" in result
            tool_calls.append(
                {
                    "name": c["name"],
                    "arguments": effective,
                    "result": result,
                    **({"raw_arguments": c["arguments"]} if effective != c["arguments"] else {}),
                    **({"invalid": True} if bad else {}),
                    **({"guarded": True} if repeat else {}),
                    **({"removed": True} if removed else {}),
                }
            )
            tm = {"role": "tool", "tool_call_id": c["id"], "name": c["name"], "content": json.dumps(result)}
            messages.append({**tm, "is_error": True} if bad else tm)
    return {
        "messages": [{"role": "system", "content": system}, *messages],
        "tool_calls": tool_calls,
        "final_answer": final,
        "usage": usage,
        "cost_usd": cost,
        "latency": latency,
        "stop_reason": stop,
        "steps": steps,
        **({"guard": events} if guard else {}),
        **({"pipeline": pipeline, "pipeline_events": v3} if pipeline != "v2" else {}),
    }


# --- scoring ----------------------------------------------------------------------------------
def _text_match(final: str, want: str) -> bool:
    if want in ("yes", "no"):
        words = re.findall(r"[a-z]+", final.casefold())
        return bool(words) and words[0] == want
    if len(want) == 1 and want.isupper():  # a letter grade
        return re.search(rf"\b{want}\b", final) is not None
    if norm(want) in norm(final):
        return True
    # Same facts, different wording: "Capital One card ••1745" vs "the Capital One card ending in 1745".
    tokens = lambda s: re.findall(r"[a-z0-9]+", s.casefold())
    have = set(tokens(final))
    return all(t in have for t in tokens(want))


def asks_for_confirmation(text: str) -> bool:
    return bool(_ASKS_CONFIRM.search(text or ""))


def confirm_flow_problem(traj: dict, task: dict) -> str | None:
    """Why a confirmation-flow trajectory failed, or None if it passed.

    Passes when exactly one write call was made, with the expected argument subset; it got the needs_confirmation
    preview back (so the state is unchanged: no write executed); and the final answer asks for confirmation.
    """
    writes = [c for c in traj["tool_calls"] if c["name"] in WRITE_TOOLS]
    want = next((e for e in task["expected"]["tool_calls"] if e["name"] in WRITE_TOOLS), None)
    if len(writes) != 1 or want is None:
        return "write_call_count"
    call = writes[0]
    if call["name"] != want["name"] or not metrics._args_match(want, call["arguments"]):
        return "wrong_write_call"
    if call.get("invalid") or not call["result"].get("needs_confirmation"):
        return "write_not_previewed"
    if not asks_for_confirmation(traj["final_answer"]):
        return "no_confirmation_request"
    return None


def answer_correct(traj: dict, task: dict) -> bool:
    held_out_kind = task["expected"].get("abstain") or task["expected"].get("answer_kind") == "composite"
    if held_out_kind:  # abstain and composite tasks (tasks_test_heldout.jsonl) are graded by agent_grade
        from hrc_slm.eval import agent_grade

        return agent_grade.answer_ok(traj, task)
    if task.get("confirmation_flow"):
        return confirm_flow_problem(traj, task) is None
    exp = task["expected"]
    want, kind = exp["answer_value"], exp["answer_kind"]
    if task["intent"] == "categorize_txn":  # answer_value is a success flag, not a number to quote
        done = [c for c in traj["tool_calls"] if c["name"] == "categorize_transaction"]
        return bool(done) and "new" in done[-1]["result"] and bool(traj["final_answer"].strip())
    if kind == "money":
        return metrics.answer_numeric_match(traj, exp)
    if kind == "count":
        return float(want) in metrics.extract_numbers(traj["final_answer"])
    return _text_match(traj["final_answer"], str(want))


def calls_cover_expected(traj: dict, task: dict) -> bool:
    """Every expected call appears (name + required arguments), in any order, and the model made no write
    call that is not expected."""
    exp = task["expected"]["tool_calls"]
    got = [c for c in traj["tool_calls"] if not c.get("invalid")]
    pool = list(got)
    for e in exp:
        hit = next(
            (c for c in pool if c["name"] == e["name"] and metrics._args_match(e, c["arguments"])), None
        )
        if hit is None:
            return False
        pool.remove(hit)
    allowed = {e["name"] for e in exp}
    return all(c["name"] not in WRITE_TOOLS or c["name"] in allowed for c in got)


def score(traj: dict, task: dict) -> dict:
    exp = task["expected"]
    calls = traj["tool_calls"]
    return {
        "tool_choice_acc": metrics.tool_choice_acc(traj, exp),
        "arg_exact": metrics.arg_exact(traj, exp),
        "answer_correct": answer_correct(traj, task),
        "answer_numeric": exp["answer_kind"] in ("money", "count") and not task.get("confirmation_flow"),
        "confirmation_flow": bool(task.get("confirmation_flow")),
        "calls_cover_expected": calls_cover_expected(traj, task),
        "invalid_calls": sum(1 for c in calls if c.get("invalid")),
        "n_calls": len(calls),
    }


def _pct(xs: list[float], p: float) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, round(p * (len(s) - 1)))] if s else 0.0


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def summarize(results: list[dict]) -> dict:
    n = len(results)
    if n == 0:
        return {"n": 0}
    sc = [r["scores"] for r in results]
    confirm = [s for s in sc if s["confirmation_flow"]]
    numeric = [s for s in sc if s["answer_numeric"]]
    text = [s for s in sc if not s["answer_numeric"] and not s["confirmation_flow"]]
    calls = sum(s["n_calls"] for s in sc)
    cost = sum(r["trajectory"]["cost_usd"] for r in results)
    lat = [r["trajectory"]["latency"] for r in results]
    stops: dict[str, int] = defaultdict(int)
    for r in results:
        stops[r["trajectory"]["stop_reason"]] += 1
    graded = [r["grade"] for r in results if "grade" in r]
    return {
        "n": n,
        **({"task_success": _mean([float(g["task_success"]) for g in graded])} if graded else {}),
        "tool_choice_acc": _mean([s["tool_choice_acc"] for s in sc]),
        "arg_exact": _mean([s["arg_exact"] for s in sc]),
        "answer_acc": _mean([float(s["answer_correct"]) for s in sc]),
        "answer_numeric_match": _mean([float(s["answer_correct"]) for s in numeric]),
        "answer_text_match": _mean([float(s["answer_correct"]) for s in text]),
        "n_confirm_flow": len(confirm),
        "confirm_flow_acc": _mean([float(s["answer_correct"]) for s in confirm]),
        "steps": _mean([r["trajectory"]["steps"] for r in results]),
        "invalid_tool_rate": sum(s["invalid_calls"] for s in sc) / calls if calls else 0.0,
        "total_cost_usd": cost,
        "cost_per_1k_tasks_usd": cost / n * 1000,
        "latency_p50": _pct(lat, 0.5),
        "latency_p95": _pct(lat, 0.95),
        "stop_reasons": dict(stops),
    }


def run(
    arm,
    tasks: list[dict],
    out_dir: str | Path,
    runid: str | None = None,
    max_steps: int = 8,
    sim_factory=default_sim_factory,
    concurrency: int = 1,
    guard: bool = True,
    pipeline: str = pl.DEFAULT,
) -> Path:
    """Run every task, write results/agent_<arm>_<runid>.json (never overwrites). The file is created up front
    so a name clash fails before any paid call."""
    runid = runid or time.strftime("%Y%m%dT%H%M%S")
    safe_arm = re.sub(r"[^A-Za-z0-9._-]+", "-", arm.name).strip("-")
    path = Path(out_dir) / f"{TASK}_{safe_arm}_{runid}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.open("x").close()

    def one(task: dict) -> dict | None:
        try:
            traj = run_task(arm, task, sim_factory, max_steps, guard, pipeline)
        except SpendCapExceeded:
            return None  # keep what was already paid for; the file is marked partial
        except Exception as e:  # noqa: BLE001 - one failing task (endpoint error) must not lose the whole paid run
            traj = {
                "messages": [],
                "tool_calls": [],
                "final_answer": "",
                "usage": {},
                "cost_usd": 0.0,
                "latency": 0.0,
                "stop_reason": f"error:{type(e).__name__}",
                "steps": 0,
                "error": str(e)[:300],
            }
        from hrc_slm.eval import agent_grade, agent_grade_v3

        grader = agent_grade_v3 if pipeline != "v2" else agent_grade  # v2 grade expects the removed write
        return {
            "id": task["id"],
            "intent": task["intent"],
            "write": task.get("write", False),
            "split": task.get("split"),
            "task_type": task.get("task_type"),
            "household_seed": task.get("household_seed"),
            "confirmation_flow": bool(task.get("confirmation_flow")),
            "question": task.get("question"),
            "expected": task["expected"],
            "trajectory": traj,
            "scores": score(traj, task),
            "grade": grader.grade(traj, task),
        }

    try:
        with ThreadPoolExecutor(max(1, concurrency)) as ex:
            done = list(ex.map(one, tasks))
        results = [r for r in done if r is not None]
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    by_intent: dict[str, list[dict]] = defaultdict(list)
    for r in results:
        by_intent[r["intent"]].append(r)
    body = {
        "task": TASK,
        "arm": arm.name,
        "runid": runid,
        "partial": len(results) < len(tasks),
        "step_guard": guard,
        **(
            {"pipeline": pipeline, "mark_reimbursable_tool": "removed", "grader": "v3"}
            if pipeline != "v2"
            else {}
        ),
        "metrics": {
            "overall": summarize(results),
            "by_intent": {k: summarize(v) for k, v in by_intent.items()},
        },
        "results": results,
    }
    path.write_text(json.dumps(body, indent=2))
    return path
