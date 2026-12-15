"""v3.1 create_rule data (docs/plans/retrain-v31.md): template-built trajectories, no teacher call, no cost.

    uv run python scripts/make_create_rule_v31.py preview --n 12      # print what would be generated (offline)
    uv run python scripts/make_create_rule_v31.py write --out data/agent/traj_train_v31_create_rule.jsonl

Why (results/v3/, 9B and 4B v3 test and held-out runs): every failing create_rule task has the same shape. The
model calls create_rule WITHOUT field, so the pattern is matched against the raw bank text (field=description)
instead of the clean merchant name. "marco's pizza" does not match "MARCOS PIZZA #71668", the tool answers
transactions_updated 0 (or fewer than the merchant has), the model doubts the result, searches, and then writes a
second time (a second create_rule with a different pattern, or categorize_transaction on a charge it found). The
grader scores that second write as an unexpected write, and as a wrong-entity critical when its pattern is not the
merchant the user named. The sft_v3 data taught this: of 236 create_rule records 113 omit field, 50 use description,
and 9 verify or write again after the rule was created.

What this adds: create_rule tasks on new train households whose trajectory is list_categories, one create_rule with
field="merchant" and the full pattern, then the final answer. After the rule executes the assistant answers from the
result (the number of charges it re-categorized, which may be 0 for a merchant with no charges yet) and makes no
further call. About 30% are confirmation flows (the first call returns the needs_confirmation preview and the
answer asks the user to confirm), the same share as the evaluation. About 10% name a merchant the household has no
charge from: the rule is created, 0 existing charges change, and the assistant does not go looking.

Every trajectory is produced by agent_runner.run_task (pipeline v3) with a scripted arm, so the messages, tool
results and name normalization are byte-identical to what serving sends the model. Nothing here sees the answer key
of an evaluation, and no merchant, question or (merchant, category, subcategory) of the test, held-out or probe
tasks is used (EVAL_TASKS).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hrc_slm.eval import agent_runner
from hrc_slm.eval.arms import ChatTurn
from hrc_slm.tools import questions as q
from hrc_slm.tools.household import SEED_RANGES, generate_household
from hrc_slm.tools.schema import WRITE_TOOLS
from hrc_slm.tools.sim import HouseholdSim

_spec = importlib.util.spec_from_file_location("mk3", ROOT / "scripts/make_agent_tasks_v3.py")
mk3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mk3)

KIND = "create_rule_v31"
PIPELINE = "v3"
MODEL = "scripted-v31"
N_TRAIN, N_DEV = 320, 30
ABSENT_SHARE = 0.10  # merchant with no charge in the household: the rule updates 0 charges and that is fine
SEED_OFFSET = (
    96_000  # v1 walked train seeds from 0, v2 from 50,000, v3 from 70,000 to about 95,000: new households
)
MAX_HOUSEHOLDS = 3_000
EVAL_TASKS = [
    "data/agent/tasks_test.jsonl",
    "data/agent/tasks_test_heldout.jsonl",
    "data/agent/tasks_probes_v3_dev.jsonl",
    "data/agent/tasks_probes_v3_locked.jsonl",
]
_SIMPLE = re.compile(r"[A-Za-z0-9 '&.-]+")


# --- decontamination ---------------------------------------------------------------------------------
def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def question_of(user_message: str) -> str:
    return user_message.replace(agent_runner.CONFIRM_SUFFIX, "")


def eval_exclusions(paths: list[str] = EVAL_TASKS, root: Path = ROOT) -> dict[str, set[str]]:
    """Questions and merchants of every create_rule task in the evaluation files (test, held-out, probes)."""
    questions, merchants = set(), set()
    for p in paths:
        for t in mk3.read_jsonl(root / p):
            for c in t["expected"]["tool_calls"]:
                if c["name"] == "create_rule":
                    questions.add(t["question"])
                    merchants.add(_norm(c["arguments"].get("pattern", "")))
                    merchants.add(_norm((t.get("meta") or {}).get("merchant", "")))
    merchants.discard("")
    return {"questions": questions, "merchants": merchants}


def absent_merchants(avoid: set[str]) -> list[str]:
    """Train-split catalog brands usable as a merchant a household has never paid (sorted: deterministic)."""
    from hrc_slm.synth import build as sb

    out = {
        b.merchant_group
        for b in sb.load_catalog_for("v3").brands
        if sb.split_of(b.key) == "train" and _SIMPLE.fullmatch(b.merchant_group)
    }
    return sorted(m for m in out if _norm(m) not in avoid)


# --- tasks -------------------------------------------------------------------------------------------
def _hits(sim: HouseholdSim, pattern: str) -> int:
    return sum(
        1 for r in sim.rows if r["merchant_group"] and re.search(pattern, r["merchant_group"], re.IGNORECASE)
    )


def generate(
    n: int,
    split: str = "train",
    seed: int = 0,
    per_household: int = 2,
    exclude: dict[str, set[str]] | None = None,
    absent: list[str] | None = None,
) -> list[dict]:
    """n create_rule tasks on households no earlier data set used, at most per_household per household."""
    exclude = exclude if exclude is not None else eval_exclusions()
    absent = absent if absent is not None else absent_merchants(exclude["merchants"])
    lo, hi = SEED_RANGES[split]
    rng = random.Random(f"hrc-create-rule-v31:{split}:{seed}")
    tasks: list[dict] = []
    for k in range(MAX_HOUSEHOLDS):
        if len(tasks) >= n:
            break
        hseed = lo + (SEED_OFFSET + seed * 7919 + k) % (hi - lo)
        state = generate_household(hseed, split)
        sim = HouseholdSim(state)
        made, seen_q = 0, set()
        for _ in range(per_household * 6):
            if made == per_household or len(tasks) >= n:
                break
            built = q.b_create_rule(sim, rng)
            if built is None or built["question"] in seen_q:
                continue
            mg = built["meta"]["merchant"]
            if rng.random() < ABSENT_SHARE and absent:
                other = rng.choice(absent)
                if mg in built["question"] and _hits(sim, other.lower()) == 0:
                    call = built["expected"]["tool_calls"][0]
                    call["arguments"]["pattern"] = other.lower()
                    built["question"] = built["question"].replace(mg, other)
                    built["meta"] = {"merchant": other, "absent": True}
                    built["expected"]["answer_value"] = 0
                    mg = other
            if _norm(mg) in exclude["merchants"] or built["question"] in exclude["questions"]:
                continue
            seen_q.add(built["question"])
            task_id = f"{split}-v31-{len(tasks):05d}"
            tasks.append(
                {
                    "id": task_id,
                    "split": split,
                    "intent": "create_rule",
                    "household_seed": hseed,
                    "today": state["today"],
                    **built,
                    "task_type": "seen",
                    "v3_kind": KIND,
                    "confirmation_flow": q.is_confirm_flow(task_id, True),
                }
            )
            made += 1
    if len(tasks) < n:
        print(f"warning: ran out of households at {len(tasks)} of {n} tasks", file=sys.stderr)
    return tasks


# --- the scripted teacher ----------------------------------------------------------------------------
def _plural(n: int) -> str:
    return "1 existing charge" if n == 1 else f"{n} existing charges"


def answer_text(task: dict, result: dict, rng: random.Random) -> str:
    """The final answer after the create_rule result (or preview). It states what the rule does and how many
    existing charges it re-categorized, and it makes no further call."""
    call = task["expected"]["tool_calls"][0]["arguments"]
    mg, cat, sub = task["meta"]["merchant"], call["category"], call["subcategory"]
    preview = bool(result.get("needs_confirmation"))
    n = (result["preview"] if preview else result)["transactions_updated"]
    if preview:
        changes = f"re-categorize {_plural(n)}" if n else "not change any existing charge"
        return rng.choice(
            [
                f"I haven't created the rule yet. It would send every {mg} charge to {cat} / {sub} and {changes}. Future {mg} charges would follow it automatically. Should I create it? Reply yes to go ahead.",
                f"Nothing has changed yet. The rule would file every {mg} charge under {cat} / {sub} and {changes}. Want me to go ahead and create it?",
                f"Here is what the rule would do: every {mg} charge goes to {cat} / {sub}, and it would {changes}. Shall I create it? Please confirm and I will.",
            ]
        )
    if n == 0:
        return rng.choice(
            [
                f"Done. The rule is set: {mg} charges will go to {cat} / {sub} from now on. It matched 0 existing charges, so nothing already in your list changed.",
                f"The rule is created. Every future {mg} charge goes to {cat} / {sub}. There are 0 existing {mg} charges, so nothing was re-categorized today.",
            ]
        )
    return rng.choice(
        [
            f"Done. Every {mg} charge now goes to {cat} / {sub}. The rule re-categorized {_plural(n)}, and new {mg} charges will follow it automatically.",
            f"The rule is created: {mg} goes to {cat} / {sub}. It updated {_plural(n)} right away, and future {mg} charges will be filed the same way.",
            f"All set. {mg} is now {cat} / {sub} for good. That moved {_plural(n)}, and anything new from {mg} will land there too.",
        ]
    )


class ScriptedArm:
    """list_categories, one create_rule with the task's reference arguments (field merchant), then the answer."""

    name = MODEL

    def __init__(self, task: dict):
        self.task, self.rng = task, random.Random(f"v31-answer:{task['id']}")
        self.tool_pipeline = PIPELINE

    def chat(self, system: str, messages: list[dict]) -> ChatTurn:
        turns = sum(m["role"] == "assistant" for m in messages)
        if turns == 0:
            return ChatTurn(
                tool_calls=[{"id": "v31_1", "name": "list_categories", "arguments": {}}],
                stop_reason="tool_use",
            )
        if turns == 1:
            args = dict(self.task["expected"]["tool_calls"][0]["arguments"])
            return ChatTurn(
                tool_calls=[{"id": "v31_2", "name": "create_rule", "arguments": args}], stop_reason="tool_use"
            )
        return ChatTurn(text=answer_text(self.task, json.loads(messages[-1]["content"]), self.rng))


def create_rule_problem(traj: dict) -> str | None:
    """Why a trajectory teaches the shape v3.1 removes, or None. Applies to every create_rule trajectory (the legacy
    sft_v3 ones too): a create_rule without field="merchant", and any call after a create_rule that executed."""
    calls = traj.get("tool_calls") or []
    rules = [i for i, c in enumerate(calls) if c["name"] == "create_rule"]
    if not rules:
        return None
    if any((calls[i].get("arguments") or {}).get("field") != "merchant" for i in rules):
        return "v31:create_rule_field_not_merchant"
    for i in rules:
        res = calls[i].get("result") or {}
        executed = "rule" in res and not res.get("needs_confirmation") and "error" not in res
        if executed and i < len(calls) - 1:
            return "v31:call_after_create_rule"
    return None


def keep_reason(traj: dict, task: dict) -> str | None:
    """The teacher filter plus the v3.1 shape: exactly list_categories then create_rule, nothing after it."""
    why = mk3.keep_reason(traj, task) or create_rule_problem(traj)
    if why:
        return why
    names = [c["name"] for c in traj["tool_calls"]]
    if names != ["list_categories", "create_rule"] or any(n in WRITE_TOOLS for n in names[:-1]):
        return "v31:unexpected_calls"
    return None


def build_trajectory(task: dict) -> dict:
    traj = agent_runner.run_task(ScriptedArm(task), task, pipeline=PIPELINE)
    head = {
        "task_id": task["id"],
        "intent": task["intent"],
        "v3_kind": KIND,
        "split": task["split"],
        "model": MODEL,
    }
    return {**head, **traj}


def build(n: int, split: str = "train", seed: int = 0) -> tuple[list[dict], list[dict], Counter]:
    """(trajectories that pass keep_reason, their tasks, rejection counts)."""
    trajs, tasks, why = [], [], Counter()
    for t in generate(n, split, seed):
        traj = build_trajectory(t)
        if (r := keep_reason(traj, t)) is None:
            trajs.append(traj)
            tasks.append(t)
        else:
            why[r] += 1
    return trajs, tasks, why


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["preview", "write"])
    ap.add_argument("--n", type=int, default=N_TRAIN)
    ap.add_argument("--split", default="train", choices=["train", "dev"])
    ap.add_argument("--out", default="data/agent/traj_train_v31_create_rule.jsonl")
    a = ap.parse_args(argv)
    trajs, tasks, why = build(a.n, a.split)
    shape = Counter(
        "preview" if t["confirmation_flow"] else "absent" if t["meta"].get("absent") else "executed"
        for t in tasks
    )
    print(json.dumps({"kept": len(trajs), "rejected": dict(why), "shapes": dict(shape)}))
    if a.cmd == "preview":
        for t, tr in list(zip(tasks, trajs, strict=True))[:4]:
            print(
                "\n" + tr["messages"][1]["content"]
                if tr["messages"][0]["role"] == "system"
                else tr["messages"][0]["content"]
            )
            for c in tr["tool_calls"]:
                print("  call", c["name"], json.dumps(c["arguments"]), "->", json.dumps(c["result"])[:160])
            print("  answer:", tr["final_answer"])
        return 0
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in trajs))
    (out.with_suffix(".tasks.jsonl")).write_text(
        "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in tasks)
    )
    print(f"wrote {out} and {out.with_suffix('.tasks.jsonl')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
