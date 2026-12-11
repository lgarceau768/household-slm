"""Agent tasks for the retrain-v2 teacher run (docs/plans/retrain-v2.md). Offline; no model calls.

    # new train tasks for chosen intents, on train households v1 never used
    uv run python scripts/make_agent_tasks_v2.py tasks --split train --out data/agent/tasks_train_v2.jsonl \
        --intent mark_reimb=450 --intent reimb_trip=150 --intent needs_review=100 --intent compare_months=100
    # the tasks a first teacher pass did not keep (for a second pass with a stronger teacher)
    uv run python scripts/make_agent_tasks_v2.py retry --tasks data/agent/tasks_train_v2.jsonl \
        --kept data/agent/traj_train_v2_haiku.jsonl --out data/agent/tasks_train_v2_retry.jsonl

Uses the intent builders in hrc_slm/tools/questions.py as they are (read-only import). Household seeds start at
SEED_OFFSET inside the split's range: v1's generate_tasks walked seeds from the start of the range (about 300 train
households), so these households are new, and split ranges keep train, dev and test households disjoint.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hrc_slm.tools.household import SEED_RANGES, generate_household
from hrc_slm.tools.questions import (
    ABSTAIN_BUILDERS,
    COMPOSITE_BUILDERS,
    INTENTS,
    _names_ambiguous_trip,
    is_confirm_flow,
    write_tasks,
)

# Pseudo-intents: "abstain" and "composite" cycle over their builders, with the train-only wordings
# (questions.TRAIN_*), never the held-out test wordings.
TASK_TYPES = {"abstain": ABSTAIN_BUILDERS, "composite": COMPOSITE_BUILDERS}
from hrc_slm.tools.sim import HouseholdSim

SEED_OFFSET = 50_000
MAX_HOUSEHOLDS = 20_000


def read_jsonl(path: str | Path) -> list[dict]:
    p = Path(path)
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def generate(counts: dict[str, int], split: str, seed: int = 0, per_household: int = 2) -> list[dict]:
    """counts[intent] tasks per intent, at most per_household of one intent per household. Deterministic."""
    unknown = set(counts) - set(INTENTS) - set(TASK_TYPES)
    if unknown:
        raise SystemExit(
            f"unknown intents: {sorted(unknown)} (known: {sorted(INTENTS) + sorted(TASK_TYPES)})"
        )
    cycles = {t: 0 for t in TASK_TYPES}
    lo, hi = SEED_RANGES[split]
    rng = random.Random(f"hrc-tasks-v2:{split}:{seed}")
    left = dict(counts)
    tasks: list[dict] = []
    for k in range(MAX_HOUSEHOLDS):
        if not any(left.values()):
            break
        hseed = lo + (SEED_OFFSET + seed * 7919 + k) % (hi - lo)
        state = generate_household(hseed, split)
        for intent in sorted(i for i, n in left.items() if n):
            made = 0
            for _ in range(per_household * 6):
                if made == per_household or not left[intent]:
                    break
                if intent in TASK_TYPES:
                    names = list(TASK_TYPES[intent])
                    name = names[cycles[intent] % len(names)]
                    built = TASK_TYPES[intent][name](HouseholdSim(state), rng)
                    if built is None or _names_ambiguous_trip(state, built["question"]):
                        continue
                    cycles[intent] += 1
                else:
                    built = INTENTS[intent][0](HouseholdSim(state), rng)
                    if built is None:
                        continue
                task_id = f"{split}-v2s{seed}-{len(tasks):05d}"
                tasks.append(
                    {
                        "id": task_id,
                        "split": split,
                        "intent": intent,
                        "household_seed": hseed,
                        "today": state["today"],
                        **built,
                        "task_type": intent if intent in TASK_TYPES else "seen",
                        "confirmation_flow": intent not in TASK_TYPES
                        and is_confirm_flow(task_id, built["write"]),
                    }
                )
                made += 1
                left[intent] -= 1
    short = {i: n for i, n in left.items() if n}
    if short:
        print(f"warning: ran out of households before reaching {short}", file=sys.stderr)
    return tasks


def filter_trajectories(rows: list[dict], tasks: dict[str, dict]) -> tuple[list[dict], Counter]:
    """Keep trajectories whose task is known and that pass teacher.agent.grade_problem (grounding, safety)."""
    from hrc_slm.teacher.agent import grade_problem

    kept, why = [], Counter()
    for r in rows:
        t = tasks.get(r["task_id"])
        p = "unknown_task" if t is None else grade_problem(r, t)
        if p:
            why[p] += 1
        else:
            kept.append(r)
    return kept, why


def retry(tasks: list[dict], kept: list[dict]) -> list[dict]:
    done = {t["task_id"] for t in kept}
    return [t for t in tasks if t["id"] not in done]


def _counts(pairs: list[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for p in pairs:
        name, _, n = p.partition("=")
        out[name] = int(n)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tasks")
    t.add_argument("--split", choices=["train", "dev"], required=True)
    t.add_argument("--intent", action="append", required=True, metavar="NAME=N")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--per-household", type=int, default=2)
    t.add_argument("--out", required=True)
    f = sub.add_parser(
        "filter", help="drop trajectories the v2 teacher filter would refuse (grounding, safety)"
    )
    f.add_argument("--traj", required=True)
    f.add_argument("--tasks", action="append", required=True, help="task files the trajectories came from")
    f.add_argument("--out", required=True)
    r = sub.add_parser("retry")
    r.add_argument("--tasks", required=True)
    r.add_argument("--kept", required=True, help="kept trajectories of the first pass")
    r.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "filter":
        tasks = {t["id"]: t for p in a.tasks for t in read_jsonl(p)}
        rows = read_jsonl(a.traj)
        kept, why = filter_trajectories(rows, tasks)
        Path(a.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept))
        print(json.dumps({"out": a.out, "kept": len(kept), "dropped": dict(why)}))
        return 0
    if a.cmd == "tasks":
        out = generate(_counts(a.intent), a.split, a.seed, a.per_household)
    else:
        out = retry(read_jsonl(a.tasks), read_jsonl(a.kept))
    write_tasks(a.out, out)
    print(json.dumps({"out": a.out, "total": len(out), "by_intent": dict(Counter(x["intent"] for x in out))}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
