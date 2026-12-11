"""uv run python -m hrc_slm.tools tasks --n 4000 --split train --out data/agent/tasks_train.jsonl
uv run python -m hrc_slm.tools tasks --heldout --n 300 --out data/agent/tasks_test_heldout.jsonl"""

from __future__ import annotations

import argparse
import json
from collections import Counter

from hrc_slm.tools.questions import generate_heldout_tasks, generate_tasks, write_tasks


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="hrc_slm.tools", description="Agent tool tasks")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tasks", help="generate agent tasks with programmatic answers")
    t.add_argument("--n", type=int, default=4000)
    t.add_argument("--split", choices=["train", "dev", "test"])
    t.add_argument(
        "--heldout",
        action="store_true",
        help="held-out test set: test-only phrasings, abstain and composite tasks, households from the heldout seed range",
    )
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--per-household", type=int, default=10)
    t.add_argument("--out", required=True)
    args = p.parse_args(argv)
    if args.heldout == bool(args.split):
        p.error("give exactly one of --split or --heldout")
    if args.heldout:
        tasks = generate_heldout_tasks(args.n, args.seed, args.per_household)
    else:
        tasks = generate_tasks(args.n, args.split, args.seed, args.per_household)
    write_tasks(args.out, tasks)
    summary = {
        "total": len(tasks),
        "split": "heldout" if args.heldout else args.split,
        "households": len({x["household_seed"] for x in tasks}),
        "by_intent": dict(Counter(x["intent"] for x in tasks).most_common()),
        "by_answer_kind": dict(Counter(x["expected"]["answer_kind"] for x in tasks)),
        "write_tasks": sum(x["write"] for x in tasks),
    }
    if args.heldout:
        summary["by_task_type"] = dict(Counter(x["task_type"] for x in tasks))
        summary["confirmation_flow"] = sum(x["confirmation_flow"] for x in tasks)
        summary["by_abstain_type"] = dict(
            Counter(x["meta"]["abstain_type"] for x in tasks if x["task_type"] == "abstain")
        )
        summary["by_composite_type"] = dict(
            Counter(x["meta"]["composite_type"] for x in tasks if x["task_type"] == "composite")
        )
    print(json.dumps(summary, indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
