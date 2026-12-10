"""uv run python -m hrc_slm.tools tasks --n 4000 --split train --out data/agent/tasks_train.jsonl"""

from __future__ import annotations

import argparse
import json
from collections import Counter

from hrc_slm.tools.questions import generate_tasks, write_tasks


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="hrc_slm.tools", description="Agent tool tasks")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tasks", help="generate agent tasks with programmatic answers")
    t.add_argument("--n", type=int, default=4000)
    t.add_argument("--split", choices=["train", "dev", "test"], required=True)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--per-household", type=int, default=10)
    t.add_argument("--out", required=True)
    args = p.parse_args(argv)
    tasks = generate_tasks(args.n, args.split, args.seed, args.per_household)
    write_tasks(args.out, tasks)
    summary = {
        "total": len(tasks),
        "split": args.split,
        "households": len({x["household_seed"] for x in tasks}),
        "by_intent": dict(Counter(x["intent"] for x in tasks).most_common()),
        "by_answer_kind": dict(Counter(x["expected"]["answer_kind"] for x in tasks)),
        "write_tasks": sum(x["write"] for x in tasks),
    }
    print(json.dumps(summary, indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
