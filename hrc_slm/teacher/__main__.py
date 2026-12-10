"""uv run python -m hrc_slm.teacher agent --tasks data/agent/tasks_train.jsonl --model claude-sonnet-5-5 \
    --out data/agent/traj_train.jsonl [--cap USD --profile P --region R --limit N --concurrency 4]"""

from __future__ import annotations

import argparse

from hrc_slm.eval.arms import make_arm
from hrc_slm.spend import SpendGuard
from hrc_slm.teacher import agent as teacher_agent
from hrc_slm.teacher import categorize as teacher_categorize


def _build(a):
    guard = SpendGuard(a.cap, "teacher")
    spec = a.model if ":" in a.model else f"bedrock:{a.model}"
    return make_arm(spec, profile=a.profile, region=a.region, guard=guard, effort=a.effort), guard


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="hrc_slm.teacher")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("agent", "categorize"):
        p = sub.add_parser(name)
        src = "--tasks" if name == "agent" else "--rows"
        p.add_argument(src, required=True, help="input JSONL")
        p.add_argument("--model", default="claude-sonnet-5-5", help="bare model name, or provider:model")
        p.add_argument("--out", required=True)
        p.add_argument(
            "--cap",
            type=float,
            help="optional teacher spend cap in USD (default: no cap, env HRC_SPEND_CAP_TEACHER)",
        )
        p.add_argument("--profile", help="AWS profile (default: env AWS_PROFILE)")
        p.add_argument("--region", help="AWS region (default: env AWS_REGION, then us-east-1)")
        p.add_argument("--limit", type=int)
        p.add_argument("--effort", default="medium", choices=["low", "medium", "high"])
        if name == "agent":
            p.add_argument("--concurrency", type=int, default=4)
            p.add_argument("--max-steps", type=int, default=8)
    a = ap.parse_args(argv)
    arm, guard = _build(a)
    if a.cmd == "agent":
        tasks = teacher_agent.load_jsonl(a.tasks)
        teacher_agent.distill(arm, tasks, a.out, a.limit, a.concurrency, a.max_steps, guard)
    else:
        teacher_categorize.label(arm, teacher_agent.load_jsonl(a.rows), a.out, a.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
