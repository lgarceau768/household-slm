from __future__ import annotations

import argparse
import json

from hrc_slm.eval import agent_runner, categorize
from hrc_slm.eval.arms import make_arm
from hrc_slm.spend import SpendGuard
from hrc_slm.tools import pipeline

CLAUDE_KINDS = ("claude", "bedrock", "anthropic")


def _arm(a):
    """Build the arm; paid Claude arms get the 'baseline' spend cap."""
    guard = None
    if a.arm.split(":")[0] in CLAUDE_KINDS:
        guard = SpendGuard(a.cap, "baseline")
    return make_arm(a.arm, profile=a.profile, region=a.region, guard=guard)


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--arm",
        required=True,
        help="bedrock:<model> | anthropic:<model> | openai-compat:<url> | sagemaker:<endpoint>",
    )
    p.add_argument("--limit", type=int)
    p.add_argument("--out-dir", default="results")
    p.add_argument("--runid")
    p.add_argument("--profile", help="AWS profile (default: env AWS_PROFILE)")
    p.add_argument("--region", help="AWS region (default: env AWS_REGION, then us-east-1)")
    p.add_argument(
        "--cap",
        type=float,
        help="optional baseline spend cap in USD (default: no cap, env HRC_SPEND_CAP_BASELINE)",
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="hrc_slm.eval")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("categorize")
    c.add_argument("--data", required=True)
    c.add_argument("--split")
    c.add_argument(
        "--concurrency", type=int, default=1, help="parallel calls (latency/cost then measured under load)"
    )
    _common(c)
    g = sub.add_parser("agent", help="live tool loop over agent tasks (data/agent/tasks_*.jsonl)")
    g.add_argument("--tasks", required=True)
    g.add_argument("--max-steps", type=int, default=8)
    g.add_argument("--concurrency", type=int, default=1)
    g.add_argument(
        "--pipeline",
        choices=pipeline.VERSIONS,
        default=pipeline.DEFAULT,
        help="inference pipeline: v2 reproduces the recorded results; v3 adds the mark_reimbursable write gate, "
        "category-name normalization and hints (docs/plans/pipeline-v3.md). Write v3 runs to their own --out-dir.",
    )
    _common(g)
    a = ap.parse_args(argv)
    if a.cmd == "categorize":
        rows = categorize.load_rows(a.data, a.split, a.limit)
        path = categorize.run(_arm(a), rows, a.out_dir, a.runid, concurrency=a.concurrency)
    else:
        with open(a.tasks) as f:
            tasks = [json.loads(line) for line in f if line.strip()]
        tasks = tasks[: a.limit] if a.limit else tasks
        path = agent_runner.run(
            _arm(a), tasks, a.out_dir, a.runid, a.max_steps, concurrency=a.concurrency, pipeline=a.pipeline
        )
    print(path)


if __name__ == "__main__":
    main()
