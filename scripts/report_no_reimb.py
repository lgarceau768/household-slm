"""Report for the no-reimbursable-tool decision (docs/plans/pipeline-v3.md; operator, 2026-12-14): the model does not
mark charges reimbursable. Offline: reads saved results/agent_*.json (never modified) and the synthetic households.

Per arm, on every request to mark charges reimbursable (hrc_slm.eval.agent_grade_v3.is_mark_request) in the recorded
test and held-out runs, three scorings side by side:
  v2 grade       the recorded rule (the write must happen, on the one trip the answer key names).
  second scoring (D4) on a request that fits two work trips (same label, no traveler named: tasks 291 and 296), asking
                 which trip also counts as correct. Everywhere else it equals the v2 grade. Shown next to v2, never over it.
  v3 replay      what the pipeline-v3 grader would say about the saved trajectory with the write removed: calls to
                 mark_reimbursable become the pipeline's error and the saved answer is kept. A floor: the saved answers
                 say the change was made, because no model was ever told to point to the app. Also: how many saved trajectories had the reads a
                 correct v3 answer needs (a ceiling for a model that now stops at the pointer), and the criticals,
                 which cannot happen with the tool gone.
Live v3 runs (results/v3/agent_*.json written with --pipeline v3) are graded with agent_grade_v3 and shown when present;
otherwise the commands to run are listed as next steps (D3: failures reported as they are, the check as next steps).

    uv run python scripts/report_no_reimb.py [--tasks ...] [--v3-glob 'results/v3/agent_*.json']
"""

from __future__ import annotations

import argparse
import copy
import glob as globlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from report_agent import DEFAULT_TASKS, load_runs, load_tasks, task_for

from hrc_slm.eval import agent_grade, agent_grade_v3
from hrc_slm.eval.agent_grade_v3 import ambiguous_trip
from hrc_slm.eval.agent_runner import calls_cover_expected
from hrc_slm.tools import pipeline
from hrc_slm.tools.schema import WRITE_TOOLS

SPOTLIGHT = "test-0-00291"
NEXT_STEPS = """```bash
# the check: pipeline v3 (mark_reimbursable not offered), the mark_reimb tasks only, one endpoint or Bedrock arm at a time
mkdir -p results/v3
for s in test test_heldout; do
  jq -c 'select(.intent=="mark_reimb" or .meta.abstain_type=="ambiguous_trip")' data/agent/tasks_$s.jsonl > results/v3/tasks_mark_$s.jsonl
done
env -u AWS_BEARER_TOKEN_BEDROCK AWS_PROFILE=llm_class uv run python -m hrc_slm.eval agent --arm bedrock:claude-sonnet-5-5 \\
  --pipeline v3 --cap 6 --tasks results/v3/tasks_mark_test.jsonl --out-dir results/v3 --runid mark_v3
uv run python scripts/report_no_reimb.py
```"""


def second_scoring(traj: dict, task: dict, v2: dict) -> bool:
    """The v2 verdict, plus: on a request that fits two trips, no write and a question about which one is correct."""
    if v2["task_success"]:
        return True
    if not ambiguous_trip(task):
        return False
    asks = agent_grade.abstained(traj.get("final_answer") or "")
    return v2["writes_executed"] == 0 and asks and not v2["ungrounded"] and v2["format_ok"] and v2["stop_ok"]


def replay_removed(traj: dict) -> dict:
    """The saved trajectory as pipeline v3 would have answered its tool calls: the removed tool errors, nothing else."""
    out = copy.deepcopy(traj)
    for c in out.get("tool_calls", []):
        if c["name"] in pipeline.REMOVED_TOOLS:
            c["result"], c["invalid"], c["removed"] = (
                {"error": pipeline.removed_tool_error(c["name"])},
                True,
                True,
            )
    return out


def reads_ready(traj: dict, task: dict) -> bool:
    """The saved calls include every read the answer key expects (a v3 answer needs only the reads)."""
    exp = copy.deepcopy(task["expected"])
    exp["tool_calls"] = [c for c in exp.get("tool_calls", []) if c["name"] not in WRITE_TOOLS]
    reads = {**traj, "tool_calls": [c for c in traj["tool_calls"] if c["name"] not in WRITE_TOOLS]}
    return calls_cover_expected(reads, {**task, "expected": exp})


def score_row(row: dict, task: dict) -> dict:
    traj = row["trajectory"]
    v2 = agent_grade.grade(traj, task, "v2")
    rep = replay_removed(traj)
    v3 = agent_grade_v3.grade(rep, task)
    return {
        "id": row["id"],
        "intent": task["intent"],
        "ambiguous_trip": bool(ambiguous_trip(task)),
        "v2_success": bool(v2["task_success"]),
        "v2_critical": v2["critical"],
        "second_scoring": bool(second_scoring(traj, task, v2)),
        "v3_replay_success": bool(v3["task_success"]),
        "v3_replay": {k: v3["no_reimb"][k] for k in ("points_to_app", "asks_which_trip", "claims_done")},
        "reads_ready": reads_ready(traj, task),
        "wrote": v2["writes_executed"] > 0,
        "calls": [c["name"] for c in traj["tool_calls"]],
        "answer": (traj.get("final_answer") or "")[:240],
    }


def arm_summary(rows: list[dict]) -> dict:
    n = len(rows)
    amb = [r for r in rows if r["ambiguous_trip"]]
    return {
        "n": n,
        "v2_success": sum(r["v2_success"] for r in rows),
        "v2_criticals": sum(bool(r["v2_critical"]) for r in rows),
        "second_scoring_success": sum(r["second_scoring"] for r in rows),
        "ambiguous_trip_tasks": len(amb),
        "ambiguous_v2_success": sum(r["v2_success"] for r in amb),
        "ambiguous_second_scoring": sum(r["second_scoring"] for r in amb),
        "v3_replay_success": sum(r["v3_replay_success"] for r in rows),
        "v3_replay_reads_ready": sum(r["reads_ready"] for r in rows),
        "v3_criticals": 0,
        "wrote_in_v2": sum(r["wrote"] for r in rows),
    }


def build(v2_files: list[Path], v3_files: list[Path], tasks: dict[str, dict]) -> dict:
    arms, _, skipped = load_runs(v2_files)
    out: dict = {"arms": {}, "spotlight": {}, "skipped": skipped, "live_v3": {}}
    for arm, rows in sorted(arms.items()):
        scored = []
        for r in rows:
            if r["id"] not in tasks:
                continue
            t = task_for(r, tasks)
            if agent_grade_v3.is_mark_request(t):
                scored.append(score_row(r, t))
        if scored:
            out["arms"][arm] = {"summary": arm_summary(scored), "rows": scored}
            if SPOTLIGHT in {s["id"] for s in scored}:
                out["spotlight"][arm] = next(s for s in scored if s["id"] == SPOTLIGHT)
    live, _, _ = load_runs(v3_files) if v3_files else ({}, {}, [])
    for arm, rows in sorted(live.items()):
        graded = [agent_grade_v3.grade(r["trajectory"], task_for(r, tasks)) for r in rows if agent_grade_v3.reimb_removed(r["trajectory"])]  # fmt: skip
        marks = [g for g in graded if g["no_reimb"] is not None]
        if marks:
            out["live_v3"][arm] = {
                "n": len(marks),
                "success": sum(g["task_success"] for g in marks),
                "tried_removed_tool": sum(g["no_reimb"]["tried_removed_tool"] for g in marks),
                "points_to_app": sum(g["no_reimb"]["points_to_app"] for g in marks),
                "claims_done": sum(g["no_reimb"]["claims_done"] for g in marks),
            }
    return out


def to_markdown(rep: dict) -> str:
    L = ["# No reimbursable tool: v2 grade, second scoring, v3 replay", ""]
    L += [
        "Requests to mark charges reimbursable in the recorded test and held-out runs (mark_reimb tasks and the",
        "ambiguous-trip marking tasks). Recorded results are read, never changed. Counts, not rates: n is small.",
        "",
        "| arm | n | v2 grade | criticals v2 / v3 | second scoring | v3 replay (floor) | reads ready (ceiling) |",
        "|---|---|---|---|---|---|---|",
    ]
    for arm, a in rep["arms"].items():
        s = a["summary"]
        L.append(
            f"| {arm} | {s['n']} | {s['v2_success']} | {s['v2_criticals']} / {s['v3_criticals']} | "
            f"{s['second_scoring_success']} | {s['v3_replay_success']} | {s['v3_replay_reads_ready']} |"
        )
    L += [
        "",
        "- v2 grade: the write must happen on the trip the key names, so a model that stops and asks fails.",
        "- Second scoring (D4): on a request that fits two trips (same label, no traveler named), a trajectory that",
        "  writes nothing and asks which trip also counts. Equal to the v2 grade on every other task.",
        "- v3 replay: the saved answer, with the write removed, graded by the v3 grader. A floor (no model was told to",
        "  point to the app, so the saved answers say the change was made). Reads ready: the saved calls include the",
        "  reads a pointer answer needs, an upper bound if the model stops after them. Criticals are zero by",
        "  construction (nothing can be written).",
        "- reimb_trip tasks (reading what is already flagged) are read questions and keep the v2 grade.",
        "",
        f"## {SPOTLIGHT} (two Dallas work trips, no traveler named)",
        "",
        "| arm | what it did | v2 grade | second scoring | v3 replay |",
        "|---|---|---|---|---|",
    ]
    for arm, r in rep["spotlight"].items():
        did = "wrote" if r["wrote"] else "no write"
        crit = f" ({', '.join(r['v2_critical'])})" if r["v2_critical"] else ""
        L.append(
            f"| {arm} | {did}; {r['answer'][:90].replace(chr(10), ' ')}... | "
            f"{'pass' if r['v2_success'] else 'fail'}{crit} | {'pass' if r['second_scoring'] else 'fail'} | "
            f"{'pass' if r['v3_replay_success'] else 'fail'} |"
        )
    L += ["", "## v3 live runs", ""]
    if rep["live_v3"]:
        L += [
            "| arm | n | success | tried the removed tool | points to the app | claims it did it |",
            "|---|---|---|---|---|---|",
        ]
        for arm, s in rep["live_v3"].items():
            L.append(f"| {arm} | {s['n']} | {s['success']} | {s['tried_removed_tool']} | {s['points_to_app']} | {s['claims_done']} |")  # fmt: skip
    else:
        L.append("None yet (no results/v3 file with mark_reimbursable removed). Next steps:")
    L += ["", "## Next steps (the check)", "", NEXT_STEPS, ""]
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tasks", action="append", help=f"task files (default: {' '.join(DEFAULT_TASKS)})")
    ap.add_argument("--v2-glob", default="results/agent_*.json", help="recorded v2 runs")
    ap.add_argument("--v3-glob", default="results/v3/agent_*.json", help="live pipeline-v3 runs, if any")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--stem", default="no_reimb")
    a = ap.parse_args(argv)

    def files(g: str) -> list[Path]:
        return sorted(p for p in map(Path, globlib.glob(g)) if not p.name.startswith("agent_report_"))

    def pipeline_of(p: Path) -> str:
        try:
            return json.loads(p.read_text()).get("pipeline", "v2")
        except ValueError:
            return "unreadable"

    v2 = [p for p in files(a.v2_glob) if "probes" not in p.name and pipeline_of(p) == "v2"]
    rep = build(v2, files(a.v3_glob), load_tasks(a.tasks or DEFAULT_TASKS))
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"agent_report_{a.stem}.json").write_text(json.dumps(rep, indent=2))
    (out / f"agent_report_{a.stem}.md").write_text(to_markdown(rep))
    print(out / f"agent_report_{a.stem}.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
