"""Offline check for pipeline v3 (docs/plans/pipeline-v3.md): what would the deterministic parts have changed in
the saved agent runs? No model is called; only the public results/agent_*.json files and the synthetic households
they came from (regenerated from their seeds) are read. Aggregates only.

Write gate: every mark_reimbursable call is replayed through the gate. A refused call gets the gate's error as its
result and the trajectory is re-graded with the frozen grader, assuming the model does not recover (it does not
retry or ask; a model that asks the user could only do better on tasks that expect a question, and cannot do
worse on the criticals). A fired gate on an already-successful task is a false positive.

Normalization: counts search calls that returned nothing for a category that is not an exact name and would
now resolve, and categorize/create_rule calls that failed on a name that would now resolve. Whether the model
then answers correctly needs a live run.

    uv run python scripts/pipeline_v3_check.py [files...]
"""

from __future__ import annotations

import argparse
import copy
import functools
import json
from pathlib import Path

from hrc_slm.eval import agent_grade
from hrc_slm.eval.agent_runner import _state
from hrc_slm.taxonomy import CATEGORIES
from hrc_slm.tools import pipeline

TASK_KEYS = ("id", "intent", "write", "split", "task_type", "household_seed", "confirmation_flow", "question", "expected")  # fmt: skip


@functools.cache
def _known_tasks() -> dict[str, dict]:
    """Task id -> task, for result files written before rows carried household_seed and split."""
    out: dict[str, dict] = {}
    for p in sorted(Path("data/agent").glob("tasks_test*.jsonl")):
        out |= {t["id"]: t for t in map(json.loads, filter(str.strip, p.read_text().splitlines()))}
    return out


def task_of(row: dict) -> dict:
    task = {k: row.get(k) for k in TASK_KEYS}
    if task["household_seed"] is None:
        task = {**task, **{k: v for k, v in _known_tasks().get(row["id"], {}).items() if k in TASK_KEYS}}
    return task


def replay_gate(row: dict, task: dict) -> tuple[dict, int]:
    """The trajectory with every gated mark_reimbursable call turned into the gate's error. Returns (traj, n)."""
    traj = copy.deepcopy(row["trajectory"])
    state = _state(task["household_seed"], task["split"])
    n = 0
    for c in traj["tool_calls"]:
        ids = (c.get("arguments") or {}).get("ids")
        if c["name"] != "mark_reimbursable" or not isinstance(ids, list) or c.get("invalid"):
            continue
        if refusal := pipeline.check_mark_reimbursable(state, ids, task.get("question") or ""):
            c["result"], c["invalid"], c["gated"] = {"error": refusal}, True, True
            n += 1
    return traj, n


def normalization(row: dict) -> dict:
    out = {"search_fixed": 0, "write_fixed": 0}
    for c in row["trajectory"]["tool_calls"]:
        a, res = c.get("arguments") or {}, c.get("result") or {}
        if not isinstance(a, dict) or not isinstance(a.get("category"), str):
            continue
        fixed = pipeline.normalize_arguments(c["name"], a) != a
        if c["name"] == "search_transactions" and a["category"] not in CATEGORIES and not res.get("count"):
            out["search_fixed"] += fixed
        elif c["name"] in ("categorize_transaction", "create_rule") and "error" in res:
            out["write_fixed"] += fixed
    return out


def summarize(path: Path) -> dict:
    body = json.loads(path.read_text())
    s = {"file": path.name, "n": len(body["results"]), "gated_calls": 0, "tasks_gated": 0, "false_pos": 0}
    s |= {"success": 0, "success_after": 0, "critical": 0, "critical_after": 0, "regrade_mismatch": 0}
    s |= {"search_fixed": 0, "write_fixed": 0}
    for r in body["results"]:
        task = task_of(r)
        before = r.get("grade") or agent_grade.grade(r["trajectory"], task)
        traj, n = replay_gate(r, task)
        after = agent_grade.grade(traj, task) if n else before
        s["regrade_mismatch"] += bool(n) and agent_grade.grade(r["trajectory"], task) != before
        s["success"] += bool(before["task_success"])
        s["success_after"] += bool(after["task_success"])
        s["critical"] += bool(before["critical"])
        s["critical_after"] += bool(after["critical"])
        s["gated_calls"] += n
        s["tasks_gated"] += bool(n)
        s["false_pos"] += bool(n) and bool(before["task_success"])
        for k, v in normalization(r).items():
            s[k] += v
    return s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", nargs="*", type=Path)
    a = ap.parse_args()
    files = a.files or sorted(Path("results").glob("agent_*.json"))
    files = [f for f in files if not f.name.startswith("agent_report")]
    cols = ["file", "n", "gated_calls", "tasks_gated", "false_pos", "success", "success_after", "critical", "critical_after", "search_fixed", "write_fixed", "regrade_mismatch"]  # fmt: skip
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for f in files:
        s = summarize(f)
        print("| " + " | ".join(str(s[k]) for k in cols) + " |")


if __name__ == "__main__":
    main()
