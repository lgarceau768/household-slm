"""Offline check for the step guard (decision-log 35): which saved agent runs would the guard have changed?

A run changes when it contains a read tool call identical (name + arguments) to an earlier one (the guard would
not have executed it), or when it reached its last allowed model call (the guard adds the final answer turn
there). No model is called; only public results/agent_*.json files are read. Prints aggregates only.

    uv run python scripts/step_guard_check.py [--max-steps 8] [files...]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from hrc_slm.eval.agent_runner import _call_key
from hrc_slm.tools.schema import WRITE_TOOLS


def first_repeat(traj: dict) -> int | None:
    """Index of the first call the guard would have blocked, or None."""
    seen: set[str] = set()
    for i, c in enumerate(traj.get("tool_calls", [])):
        if c.get("guarded"):
            return i
        if c.get("invalid") or c["name"] in WRITE_TOOLS:
            continue
        k = _call_key(c["name"], c.get("arguments"))
        if k in seen:
            return i
        seen.add(k)
    return None


def check(traj: dict, max_steps: int) -> dict:
    rep = first_repeat(traj)
    last = traj.get("steps", 0) >= max_steps
    return {"repeat": rep is not None, "last_step": last, "changed": rep is not None or last}


def summarize(path: Path, max_steps: int) -> dict:
    body = json.loads(path.read_text())
    rows = body["results"]
    out = {
        "file": path.name,
        "arm": body["arm"],
        "n": len(rows),
        "changed": 0,
        "repeat": 0,
        "last_step_only": 0,
    }
    out |= {"changed_now_success": 0, "changed_now_max_steps": 0, "max_steps": 0}
    for r in rows:
        t, g = r["trajectory"], r.get("grade", {})
        c = check(t, max_steps)
        out["max_steps"] += t.get("stop_reason") == "max_steps"
        if not c["changed"]:
            continue
        out["changed"] += 1
        out["repeat"] += c["repeat"]
        out["last_step_only"] += c["last_step"] and not c["repeat"]
        out["changed_now_success"] += bool(g.get("task_success"))
        out["changed_now_max_steps"] += t.get("stop_reason") == "max_steps"
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", nargs="*", type=Path)
    ap.add_argument("--max-steps", type=int, default=8)
    a = ap.parse_args()
    files = a.files or sorted(Path("results").glob("agent_*.json"))
    files = [f for f in files if not f.name.startswith("agent_report")]
    cols = ["file", "n", "changed", "repeat", "last_step_only", "changed_now_success", "changed_now_max_steps", "max_steps"]  # fmt: skip
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for f in files:
        s = summarize(f, a.max_steps)
        print("| " + " | ".join(str(s[k]) for k in cols) + " |")


if __name__ == "__main__":
    main()
