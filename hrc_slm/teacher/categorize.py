"""Label hard categorization rows with the teacher (optional). Resumable; output rows: {id, input, label, raw}."""

from __future__ import annotations

import json
from pathlib import Path

from hrc_slm import prompts
from hrc_slm.spend import SpendCapExceeded


def label(arm, rows: list[dict], out: str | Path, limit: int | None = None, log=print) -> dict:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(x)["id"] for x in out.read_text().splitlines() if x.strip()} if out.exists() else set()
    todo = [r for r in rows if r["id"] not in done]
    todo = todo[:limit] if limit else todo
    system = prompts.categorize_system()
    stats = {"todo": len(todo), "labeled": 0, "invalid": 0, "cap_hit": False, "cost_usd": 0.0}
    with out.open("a") as f:
        for r in todo:
            try:
                c = arm.complete(system, prompts.render_categorize_user(r["input"]))
            except SpendCapExceeded as e:
                stats["cap_hit"] = True
                log(f"stopping: {e}")
                break
            parsed = prompts.parse_categorize_output(c.text)
            stats["cost_usd"] += c.cost_usd
            stats["labeled" if parsed else "invalid"] += 1
            f.write(json.dumps({"id": r["id"], "input": r["input"], "label": parsed, "raw": c.text}) + "\n")
            f.flush()
    log(json.dumps(stats))
    return stats
