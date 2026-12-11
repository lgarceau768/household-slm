"""Categorization eval: run an arm over JSONL rows and write results/<task>_<arm>_<runid>.json."""

from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from pathlib import Path

from hrc_slm import prompts

TASK = "categorize"


def norm(s: str) -> str:
    return re.sub(r"[\W_]+", "", (s or "").casefold())


def load_rows(path: str | Path, split: str | None = None, limit: int | None = None) -> list[dict]:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if split:
        rows = [r for r in rows if r.get("split") == split]
    return rows[:limit] if limit else rows


def _pct(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    return s[min(len(s) - 1, round(p * (len(s) - 1)))]


def metrics(preds: list[dict]) -> dict:
    n = len(preds)
    if n == 0:
        return {"n": 0}
    valid = [p for p in preds if p["pred"] is not None]

    def acc(f):
        return sum(1 for p in preds if p["pred"] is not None and f(p["pred"], p["target"])) / n

    lat = [p["latency_s"] for p in preds]
    cost = sum(p["cost_usd"] for p in preds)
    return {
        "n": n,
        "category_acc": acc(lambda a, b: a["category"] == b["category"]),
        "cat_sub_acc": acc(
            lambda a, b: a["category"] == b["category"] and norm(a["subcategory"]) == norm(b["subcategory"])
        ),
        "merchant_group_acc": acc(lambda a, b: norm(a["merchant_group"]) == norm(b["merchant_group"])),
        "kind_acc": acc(lambda a, b: a["kind"] == b["kind"]),
        "invalid_rate": (n - len(valid)) / n,
        "latency_p50": _pct(lat, 0.5),
        "latency_p95": _pct(lat, 0.95),
        "total_cost_usd": cost,
        "cost_per_1k_calls_usd": cost / n * 1000,
    }


def summarize(preds: list[dict]) -> dict:
    out = {"overall": metrics(preds), "by_split": {}, "by_seen_brand": {}}
    groups: dict[str, list] = defaultdict(list)
    for p in preds:
        groups[str(p.get("split"))].append(p)
    out["by_split"] = {k: metrics(v) for k, v in groups.items()}
    seen: dict[str, list] = defaultdict(list)
    for p in preds:
        sb = (p.get("meta") or {}).get("seen_brand")
        if sb is not None:
            seen[str(sb)].append(p)
    out["by_seen_brand"] = {k: metrics(v) for k, v in seen.items()}
    return out


def run(
    arm,
    rows: list[dict],
    out_dir: str | Path,
    runid: str | None = None,
    categories=None,
    concurrency: int = 1,
) -> Path:
    """concurrency > 1 sends calls in parallel (order kept). Latency and per-call cost are then measured under load,
    which overstates a self-hosted arm's GPU-seconds per call; use concurrency 1 for the latency/cost numbers."""
    runid = runid or time.strftime("%Y%m%dT%H%M%S")
    safe_arm = re.sub(r"[^A-Za-z0-9._-]+", "-", arm.name).strip("-")
    path = Path(out_dir) / f"{TASK}_{safe_arm}_{runid}.json"
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    system = prompts.categorize_system(categories)

    def one(r: dict) -> dict:
        c = arm.complete(system, prompts.render_categorize_user(r["input"]))
        return {
            "id": r["id"],
            "split": r.get("split"),
            "meta": r.get("meta"),
            "target": r["target"],
            "raw": c.text,
            "pred": prompts.parse_categorize_output(c.text, categories),
            "latency_s": c.latency_s,
            "cost_usd": c.cost_usd,
            "usage": c.usage,
        }

    if concurrency > 1:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            preds = list(ex.map(one, rows))
    else:
        preds = [one(r) for r in rows]
    body = {
        "task": TASK,
        "arm": arm.name,
        "runid": runid,
        "concurrency": concurrency,
        "metrics": summarize(preds),
        "predictions": preds,
    }
    with path.open("x") as f:  # 'x': never overwrite
        json.dump(body, f, indent=2)
    return path
