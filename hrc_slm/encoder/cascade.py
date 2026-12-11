"""Offline cascade over saved results: keep the encoder's answer when its confidence >= threshold, else the
fallback arm's answer for the same row. No model calls; the threshold must be chosen on dev.

    uv run python -m hrc_slm.encoder cascade --encoder results/categorize_encoder-..._full8k.json \
        --fallback results/categorize_sagemaker-hrc-slm-tuned_full8k.json --threshold 0.98 --runid full8k
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from hrc_slm.eval.categorize import TASK, summarize


def confidence(pred_row: dict) -> float:
    try:
        return float(json.loads(pred_row["raw"]).get("confidence", 0.0))
    except (ValueError, TypeError, AttributeError):
        return 0.0


def dev_threshold(
    dev_rows: list[dict], target_acc: float, grid=(0.5, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999)
):
    """Lowest grid threshold whose covered dev rows reach target category accuracy (None if none does)."""
    for t in grid:
        cov = [r for r in dev_rows if confidence(r) >= t]
        if (
            cov
            and sum(r["pred"] is not None and r["pred"]["category"] == r["target"]["category"] for r in cov)
            / len(cov)
            >= target_acc
        ):
            return t
    return None


def merge(encoder: dict, fallback: dict, threshold: float) -> dict:
    """Two saved results bodies -> one results body (same schema) for the cascade arm."""
    fb = {p["id"]: p for p in fallback["predictions"]}
    preds, kept = [], 0
    for p in encoder["predictions"]:
        if confidence(p) >= threshold:
            kept += 1
            preds.append({**p, "route": "encoder"})
        else:
            f = fb[p["id"]]
            preds.append(
                {
                    **f,
                    "route": "fallback",
                    "latency_s": p["latency_s"] + f["latency_s"],
                    "cost_usd": f["cost_usd"],
                }
            )
    name = f"cascade:{encoder['arm']}@{threshold}+{fallback['arm']}"
    n = len(preds)
    return {
        "task": TASK,
        "arm": name,
        "threshold": threshold,
        "encoder_coverage": kept / n if n else 0.0,
        "metrics": summarize(preds),
        "predictions": preds,
    }


def run(
    encoder_path: str, fallback_path: str, threshold: float, runid: str, out_dir: str | None = None
) -> Path:
    enc, fb = (json.loads(Path(p).read_text()) for p in (encoder_path, fallback_path))
    body = merge(enc, fb, threshold)
    body["runid"] = runid
    safe = re.sub(r"[^A-Za-z0-9._-]+", "-", body["arm"]).strip("-")
    path = Path(out_dir or Path(encoder_path).parent) / f"{TASK}_{safe}_{runid}.json"
    with path.open("x") as f:
        json.dump(body, f, indent=2)
    return path
