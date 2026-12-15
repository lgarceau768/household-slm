"""Qwen3.5-9B error classes ranked by what a data fix could recover (docs/plans/retrain-v3.md). Offline.

    uv run python scripts/v3_error_analysis.py categorize            # synthetic 8,000 rows
    uv run python scripts/v3_error_analysis.py categorize --private  # golden: aggregates only, printed
    uv run python scripts/v3_error_analysis.py agent                 # test + held-out, 600 tasks

Reuses scripts/v2_error_analysis.py. Privacy: --private prints counts, taxonomy labels, issuer-category labels
and character-class masks only (never a description, merchant, amount or id); do not redirect it into a tracked
file without checking that.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import v2_error_analysis as ea
from report_agent import DEFAULT_TASKS, load_tasks

from hrc_slm.eval import stats
from hrc_slm.eval.categorize import load_rows

Q35 = "sagemaker-hrc-slm-tuned-qwen35"
SYNTH = {"q35": f"results/categorize_{Q35}_full8k.json", "haiku": ea.CAT_SYNTH["haiku"]}
GOLDEN = {
    "q35": f"results/private/categorize_{Q35}_golden2.json",
    "haiku": "results/private/categorize_bedrock-claude-haiku-5-5_golden2.json",
}
AGENT = {
    "q35": [f"results/agent_{Q35}_test3.json", f"results/agent_{Q35}_heldout1.json"],
    "sonnet": ea.AGENT_ARMS["sonnet"],
}


def mask(s: str) -> str:
    """Character classes with runs collapsed: 'Payment 12' -> 'Aa+ 9+'. Carries no content."""
    s = re.sub(r"[A-Z]", "A", re.sub(r"[a-z]", "a", re.sub(r"[0-9]", "9", s)))
    return re.sub(r"(.)\1+", r"\1+", s)


def _bad(r: dict) -> bool:
    return ea.cat_error_kind(r) not in ("ok", "sub_only")


def categorize_classes(
    arm: list[dict], ref: list[dict], brands: set[str], desc: dict[str, str]
) -> list[tuple]:
    """(rows, stratum, kind, target category, predicted category, distinct merchants) for errors only this arm
    makes, largest first: the rows a better tuned model could win back against the reference arm."""
    ref_bad = {r["id"] for r in ref if _bad(r)}
    groups: dict[tuple, list[dict]] = {}
    for r in arm:
        if _bad(r) and r["id"] not in ref_bad:
            key = (
                stats.stratum(r, brands, desc.get(r["id"])),
                ea.cat_error_kind(r),
                r["target"]["category"],
                (r.get("pred") or {}).get("category", "<invalid>"),
            )
            groups.setdefault(key, []).append(r)
    out = [(len(v), *k, len({x["target"]["merchant_group"] for x in v})) for k, v in groups.items()]
    return sorted(out, reverse=True)


def agent_classes(arm: dict[str, dict], ref: dict[str, dict]) -> list[tuple]:
    """(failed, tasks, split, intent or abstain type, reason, of which the reference arm passes)."""
    n, fail, ref_ok = Counter(), Counter(), Counter()
    for i, r in arm.items():
        t = r["task"]
        name = (t.get("meta") or {}).get("abstain_type") or t["intent"]
        key = (i.split("-")[0], name)
        n[key] += 1
        if not r["grade"]["task_success"]:
            k = (*key, ea.failure_reason(r["grade"]))
            fail[k] += 1
            ref_ok[k] += bool(ref[i]["grade"]["task_success"])
    return sorted(((v, n[k[:2]], *k, ref_ok[k]) for k, v in fail.items()), reverse=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("lane", choices=["agent", "categorize"])
    ap.add_argument("--private", action="store_true")
    a = ap.parse_args(argv)
    if a.lane == "agent":
        tasks = load_tasks(DEFAULT_TASKS)
        arms = {k: ea.load_agent(v, tasks) for k, v in AGENT.items()}
        rows = agent_classes(arms["q35"], arms["sonnet"])
        print(ea._table(["failed", "of", "split", "intent", "first failing check", "Sonnet passes"], [list(r) for r in rows]))  # fmt: skip
        return
    files = GOLDEN if a.private else SYNTH
    arms = {k: json.loads(Path(f).read_text())["predictions"] for k, f in files.items()}
    brands = set().union(*(stats.train_brand_keys(load_rows(t)) for t in ea.TRAIN if Path(t).exists()))
    src = "data/private/golden.jsonl" if a.private else "data/synth/test.jsonl"
    inputs = {r["id"]: r.get("input") or {} for r in load_rows(src)}
    desc = {i: x.get("description") or "" for i, x in inputs.items()}
    rows = categorize_classes(arms["q35"], arms["haiku"], brands, desc)
    n = len(arms["q35"])
    print(
        f"errors only Qwen3.5 makes: {sum(r[0] for r in rows)} of {n} rows ({sum(r[0] for r in rows) / n:.1%})\n"
    )
    print(ea._table(["rows", "points", "stratum", "kind", "target", "predicted", "merchants"], [[r[0], f"{r[0] / n:.2%}", *r[1:]] for r in rows[:25]]))  # fmt: skip
    if a.private:  # shapes of the non-merchant errors: masks and issuer labels only
        ref_bad = {r["id"] for r in arms["haiku"] if _bad(r)}
        nm = [r for r in arms["q35"] if _bad(r) and r["id"] not in ref_bad and stats.stratum(r, brands, desc.get(r["id"])) == "non_merchant"]  # fmt: skip
        print("\nnon-merchant error shapes (mask, issuer category label, sign):")
        shapes = Counter((mask(desc[r["id"]]), str(inputs[r["id"]].get("issuer_category")), "in" if float(inputs[r["id"]].get("amount") or 0) > 0 else "out") for r in nm)  # fmt: skip
        for k, v in shapes.most_common():
            print(f"  {v}  {k}")


if __name__ == "__main__":
    main()
