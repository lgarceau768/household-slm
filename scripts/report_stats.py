"""Offline re-scoring report over saved categorize results (no model calls).

    uv run python scripts/report_stats.py --glob 'results/categorize_*_base1.json' \\
        --glob 'results/categorize_*_json1.json' --out results/stats_synth500

Privacy: when any input is under results/private/, --out must be too and the
output holds aggregates only (no merchant names, descriptions, amounts, ids).
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hrc_slm.eval import stats
from hrc_slm.eval.categorize import load_rows

DEFAULT_REF = "bedrock:claude-haiku-5-5"
DEFAULT_SOURCES = [
    "data/synth/test.jsonl",
    "data/synth/dev.jsonl",
    "data/private/golden.jsonl",
    "data/private/golden_map.jsonl",
]


def is_private(path: Path) -> bool:
    parts = path.resolve().parts
    return any(a == "results" and b == "private" for a, b in itertools.pairwise(parts))


def check_privacy(inputs: list[Path], out: Path) -> None:
    if any(is_private(p) for p in inputs) and not is_private(out):
        raise SystemExit(f"refusing: inputs are under results/private/ but --out {out} is not")


def load_descriptions(sources: list[str]) -> dict[str, str]:
    desc: dict[str, str] = {}
    for s in sources:
        if Path(s).exists():
            for r in load_rows(s):
                d = (r.get("input") or {}).get("description")
                if d:
                    desc[r["id"]] = d
    return desc


def report(
    files: list[Path], ref: str, brands: set[str], descriptions: dict[str, str], reps: int, seed: int
) -> dict:
    arms: dict[str, list[dict]] = {}
    for f in files:
        d = json.loads(f.read_text())
        name = d["arm"]
        if name in arms:
            name = f"{name}#{d['runid']}"
        arms[name] = d["predictions"]
    out_arms = {}
    for name, rows in arms.items():
        lo, hi = stats.clustered_ci(rows, reps, seed)
        out_arms[name] = {
            "n": len(rows),
            "accuracy": stats.accuracy(rows),
            "ci95": [lo, hi],
            "merchant_macro_accuracy": stats.merchant_macro_accuracy(rows),
            "n_clusters": len({stats.cluster_key(r) for r in rows}),
            "strata": stats.strata_accuracy(rows, brands, descriptions),
            "invalid_rate": sum(r.get("pred") is None for r in rows) / len(rows),
        }
    vs_ref = {}
    if ref in arms:
        for name, rows in arms.items():
            if name != ref:
                vs_ref[name] = stats.paired_comparison(rows, arms[ref], reps, seed)
    return {"ref": ref, "reps": reps, "seed": seed, "arms": out_arms, "vs_ref": vs_ref}


def pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}"


def to_markdown(rep: dict) -> str:
    L = ["# Re-scoring report (saved results, merchant-clustered)", ""]
    L.append(
        f"Bootstrap: {rep['reps']} reps, seed {rep['seed']}, resampling merchants. Reference arm: `{rep['ref']}`."
    )
    L += [
        "",
        "| Arm | n | Acc % | 95% CI | Merchant-macro % | Clusters | Invalid % |",
        "|---|---|---|---|---|---|---|",
    ]
    for k, a in rep["arms"].items():
        L.append(
            f"| {k} | {a['n']} | {pct(a['accuracy'])} | {pct(a['ci95'][0])} to {pct(a['ci95'][1])} | "
            f"{pct(a['merchant_macro_accuracy'])} | {a['n_clusters']} | {pct(a['invalid_rate'])} |"
        )
    L += [
        "",
        "## Corrected strata (accuracy %, n)",
        "",
        "| Arm | Seen | Strict-unseen | Non-merchant |",
        "|---|---|---|---|",
    ]
    for k, a in rep["arms"].items():
        s = a["strata"]
        cells = " | ".join(
            f"{pct(s[x]['accuracy'])} (n={s[x]['n']})" for x in ("seen", "strict_unseen", "non_merchant")
        )
        L.append(f"| {k} | {cells} |")
    L += ["", f"## Paired vs `{rep['ref']}` (shared ids)", ""]
    if rep["vs_ref"]:
        L += [
            "| Arm | n | Diff (pts) | Diff 95% CI | Arm-only right | Ref-only right | McNemar p |",
            "|---|---|---|---|---|---|---|",
        ]
        for k, c in rep["vs_ref"].items():
            L.append(
                f"| {k} | {c['n']} | {100 * c['diff']:+.2f} | {100 * c['diff_ci'][0]:+.2f} to {100 * c['diff_ci'][1]:+.2f} | "
                f"{c['a_only_correct']} | {c['b_only_correct']} | {c['mcnemar_p']:.3f} |"
            )
    else:
        L.append("Reference arm not present.")
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=".", help="directory the globs are relative to")
    ap.add_argument("--glob", action="append", help="repeatable; default results/categorize_*.json")
    ap.add_argument("--ref", default=DEFAULT_REF)
    ap.add_argument("--out", required=True, help="output stem or .md/.json path; writes both")
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train", default="data/synth/train.jsonl")
    ap.add_argument(
        "--sources", nargs="*", default=DEFAULT_SOURCES, help="row files giving input descriptions by id"
    )
    a = ap.parse_args(argv)
    base = Path(a.dir)
    files = sorted({p for g in (a.glob or ["results/categorize_*.json"]) for p in base.glob(g)})
    if not files:
        raise SystemExit("no input files matched")
    out = Path(a.out)
    stem = out.with_suffix("") if out.suffix in {".md", ".json"} else out
    check_privacy(files, stem)
    brands = stats.train_brand_keys(load_rows(a.train))
    rep = report(files, a.ref, brands, load_descriptions(a.sources), a.reps, a.seed)
    stem.parent.mkdir(parents=True, exist_ok=True)
    stem.with_suffix(".json").write_text(json.dumps(rep, indent=2) + "\n")
    stem.with_suffix(".md").write_text(to_markdown(rep))
    print(f"wrote {stem}.md and {stem}.json ({len(files)} arms)")


if __name__ == "__main__":
    main()
