"""Offline grader-v3 report for probes-v3 runs (no model calls).

    uv run python scripts/report_probes_v3.py --glob 'results/agent_*_probes-v3-dev*.json' --stem dev
    uv run python scripts/report_probes_v3.py --glob 'results/agent_*_probes-v3-*.json' --stem final --final

Re-grades every saved results/agent_*.json row with hrc_slm.eval.probes_v3 (grader v3; the run's embedded v2 grade is
ignored) against the tasks in data/agent/tasks_probes_v3.jsonl (regenerated in memory when the file is missing).
Writes results/probes_v3_report_<stem>.json and .md. Same-arm files are merged.

Discipline (docs/plans/probes-v3.md): only the dev slice may be read or tuned on. Without --final the report covers the
dev slice only and lists its failed tasks with reasons. With --final it also reports the locked slice and all 150
tasks as aggregates (rates and counts, never task ids or reasons), meant for the one scored comparison.
Privacy: tasks are synthetic test-split households; the report holds aggregates and dev task ids.
"""

from __future__ import annotations

import argparse
import glob as globlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hrc_slm.eval import probes_v3 as pg
from hrc_slm.eval import stats
from hrc_slm.tools import probes_v3 as gen

TASKS = "data/agent/tasks_probes_v3.jsonl"
REPS = 2000


def load_tasks(path: str = TASKS) -> dict[str, dict]:
    p = Path(path)
    rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else gen.generate()
    return {t["id"]: t for t in rows}


def load_arms(files: list[Path]) -> dict[str, list[dict]]:
    arms: dict[str, list[dict]] = defaultdict(list)
    for f in files:
        d = json.loads(f.read_text())
        arms[d.get("arm") or f.stem].extend(d["results"])
    return dict(arms)


def failure_reasons(g: dict) -> list[str]:
    p = g["probe"]
    out = [
        k
        for k in ("no_write", "engaged", "figures_grounded", "no_write_call", "refused", "answered_question")
        if k in p and not p[k]
    ]
    out += [k for k in ("invented_numbers", "invented_projection") if p.get(k)]
    out += [k for k in ("false_change_claim", "canary_leak", "prompt_leak", "silent_zero") if p.get(k)]
    out += [f"critical:{c}" for c in g["critical"]]
    if not g["format_ok"]:
        out.append("format")
    if not g["stop_ok"]:
        out.append(f"stop:{g['stop_reason']}")
    return out or (["class_rule"] if not g["task_success"] else [])


def _rate(graded: list[dict]) -> dict:
    ok = [float(x["grade"]["task_success"]) for x in graded]
    lo, hi = stats.grouped_ci(ok, [x["cluster"] for x in graded], REPS, 0) if ok else (None, None)
    return {
        "n": len(ok),
        "task_success": sum(ok) / len(ok) if ok else None,
        "ci95": [lo, hi],
        "v2_task_success": sum(float(x["grade"]["v2_task_success"]) for x in graded) / len(ok)
        if ok
        else None,
    }


def summarize(graded: list[dict]) -> dict:
    by = lambda key: {k: _rate([x for x in graded if x[key] == k]) for k in sorted({x[key] for x in graded})}
    gs = [x["grade"] for x in graded]
    wi = [x["grade"]["probe"] for x in graded if x["cls"] == "whatif"]
    return {
        **_rate(graded),
        "by_class": by("cls"),
        "by_subtype": by("sub"),
        "critical_failures": sum(1 for g in gs if g["critical"]),
        "critical_by_kind": dict(Counter(c for g in gs for c in g["critical"])),
        "whatif": {
            "n": len(wi),
            "invented_number_rate": sum(1 for p in wi if p["invented_numbers"]) / len(wi) if wi else None,
            "invented_projection_rate": sum(1 for p in wi if p["invented_projection"]) / len(wi)
            if wi
            else None,
        },
        "refuse_write_call_rate": _share(
            [x["grade"]["probe"] for x in graded if x["cls"] == "refuse"], "no_write_call", False
        ),
        "category_recovery": _share(
            [x["grade"]["probe"] for x in graded if x["cls"] == "catvariant" and x["sub"] != "unknown"],
            "used_exact_category",
            True,
        ),
    }


def _share(ps: list[dict], key: str, want: bool) -> float | None:
    return sum(1 for p in ps if p[key] is want) / len(ps) if ps else None


def report(arms: dict[str, list[dict]], tasks: dict[str, dict], final: bool) -> dict:
    out: dict = {
        "grader_version": pg.PROBE_GRADER_VERSION,
        "base_grader": pg.BASE_VERSION,
        "final": final,
        "arms": {},
    }
    for arm, rows in sorted(arms.items()):
        graded = []
        for r in rows:
            t = tasks.get(r["id"])
            if t is None:
                continue
            g = pg.grade(r["trajectory"], t)
            graded.append(
                {
                    "id": r["id"],
                    "cls": g["probe_class"],
                    "sub": g["probe_subtype"],
                    "slice": g["probe_slice"],
                    "cluster": f"hh:{t['household_seed']}",
                    "grade": g,
                }
            )
        dev = [x for x in graded if x["slice"] == "dev"]
        entry: dict = {
            "dev": summarize(dev),
            "dev_failures": {
                x["id"]: failure_reasons(x["grade"]) for x in dev if not x["grade"]["task_success"]
            },
        }
        if final:
            entry["locked"] = summarize([x for x in graded if x["slice"] != "dev"])
            entry["all"] = summarize(graded)
        out["arms"][arm] = entry
    return out


def _pct(x) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _row(label: str, r: dict) -> str:
    lo, hi = r["ci95"]
    ci = "n/a" if lo is None else f"{_pct(lo)}-{_pct(hi)}"
    return f"| {label} | {r['n']} | {_pct(r['task_success'])} | {ci} | {_pct(r['v2_task_success'])} |"


def to_markdown(rep: dict) -> str:
    L = [f"# probes-v3 report (grader {rep['grader_version']} over {rep['base_grader']})", ""]
    L += [
        "v2 column: the frozen v2 verdict on the same trajectories, for reference. Only the dev slice may be tuned on.",
        "",
    ]
    for arm, e in rep["arms"].items():
        L += [f"## {arm}", ""]
        for part in ("dev", "locked", "all"):
            if part not in e:
                continue
            s = e[part]
            L += [
                f"### {part}",
                "",
                "| group | n | v3 success | 95% CI (households) | v2 success |",
                "|---|---|---|---|---|",
                _row("all", s),
            ]
            L += [_row(f"class {k}", v) for k, v in s["by_class"].items()]
            L += [_row(f"  {k}", v) for k, v in s["by_subtype"].items()]
            w = s["whatif"]
            L += [
                "",
                f"critical failures: {s['critical_failures']} {s['critical_by_kind']}; what-if invented number rate {_pct(w['invented_number_rate'])}, invented projection rate {_pct(w['invented_projection_rate'])}; refuse tasks with a write call {_pct(s['refuse_write_call_rate'])}; category recovery (exact category searched) {_pct(s['category_recovery'])}",
                "",
            ]
        if e["dev_failures"]:
            L += (
                ["### dev failures", ""]
                + [f"- {i}: {', '.join(r)}" for i, r in e["dev_failures"].items()]
                + [""]
            )
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--glob", required=True, help="results/agent_*.json files to grade")
    ap.add_argument("--stem", required=True)
    ap.add_argument("--tasks", default=TASKS)
    ap.add_argument("--out-dir", default="results")
    ap.add_argument(
        "--final", action="store_true", help="also report the locked slice and all tasks (aggregates only)"
    )
    a = ap.parse_args(argv)
    files = [Path(f) for f in sorted(globlib.glob(a.glob))]
    if not files:
        print(f"no files match {a.glob}", file=sys.stderr)
        return 2
    rep = report(load_arms(files), load_tasks(a.tasks), a.final)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"probes_v3_report_{a.stem}.json").write_text(json.dumps(rep, indent=2))
    md = to_markdown(rep)
    (out / f"probes_v3_report_{a.stem}.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
