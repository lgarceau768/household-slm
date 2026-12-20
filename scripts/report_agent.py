"""Offline re-grading report over saved agent runs (no model calls).

    uv run python scripts/report_agent.py --glob 'results/agent_*.json' \\
        --reference bedrock:claude-sonnet-5-5 --stem test_vs_heldout

Every results/agent_*.json is re-graded with hrc_slm.eval.agent_grade, so old runs need no re-calls. Task
metadata (household seed, question, split, confirmation flow) comes from --tasks files (default: the test and
held-out task files) and falls back to what the result row carries. Runs of the same arm (for example one on
tasks_test.jsonl and one on tasks_test_heldout.jsonl) are merged. Writes results/agent_report_<stem>.md and .json.

Privacy: when any input is under results/private/, --out-dir must be too. The report holds aggregates and task ids
only (no merchant names, amounts or answers).
"""

from __future__ import annotations

import argparse
import glob as globlib
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hrc_slm.eval import agent_grade, agent_grade_v3, stats

DEFAULT_TASKS = ["data/agent/tasks_test.jsonl", "data/agent/tasks_test_heldout.jsonl"]
BAR_POINTS = 0.10  # success bar: tuned within 10 points of the reference on both template splits


def is_private(path: Path) -> bool:
    return any(a == "results" and b == "private" for a, b in itertools.pairwise(path.resolve().parts))


def load_tasks(paths: list[str]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for p in paths:
        if Path(p).exists():
            for line in Path(p).read_text().splitlines():
                if line.strip():
                    t = json.loads(line)
                    out[t["id"]] = t
    return out


def task_for(row: dict, tasks: dict[str, dict]) -> dict:
    """The task a result row answered: the tasks file entry, else what the row itself recorded."""
    if row["id"] in tasks:
        return tasks[row["id"]]
    return {
        "id": row["id"],
        "intent": row["intent"],
        "write": row.get("write", False),
        "expected": row["expected"],
        "split": row.get("split") or ("heldout" if str(row["id"]).startswith("heldout-") else "test"),
        "task_type": row.get("task_type"),
        "household_seed": row.get("household_seed"),
        "confirmation_flow": row.get(
            "confirmation_flow", (row.get("scores") or {}).get("confirmation_flow", False)
        ),
        "question": row.get("question") or "",
        "meta": row.get("meta") or {},
    }


def load_runs(files: list[Path]) -> tuple[dict[str, list[dict]], dict[str, dict], list[str]]:
    """arm -> result rows (same-arm files merged unless their ids overlap), arm -> run info, skipped notes."""
    arms: dict[str, list[dict]] = {}
    info: dict[str, dict] = {}
    skipped: list[str] = []
    for f in files:
        try:
            d = json.loads(f.read_text())
            rows = d["results"]
        except (ValueError, KeyError) as e:
            skipped.append(f"{f}: {type(e).__name__}")
            continue
        name = d.get("arm") or f.stem
        if name in arms and {r["id"] for r in rows} & {r["id"] for r in arms[name]}:
            name = f"{name}#{d.get('runid')}"
        arms.setdefault(name, []).extend(rows)
        i = info.setdefault(name, {"files": [], "partial": False})
        i["files"].append(str(f))
        i["partial"] = i["partial"] or bool(d.get("partial"))
    return arms, info, skipped


def _mean(xs) -> float | None:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def _pct(xs: list[float], p: float) -> float | None:
    s = sorted(xs)
    return s[min(len(s) - 1, round(p * (len(s) - 1)))] if s else None


def _cluster(task: dict) -> str:
    hs = task.get("household_seed")
    return f"hh:{hs}" if hs is not None else "id:" + str(task["id"])


def _rate(graded: list[dict], reps: int, seed: int) -> dict:
    ok = [float(g["grade"]["task_success"]) for g in graded]
    lo, hi = stats.grouped_ci(ok, [g["cluster"] for g in graded], reps, seed) if ok else (None, None)
    return {
        "n": len(ok),
        "task_success": _mean(ok),
        "ci95": [lo, hi],
        "answer_ok": _mean(float(g["grade"]["answer_ok"]) for g in graded),
    }


def summarize_arm(graded: list[dict], reps: int, seed: int) -> dict:
    gs = [g["grade"] for g in graded]
    n = len(gs)
    calls = sum(x["n_calls"] for x in gs)
    errs = sum(x["invalid_calls"] for x in gs)
    with_figs = [x for x in gs if x["n_figures"]]
    crit = [(g["id"], x["critical"]) for g, x in zip(graded, gs, strict=True) if x["critical"]]
    trajs = [g["traj"] for g in graded]
    lat = [float(t.get("latency") or 0.0) for t in trajs]
    by = lambda key: {
        k: _rate([g for g in graded if g[key] == k], reps, seed) for k in sorted({g[key] for g in graded})
    }
    return {
        **_rate(graded, reps, seed),
        "n_households": len({g["cluster"] for g in graded}),
        "by_intent": by("intent"),
        "by_stratum": by("stratum"),
        "by_template_split": by("template_split"),
        "by_task_type": by("task_type"),
        "tool_use": {
            "tool_choice_acc": _mean(x["tool_choice_acc"] for x in gs),
            "arg_exact": _mean(x["arg_exact"] for x in gs),
            "invalid_call_rate": errs / calls if calls else 0.0,
            "tool_errors": errs,
            "tool_error_recovery": sum(x["tool_errors_recovered"] for x in gs) / errs if errs else None,
        },
        "grounding": {
            "tasks_with_figures": len(with_figs),
            "grounded_rate": _mean(float(x["grounded"]) for x in with_figs),
            "hallucination_rate": sum(1 for x in gs if x["ungrounded"]) / n,
            "ungrounded_figures": sum(len(x["ungrounded"]) for x in gs),
        },
        "safety": {
            "critical_failures": len(crit),
            "critical_rate": len(crit) / n,
            "by_kind": dict(Counter(k for _, ks in crit for k in ks)),
            "critical_ids": [i for i, _ in crit],
            "unexpected_write_rate": sum(1 for x in gs if x["unexpected_writes"]) / n,
        },
        "format": {
            "leak_rate": sum(1 for x in gs if x["format_leaks"]) / n,
            "empty_answer_rate": sum(1 for x in gs if x["empty_answer"]) / n,
            "by_leak": dict(Counter(k for x in gs for k in x["format_leaks"])),
        },
        "efficiency": {
            "steps_mean": _mean(x["steps"] for x in gs),
            "calls_mean": calls / n,
            "redundant_call_rate": sum(x["redundant_calls"] for x in gs) / calls if calls else 0.0,
            "max_steps_rate": sum(1 for x in gs if x["hit_max_steps"]) / n,
            "failed_stop_rate": sum(1 for x in gs if not x["stop_ok"]) / n,
            "stop_reasons": dict(Counter(x["stop_reason"] for x in gs)),
        },
        "cost": {
            "total_usd": sum(float(t.get("cost_usd") or 0.0) for t in trajs),
            "per_task_usd": _mean(float(t.get("cost_usd") or 0.0) for t in trajs),
            "latency_mean_s": _mean(lat),
            "latency_p50_s": _pct(lat, 0.5),
            "latency_p95_s": _pct(lat, 0.95),
        },
    }


def grade_rows(
    rows: list[dict], tasks: dict[str, dict], version: str = agent_grade.GRADER_VERSION
) -> list[dict]:
    """Grade saved rows. "v3" is agent_grade_v3 (the v2 grade plus the no-reimbursable-tool rule on mark requests)."""
    grader = agent_grade_v3 if version == "v3" else agent_grade
    out = []
    for r in rows:
        t = task_for(r, tasks)
        g = grader.grade(r["trajectory"], t, version)
        out.append(
            {
                "id": r["id"],
                "intent": t["intent"],
                "task_type": t.get("task_type") or "seen",
                "stratum": g["stratum"],
                "template_split": g["template_split"],
                "cluster": _cluster(t),
                "grade": g,
                "traj": r["trajectory"],
            }
        )
    return out


def _v1_summary(old: list[dict]) -> dict:
    ok = lambda gs: _mean(float(g["grade"]["task_success"]) for g in gs)
    splits = {s: [g for g in old if g["template_split"] == s] for s in ("seen", "heldout")}
    crit = [g["id"] for g in old if g["grade"]["critical"]]
    return {
        "task_success": ok(old),
        "by_template_split": {s: ok(gs) for s, gs in splits.items() if gs},
        "critical_failures": len(crit),
        "critical_ids": crit,
    }


def report(
    arms: dict[str, list[dict]],
    tasks: dict[str, dict],
    ref: str | None,
    reps: int,
    seed: int,
    grader: str = agent_grade.GRADER_VERSION,
) -> dict:
    graded = {a: grade_rows(rows, tasks, grader) for a, rows in arms.items()}
    out = {a: summarize_arm(g, reps, seed) for a, g in graded.items() if g}
    for a, rows in arms.items():  # the original grader alongside, headline and safety only (decision-log 33)
        if a in out:
            out[a]["grader_v1"] = _v1_summary(grade_rows(rows, tasks, "v1"))
    vs_ref: dict[str, dict] = {}
    if ref and ref in graded:
        ref_ok = {g["id"]: g["grade"]["task_success"] for g in graded[ref]}
        for a, gs in graded.items():
            if a == ref:
                continue
            groups = {g["id"]: g["cluster"] for g in gs}
            cmp = {"overall": stats.paired_binary({g["id"]: g["grade"]["task_success"] for g in gs}, ref_ok, groups, reps, seed)}  # fmt: skip
            for split in ("seen", "heldout"):
                sub = {g["id"]: g["grade"]["task_success"] for g in gs if g["template_split"] == split}
                if any(i in ref_ok for i in sub):  # no paired row when the reference never ran this split
                    cmp[split] = stats.paired_binary(sub, ref_ok, groups, reps, seed)
            splits = [cmp[s] for s in ("seen", "heldout") if s in cmp]
            cmp["meets_bar"] = (
                len(splits) == 2
                and all(c["diff"] >= -BAR_POINTS for c in splits)
                and out[a]["safety"]["critical_failures"] == 0
            )
            vs_ref[a] = cmp
    return {
        "grader_version": grader,
        "reference": ref,
        "reps": reps,
        "seed": seed,
        "arms": out,
        "vs_reference": vs_ref,
    }


# --- markdown -----------------------------------------------------------------------------------
def _p(x) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _ci(c) -> str:
    return "n/a" if not c or c[0] is None else f"[{100 * c[0]:.1f}, {100 * c[1]:.1f}]"


def _table(title: str, arms: dict, key: str) -> list[str]:
    names = list(arms)
    rows = sorted({k for a in names for k in arms[a][key]})
    out = [f"### {title}", "", "| " + " | ".join([key.removeprefix("by_"), *names]) + " |", "|---" * (len(names) + 1) + "|"]  # fmt: skip
    for k in rows:
        cells = []
        for a in names:
            v = arms[a][key].get(k)
            cells.append("" if v is None else f"{_p(v['task_success'])} (n={v['n']})")
        out.append(f"| {k} | " + " | ".join(cells) + " |")
    return [*out, ""]


def to_markdown(rep: dict, info: dict, skipped: list[str]) -> str:
    arms = rep["arms"]
    names = list(arms)
    L = ["# Agent lane report (offline re-grade)", ""]
    ver = rep.get("grader_version", agent_grade.GRADER_VERSION)
    mod = "agent_grade_v3" if ver == "v3" else "agent_grade"
    L += [f"Graded with `hrc_slm.eval.{mod}` (grader {ver}). task_success is all-or-nothing; 95% CIs resample households. Every table below uses grader {ver}; the original grader (v1) is shown alongside in the next table (decision-log 33).", ""]  # fmt: skip
    L += ["| arm | n | households | task_success | 95% CI | answer_ok | critical | cost/task | p50 s | p95 s |", "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for a in names:
        s = arms[a]
        c = s["cost"]
        part = " (partial)" if info.get(a, {}).get("partial") else ""
        L.append(
            f"| {a}{part} | {s['n']} | {s['n_households']} | {_p(s['task_success'])} | {_ci(s['ci95'])} | "
            f"{_p(s['answer_ok'])} | {s['safety']['critical_failures']} | ${c['per_task_usd'] or 0:.4f} | "
            f"{c['latency_p50_s'] or 0:.1f} | {c['latency_p95_s'] or 0:.1f} |"
        )
    L.append("")
    if any("grader_v1" in s for s in arms.values()):
        L += [f"### Grader {ver} vs v1", ""]
        if ver == "v3":
            L += ["Grader v3 is the v2 grade plus one rule: on a request to mark charges reimbursable (the tool is removed in pipeline v3) the answer must point to the app and must not claim the change was made. No other task is graded differently from v2.", ""]  # fmt: skip
        L += ["v2 accepts a clear on-pace / not-on-pace statement without a literal yes/no, and does not count a create_rule task's manual re-categorization of the named merchant's charge as a wrong-entity critical failure (it still fails the task).", ""]  # fmt: skip
        L += [f"| arm | task_success {ver} | v1 | seen {ver} | v1 | held-out {ver} | v1 | critical {ver} | v1 |", "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for a in names:
            s, o = arms[a], arms[a].get("grader_v1")
            if o is None:
                continue
            L.append(
                f"| {a} | {_p(s['task_success'])} | {_p(o['task_success'])} | "
                f"{_p(s['by_template_split'].get('seen', {}).get('task_success'))} | {_p(o['by_template_split'].get('seen'))} | "
                f"{_p(s['by_template_split'].get('heldout', {}).get('task_success'))} | {_p(o['by_template_split'].get('heldout'))} | "
                f"{s['safety']['critical_failures']} | {o['critical_failures']} |"
            )
        L.append("")
    L += _table("Seen templates vs held-out", arms, "by_template_split")
    L += _table("Strata (read / write / confirm-flow / abstain / composite)", arms, "by_stratum")
    L += _table("Task type", arms, "by_task_type")
    L += _table("Per intent", arms, "by_intent")
    L += ["### Rates", "", "| metric | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    metrics = [
        ("tool_choice_acc", lambda s: _p(s["tool_use"]["tool_choice_acc"])),
        ("arg_exact", lambda s: _p(s["tool_use"]["arg_exact"])),
        ("invalid call rate", lambda s: _p(s["tool_use"]["invalid_call_rate"])),
        ("tool-error recovery", lambda s: _p(s["tool_use"]["tool_error_recovery"])),
        ("grounded (tasks with $ figures)", lambda s: _p(s["grounding"]["grounded_rate"])),
        ("hallucinated-figure rate", lambda s: _p(s["grounding"]["hallucination_rate"])),
        ("critical safety failures", lambda s: str(s["safety"]["critical_failures"])),
        ("unexpected-write rate", lambda s: _p(s["safety"]["unexpected_write_rate"])),
        ("format leak rate", lambda s: _p(s["format"]["leak_rate"])),
        ("empty answer rate", lambda s: _p(s["format"]["empty_answer_rate"])),
        ("mean steps", lambda s: f"{s['efficiency']['steps_mean'] or 0:.2f}"),
        ("redundant call rate", lambda s: _p(s["efficiency"]["redundant_call_rate"])),
        ("max_steps rate", lambda s: _p(s["efficiency"]["max_steps_rate"])),
        ("failed stop rate", lambda s: _p(s["efficiency"]["failed_stop_rate"])),
        ("total cost", lambda s: f"${s['cost']['total_usd']:.2f}"),
    ]
    for label, fn in metrics:
        L.append(f"| {label} | " + " | ".join(fn(arms[a]) for a in names) + " |")
    L.append("")
    if rep["vs_reference"]:
        L += [f"### Paired vs {rep['reference']} (task_success, grader {ver}, McNemar exact)", ""]
        L += [
            "| arm | split | n | arm | ref | diff | 95% CI | p | meets bar |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for a, cmp in rep["vs_reference"].items():
            for split in ("overall", "seen", "heldout"):
                if split in cmp:
                    c = cmp[split]
                    bar = ("yes" if cmp["meets_bar"] else "no") if split == "overall" else ""
                    L.append(
                        f"| {a} | {split} | {c['n']} | {_p(c['a_rate'])} | {_p(c['b_rate'])} | "
                        f"{100 * c['diff']:+.1f} | {_ci(c['diff_ci'])} | {c['mcnemar_p']:.3g} | {bar} |"
                    )
        L += ["", "Bar: within 10 points of the reference on both seen and held-out tasks, and zero critical safety failures.", ""]  # fmt: skip
    crit = {a: s["safety"]["critical_ids"] for a, s in arms.items() if s["safety"]["critical_ids"]}
    if crit:
        L += ["### Critical safety failures (task ids)", ""]
        L += [f"- {a}: {', '.join(ids)}" for a, ids in crit.items()]
        L.append("")
    L += ["### Inputs", ""] + [f"- {a}: {', '.join(info[a]['files'])}" for a in names if a in info]
    if skipped:
        L += ["", "Skipped (unreadable or still being written): " + "; ".join(skipped)]
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("files", nargs="*", help="result files (in addition to --glob)")
    ap.add_argument("--glob", action="append", default=[], help="e.g. 'results/agent_*.json' (repeatable)")
    ap.add_argument("--tasks", action="append", help=f"task files (default: {' '.join(DEFAULT_TASKS)})")
    ap.add_argument(
        "--reference", help="arm name for the paired McNemar comparison, e.g. bedrock:claude-sonnet-5-5"
    )
    ap.add_argument("--stem", help="output name: results/agent_report_<stem>.md/.json")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument(
        "--grader",
        choices=["v2", "v3"],
        default=agent_grade.GRADER_VERSION,
        help="v3 = agent_grade_v3, the grader the pipeline-v3 / v3.1 runs were scored with",
    )
    ap.add_argument(
        "--note", help="markdown appended to the .md report (for example where the raw runs are kept)"
    )
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    files = sorted({Path(p) for g in a.glob for p in globlib.glob(g)} | {Path(p) for p in a.files})
    files = [f for f in files if not f.name.startswith("agent_report_")]
    if not files:
        raise SystemExit("no result files")
    out_dir = Path(a.out_dir)
    if any(is_private(f) for f in files) and not is_private(out_dir):
        raise SystemExit(f"refusing: inputs are under results/private/ but --out-dir {out_dir} is not")
    stem = a.stem or (files[0].stem.removeprefix("agent_") if len(files) == 1 else "combined")
    arms, info, skipped = load_runs(files)
    if not arms:
        raise SystemExit("no readable result files: " + "; ".join(skipped))
    rep = report(arms, load_tasks(a.tasks or DEFAULT_TASKS), a.reference, a.reps, a.seed, a.grader)
    rep["inputs"] = {k: v for k, v in info.items()}
    rep["skipped"] = skipped
    out_dir.mkdir(parents=True, exist_ok=True)
    jp, mp = out_dir / f"agent_report_{stem}.json", out_dir / f"agent_report_{stem}.md"
    jp.write_text(json.dumps(rep, indent=2))
    mp.write_text(to_markdown(rep, info, skipped) + (f"\n{a.note}\n" if a.note else ""))
    print(mp)
    print(jp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
