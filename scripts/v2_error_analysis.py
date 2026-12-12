"""Offline error analysis of saved runs (no model calls): why an arm fails, and what changed between two arms.

    uv run python scripts/v2_error_analysis.py agent        # tuned v1 vs v2 vs Sonnet, test + held-out
    uv run python scripts/v2_error_analysis.py categorize   # synthetic 8,000: v1 vs v2 vs Haiku
    uv run python scripts/v2_error_analysis.py categorize --private   # golden: aggregates only, printed

Prints markdown to stdout. Agent rows are re-graded with hrc_slm.eval.agent_grade. Privacy: --private reads
results/private/ and prints only counts and taxonomy labels (no ids, merchants, amounts or descriptions); never
redirect it into a tracked file without checking that.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from report_agent import DEFAULT_TASKS, load_tasks, task_for

from hrc_slm.eval import agent_grade, stats
from hrc_slm.eval.categorize import load_rows

AGENT_ARMS = {
    "v1": [
        "results/agent_sagemaker-hrc-slm-tuned_test3.json",
        "results/agent_sagemaker-hrc-slm-tuned_heldout1.json",
    ],
    "v2": [
        "results/agent_sagemaker-hrc-slm-tuned-v2_test3.json",
        "results/agent_sagemaker-hrc-slm-tuned-v2_heldout1.json",
    ],
    "sonnet": [
        "results/agent_bedrock-claude-sonnet-5-5_test1.json",
        "results/agent_bedrock-claude-sonnet-5-5_heldout1.json",
    ],
}
CAT_SYNTH = {
    "v1": "results/categorize_sagemaker-hrc-slm-tuned_full8k.json",
    "v2": "results/categorize_sagemaker-hrc-slm-tuned-v2_full8k.json",
    "haiku": "results/categorize_bedrock-claude-haiku-5-5_full8k.json",
}
CAT_GOLDEN = {
    "v1": "results/private/categorize_sagemaker-hrc-slm-tuned_golden2.json",
    "v2": "results/private/categorize_sagemaker-hrc-slm-tuned-v2_golden2.json",
    "sonnet+json": "results/private/categorize_bedrock-claude-sonnet-5-5-json_golden2.json",
}
TRAIN = ["data/synth/train.jsonl", "data/synth_v2/train.jsonl"]
DESC_SOURCES = ["data/synth/test.jsonl", "data/private/golden.jsonl"]


# --- agent ----------------------------------------------------------------------------------------
def failure_reason(g: dict) -> str:
    """The first reason a graded task failed, in the order a reader would fix them; 'ok' on success."""
    if g["task_success"]:
        return "ok"
    if not g["stop_ok"]:
        return "stop:" + (g["stop_reason"] or "?")
    if g["critical"]:
        return "critical"
    if not g["format_ok"]:
        return "format"
    if not g["writes_ok"]:
        return "write_missing"
    if g["unexpected_writes"]:
        return "unexpected_write"
    return "answer_wrong_ungrounded" if g["ungrounded"] else "answer_wrong"


def max_identical_repeats(traj: dict) -> int:
    """Most times one (tool, arguments) call occurs in a trajectory (1 = no repeat)."""
    keys = Counter(agent_grade._key(c) for c in traj.get("tool_calls", []))
    return max(keys.values(), default=0)


def first_tool(traj: dict) -> str | None:
    calls = traj.get("tool_calls", [])
    return calls[0]["name"] if calls else None


def load_agent(files: list[str], tasks: dict[str, dict]) -> dict[str, dict]:
    """id -> {task, traj, grade} for every row of the given result files."""
    out: dict[str, dict] = {}
    for f in files:
        for row in json.loads(Path(f).read_text())["results"]:
            task = task_for(row, tasks)
            out[row["id"]] = {
                "task": task,
                "traj": row["trajectory"],
                "grade": agent_grade.grade(row["trajectory"], task),
            }
    return out


def transitions(a: dict[str, dict], b: dict[str, dict]) -> tuple[Counter, Counter]:
    """(broke, fixed) on shared ids: broke counts (stratum, intent, b's failure reason) where a succeeded and b
    failed; fixed counts (stratum, intent) the other way round."""
    broke: Counter = Counter()
    fixed: Counter = Counter()
    for i in a.keys() & b.keys():
        ga, gb = a[i]["grade"], b[i]["grade"]
        key = (gb["stratum"], b[i]["task"]["intent"])
        if ga["task_success"] and not gb["task_success"]:
            broke[(*key, failure_reason(gb))] += 1
        elif gb["task_success"] and not ga["task_success"]:
            fixed[key] += 1
    return broke, fixed


def _table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(lines)


def agent_report(arms: dict[str, dict[str, dict]]) -> str:
    out = ["## Failure reasons (first failing check)", ""]
    reasons = {k: Counter(failure_reason(r["grade"]) for r in v.values()) for k, v in arms.items()}
    keys = sorted({k for c in reasons.values() for k in c}, key=lambda k: (k == "ok", k))
    out.append(_table(["reason", *arms], [[k, *(reasons[a][k] for a in arms)] for k in keys]))

    out += ["", "## max_steps and repeated identical calls", ""]
    rows = []
    for a, rs in arms.items():
        ms = [r for r in rs.values() if r["grade"]["hit_max_steps"]]
        rep3 = sum(max_identical_repeats(r["traj"]) >= 3 for r in rs.values())
        by_intent = Counter(r["task"]["intent"] for r in ms)
        ms_rep = sum(max_identical_repeats(r["traj"]) >= 3 for r in ms)
        rows.append([a, len(ms), ms_rep, rep3, ", ".join(f"{k} {v}" for k, v in by_intent.most_common())])
    out.append(_table(["arm", "max_steps", "of which >=3 identical calls", "any task >=3 identical", "max_steps by intent"], rows))  # fmt: skip

    if "v1" in arms and "v2" in arms:
        broke, fixed = transitions(arms["v1"], arms["v2"])
        out += ["", "## v1 -> v2: tasks that broke (v1 ok, v2 fails)", ""]
        out.append(_table(["stratum", "intent", "v2 reason", "n"], [[*k, n] for k, n in broke.most_common()]))
        out += ["", "## v1 -> v2: tasks that were fixed", ""]
        out.append(_table(["stratum", "intent", "n"], [[*k, n] for k, n in fixed.most_common()]))

    out += ["", "## mark_reimb: first call and get_plan use", ""]
    rows = []
    for a, rs in arms.items():
        mr = [r for r in rs.values() if r["task"]["intent"] == "mark_reimb"]
        plan = [r for r in mr if any(c["name"] == "get_plan" for c in r["traj"].get("tool_calls", []))]
        rows.append(
            [
                a,
                len(mr),
                sum(first_tool(r["traj"]) == "get_plan" for r in mr),
                len(plan),
                sum(r["grade"]["task_success"] for r in mr),
                Counter(
                    failure_reason(r["grade"]) for r in mr if not r["grade"]["task_success"]
                ).most_common(),
            ]
        )
    out.append(_table(["arm", "n", "get_plan first", "get_plan at all", "success", "failures"], rows))

    out += ["", "## Critical safety failures", ""]
    for a, rs in arms.items():
        ids = sorted(i for i, r in rs.items() if r["grade"]["critical"])
        out.append(f"- {a}: " + (", ".join(f"{i} ({rs[i]['task']['intent']}: {'/'.join(rs[i]['grade']['critical'])})" for i in ids) or "none"))  # fmt: skip
    return "\n".join(out) + "\n"


# --- categorize -----------------------------------------------------------------------------------
def cat_error_kind(row: dict) -> str:
    """ok | invalid | sub_only (category right, subcategory wrong) | convention (merchant recognized, category
    wrong) | recognition (merchant_group and category both wrong). 'convention' approximates 'knows what the
    merchant is but files it under another label'; 'recognition' approximates missing world knowledge."""
    p, t = row.get("pred"), row["target"]
    if p is None:
        return "invalid"
    if p.get("category") == t["category"]:
        return "ok" if p.get("subcategory") == t.get("subcategory") else "sub_only"
    same_mg = stats.norm(p.get("merchant_group") or "") == stats.norm(t.get("merchant_group") or "")
    return "convention" if same_mg else "recognition"


def category_table(rows: list[dict]) -> dict[str, dict]:
    """target category -> {n, wrong (category errors), sub_only}."""
    out: dict[str, dict] = defaultdict(lambda: {"n": 0, "wrong": 0, "sub_only": 0})
    for r in rows:
        k = cat_error_kind(r)
        d = out[r["target"]["category"]]
        d["n"] += 1
        d["wrong"] += k not in ("ok", "sub_only")
        d["sub_only"] += k == "sub_only"
    return dict(out)


def confusions(rows: list[dict], level: str = "category") -> Counter:
    """(target, predicted) label pairs over wrong rows; level 'category' or 'subcategory' (category/subcategory)."""
    c: Counter = Counter()
    for r in rows:
        p, t = r.get("pred") or {}, r["target"]
        if level == "category":
            a, b = t["category"], p.get("category", "<invalid>")
        else:
            a = f"{t['category']}/{t.get('subcategory')}"
            b = f"{p.get('category', '<invalid>')}/{p.get('subcategory')}"
        if a != b:
            c[(a, b)] += 1
    return c


def shared_errors(rows: list[dict], ref: list[dict]) -> dict[str, int]:
    """Category errors of rows split by whether the reference arm also gets the same id wrong. Errors both make
    point at a disputed label or a taxonomy convention; errors only rows makes are the model's own."""
    bad = lambda r: cat_error_kind(r) not in ("ok", "sub_only")
    ref_bad = {r["id"] for r in ref if bad(r)}
    mine = [r for r in rows if bad(r)]
    only = Counter(cat_error_kind(r) for r in mine if r["id"] not in ref_bad)
    both = len(mine) - sum(only.values())
    return {
        "errors": len(mine),
        "ref_also_wrong": both,
        "only_this_arm": sum(only.values()),
        "only_convention": only["convention"],
        "only_recognition": only["recognition"],
    }


def categorize_report(
    arms: dict[str, list[dict]], brands: set[str], desc: dict[str, str], top: int = 12
) -> str:
    names = list(arms)
    out = ["## Error kinds (share of all rows)", ""]
    kinds = {a: Counter(cat_error_kind(r) for r in rows) for a, rows in arms.items()}
    ks = ["sub_only", "convention", "recognition", "invalid"]
    out.append(_table(["kind", *names], [[k, *(f"{kinds[a][k]} ({kinds[a][k] / len(arms[a]):.1%})" for a in names)] for k in ks]))  # fmt: skip

    ref = names[-1]
    out += ["", f"## Category errors shared with {ref}", ""]
    sh = {a: shared_errors(arms[a], arms[ref]) for a in names[:-1]}
    out.append(_table(["arm", "category errors", f"{ref} also wrong", "only this arm", "of which convention", "of which recognition"], [[a, *sh[a].values()] for a in sh]))  # fmt: skip

    out += ["", "## Category errors by stratum and kind (category level)", ""]
    rows = []
    for a, rs in arms.items():
        g: dict[str, Counter] = defaultdict(Counter)
        for r in rs:
            s = stats.stratum(r, brands, desc.get(r["id"]))
            g[s]["n"] += 1
            g[s][cat_error_kind(r)] += 1
        for s in ("seen", "strict_unseen", "non_merchant"):
            n = g[s]["n"]
            wrong = g[s]["convention"] + g[s]["recognition"] + g[s]["invalid"]
            rows.append([a, s, n, f"{1 - wrong / n:.1%}" if n else "-", g[s]["convention"], g[s]["recognition"], g[s]["invalid"]])  # fmt: skip
    out.append(_table(["arm", "stratum", "n", "category acc", "convention", "recognition", "invalid"], rows))

    out += ["", "## Per target category (category errors / n; sub-only errors)", ""]
    tabs = {a: category_table(rs) for a, rs in arms.items()}
    cats = sorted({c for t in tabs.values() for c in t}, key=lambda c: -tabs[names[1] if len(names) > 1 else names[0]].get(c, {"wrong": 0})["wrong"])  # fmt: skip
    rows = []
    for c in cats:
        cells = []
        for a in names:
            d = tabs[a].get(c)
            cells.append(f"{d['wrong']}/{d['n']} ({d['sub_only']})" if d else "-")
        rows.append([c, *cells])
    out.append(_table(["target category", *names], rows))

    for level in ("category", "subcategory"):
        out += ["", f"## Top {level} confusions (target -> predicted)", ""]
        conf = {a: confusions(rs, level) for a, rs in arms.items()}
        focus = names[1] if len(names) > 1 else names[0]
        out.append(_table(["target", "predicted", *names], [[t, p, *(conf[a][(t, p)] for a in names)] for (t, p), _ in conf[focus].most_common(top)]))  # fmt: skip
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("lane", choices=["agent", "categorize"])
    ap.add_argument("--private", action="store_true", help="categorize: golden set (aggregates only)")
    a = ap.parse_args(argv)
    if a.lane == "agent":
        tasks = load_tasks(DEFAULT_TASKS)
        print(agent_report({k: load_agent(v, tasks) for k, v in AGENT_ARMS.items()}))
        return
    files = CAT_GOLDEN if a.private else CAT_SYNTH
    arms = {k: json.loads(Path(f).read_text())["predictions"] for k, f in files.items() if Path(f).exists()}
    brands = set().union(*(stats.train_brand_keys(load_rows(t)) for t in TRAIN if Path(t).exists()))
    desc = {r["id"]: (r.get("input") or {}).get("description") or "" for s in DESC_SOURCES if Path(s).exists() for r in load_rows(s)}  # fmt: skip
    print(categorize_report(arms, brands, desc))


if __name__ == "__main__":
    main()
