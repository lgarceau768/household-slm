"""Operator label review of the private real golden set (offline; no model calls).

Two modes:

    # 1. Build a local review sheet (open it in a browser; never publish it)
    uv run python scripts/label_review.py sheet
    #    -> results/private/label_review.html; its Export button saves label_decisions.json

    # 2. Apply the exported decisions and re-score every saved golden result
    uv run python scripts/label_review.py apply --decisions results/private/label_decisions.json
    #    -> data/private/golden_v2.jsonl and results/private/label_review_rescore.{json,md}

Groups under review: merchant groups (stats.cluster_key) whose rows carry more than one category
("conflicting"), plus groups where at least --min-arms Claude arms each get at least half of the
group's rows wrong ("disputed"). Accuracy is category-level, as in hrc_slm.eval.stats.

Privacy: every output must sit under data/private/ or results/private/; stdout and the rescore
report hold aggregate counts only.
"""

from __future__ import annotations

import argparse
import glob
import html
import itertools
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hrc_slm.eval import stats
from hrc_slm.taxonomy import CATEGORIES

GOLDEN = "data/private/golden.jsonl"
ARM_GLOB = "results/private/categorize_*_golden2.json"
SHEET = "results/private/label_review.html"
GOLDEN_V2 = "data/private/golden_v2.jsonl"
RESCORE = "results/private/label_review_rescore"
DEFAULT_REF = "bedrock:claude-haiku-5-5"
MAX_SAMPLES = 3


def is_private(path: Path) -> bool:
    parts = path.resolve().parts
    return any(a in ("data", "results") and b == "private" for a, b in itertools.pairwise(parts))


def require_private(*paths: Path) -> None:
    for p in paths:
        if not is_private(p):
            raise SystemExit(f"refusing: {p} is not under data/private/ or results/private/")


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_arms(files: list[Path]) -> dict[str, list[dict]]:
    arms: dict[str, list[dict]] = {}
    for f in files:
        d = json.loads(f.read_text())
        name = d["arm"] if d["arm"] not in arms else f"{d['arm']}#{d['runid']}"
        arms[name] = d["predictions"]
    return arms


def label(t: dict) -> str:
    return f"{t.get('category')} / {t.get('subcategory') or ''}".rstrip(" /")


def group_rows(gold: list[dict]) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in gold:
        groups[stats.cluster_key(r)].append(r)
    return dict(groups)


def select_groups(
    groups: dict[str, list[dict]], arms: dict[str, list[dict]], min_arms: int = 2
) -> dict[str, list[str]]:
    """Group key -> reasons ('conflicting', 'disputed'), for the groups worth a human look."""
    by_id = {a: {p["id"]: p for p in rows} for a, rows in arms.items()}
    claude = [a for a in arms if "claude" in a]
    out: dict[str, list[str]] = {}
    for key, rows in groups.items():
        reasons = []
        if len({r["target"]["category"] for r in rows}) > 1:
            reasons.append("conflicting")
        disputing = 0
        for a in claude:
            preds = [by_id[a][r["id"]] for r in rows if r["id"] in by_id[a]]
            if preds and 2 * sum(not stats.correct(p) for p in preds) >= len(preds):
                disputing += 1
        if disputing >= min_arms:
            reasons.append("disputed")
        if reasons:
            out[key] = reasons
    return out


def summarize(key: str, rows: list[dict], reasons: list[str], arms: dict[str, list[dict]]) -> dict:
    by_id = {a: {p["id"]: p for p in rs} for a, rs in arms.items()}
    preds = {}
    for a in arms:
        c = Counter(
            label(by_id[a][r["id"]]["pred"]) if by_id[a][r["id"]].get("pred") else "(invalid)"
            for r in rows
            if r["id"] in by_id[a]
        )
        preds[a] = c.most_common()
    descs = Counter((r.get("input") or {}).get("description") or "" for r in rows)
    names = Counter(r["target"].get("merchant_group") or "" for r in rows)
    return {
        "key": key,
        "name": names.most_common(1)[0][0] or key,
        "n": len(rows),
        "reasons": reasons,
        "labels": Counter(label(r["target"]) for r in rows).most_common(),
        "preds": preds,
        "samples": [d for d, _ in descs.most_common(MAX_SAMPLES) if d],
    }


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Golden label review (private)</title>
<style>
body{font:14px/1.4 system-ui,sans-serif;max-width:1100px;margin:1em auto;padding:0 1em;color:#222}
.card{border:1px solid #ccc;border-radius:6px;padding:.6em 1em;margin:1em 0}
.card.done{border-color:#4a4;background:#f6fff6}
table{border-collapse:collapse;margin:.3em 0}td,th{border:1px solid #ddd;padding:2px 6px;text-align:left;vertical-align:top}
.tag{font-size:12px;padding:1px 6px;border-radius:8px;background:#eee;margin-left:.4em}
code{background:#f3f3f3;padding:0 3px}#bar{position:sticky;top:0;background:#fff;padding:.5em 0;border-bottom:1px solid #ccc}
</style></head><body>
<h1>Golden label review <small>(private, local only)</small></h1>
<p>__INTRO__</p>
<p>For each merchant group choose <b>keep</b> (every row keeps its current label) or <b>change to</b> (every row
in the group gets the chosen category / subcategory). Choices are kept in this browser (localStorage) until you
export. Accuracy is scored on the category.</p>
<div id="bar"><span id="progress"></span> <button id="export">Export decisions JSON</button>
<button id="clear">Clear saved choices</button></div>
<div id="groups"></div>
<script id="data" type="application/json">__DATA__</script>
<script>
const D = JSON.parse(document.getElementById('data').textContent);
const KEY = 'label_review:' + D.created;
const state = JSON.parse(localStorage.getItem(KEY) || '{}');
const save = () => { localStorage.setItem(KEY, JSON.stringify(state)); progress(); };
const el = (t, props = {}, kids = []) => { const e = document.createElement(t); Object.assign(e, props);
  for (const k of kids) e.append(k); return e; };
function table(head, rows) {
  const t = el('table'); t.append(el('tr', {}, head.map(h => el('th', {textContent: h}))));
  for (const r of rows) t.append(el('tr', {}, r.map(c => el('td', {textContent: String(c)}))));
  return t;
}
function progress() {
  const n = D.groups.filter(g => state[g.key] && state[g.key].action).length;
  document.getElementById('progress').textContent = n + ' of ' + D.groups.length + ' groups decided';
  for (const g of D.groups) document.getElementById('g-' + g.i).classList.toggle('done', !!(state[g.key] || {}).action);
}
D.groups.forEach((g, i) => {
  g.i = i; const s = state[g.key] = state[g.key] || {};
  const card = el('div', {className: 'card', id: 'g-' + i});
  const h = el('h3', {textContent: (i + 1) + '. ' + g.name + ' (' + g.n + ' rows)'});
  for (const r of g.reasons) h.append(el('span', {className: 'tag', textContent: r}));
  card.append(h);
  if (g.samples.length) card.append(el('div', {}, ['Sample descriptions: ',
    ...g.samples.flatMap((d, j) => [j ? ', ' : '', el('code', {textContent: d})])]));
  card.append(el('div', {textContent: 'Current label(s):'}), table(['label', 'rows'], g.labels));
  card.append(el('div', {textContent: 'What each arm predicted:'}),
    table(['arm', 'predictions (rows)'], Object.entries(g.preds).map(([a, c]) => [a, c.map(([l, n]) => l + ' (' + n + ')').join('; ')])));
  const name = 'act-' + i;
  const keep = el('input', {type: 'radio', name, value: 'keep', checked: s.action === 'keep'});
  const change = el('input', {type: 'radio', name, value: 'change', checked: s.action === 'change'});
  const cat = el('select'); const sub = el('select');
  for (const c of Object.keys(D.taxonomy)) cat.append(el('option', {value: c, textContent: c}));
  const fillSub = () => { sub.replaceChildren(...(D.taxonomy[cat.value].length ? D.taxonomy[cat.value] : ['']).map(x => el('option', {value: x, textContent: x || '(none)'}))); };
  const top = (g.preds[D.suggest] || [])[0];
  const [c0, s0] = s.category ? [s.category, s.subcategory] : (top ? top[0].split(' / ') : [g.labels[0][0].split(' / ')[0], '']);
  cat.value = D.taxonomy[c0] ? c0 : Object.keys(D.taxonomy)[0]; fillSub(); sub.value = s0 || sub.options[0].value;
  if (sub.selectedIndex < 0) sub.selectedIndex = 0;
  const note = el('input', {type: 'text', placeholder: 'note (optional, stays private)', value: s.note || '', size: 50});
  const sync = () => { s.action = keep.checked ? 'keep' : change.checked ? 'change' : undefined;
    if (s.action === 'change') { s.category = cat.value; s.subcategory = sub.value; } else { delete s.category; delete s.subcategory; }
    s.note = note.value; save(); };
  cat.onchange = () => { fillSub(); change.checked = true; sync(); }; sub.onchange = () => { change.checked = true; sync(); };
  keep.onchange = change.onchange = note.oninput = sync;
  card.append(el('div', {}, [el('label', {}, [keep, ' keep']), '   ', el('label', {}, [change, ' change to ']), cat, ' / ', sub, '  ', note]));
  document.getElementById('groups').append(card);
});
progress();
document.getElementById('export').onclick = () => {
  const decisions = D.groups.filter(g => state[g.key].action).map(g => ({group: g.key, ...state[g.key]}));
  const blob = new Blob([JSON.stringify({version: 1, created: D.created, decisions}, null, 2)], {type: 'application/json'});
  const a = el('a', {href: URL.createObjectURL(blob), download: 'label_decisions.json'}); a.click();
};
document.getElementById('clear').onclick = () => { if (confirm('Clear all saved choices?')) { localStorage.removeItem(KEY); location.reload(); } };
</script></body></html>
"""


def render_sheet(summaries: list[dict], created: str, suggest: str, intro: str) -> str:
    data = {"created": created, "suggest": suggest, "taxonomy": CATEGORIES, "groups": summaries}
    # "<" escaped so no description can close the <script> element
    blob = json.dumps(data).replace("<", "\\" + "u003c")
    return PAGE.replace("__INTRO__", html.escape(intro)).replace("__DATA__", blob)


def valid_label(category: str, subcategory: str | None) -> bool:
    subs = CATEGORIES.get(category)
    if subs is None:
        return False
    return (subcategory or "") in subs if subs else not subcategory


def apply_decisions(gold: list[dict], decisions: list[dict]) -> tuple[list[dict], dict]:
    """Return golden rows with the decisions applied, and aggregate counts."""
    groups = group_rows(gold)
    by_group = {}
    for d in decisions:
        g, act = d.get("group"), d.get("action")
        if g not in groups:
            raise SystemExit("decision for a merchant group not in the golden set")
        if act not in ("keep", "change"):
            raise SystemExit(f"unknown action {act!r}")
        if act == "change" and not valid_label(d.get("category"), d.get("subcategory")):
            raise SystemExit(f"label not in the taxonomy: {d.get('category')} / {d.get('subcategory')}")
        if g in by_group:
            raise SystemExit("duplicate decision for one merchant group")
        by_group[g] = d
    counts = Counter()
    out = []
    for r in gold:
        d = by_group.get(stats.cluster_key(r))
        if d is None:
            out.append(r)
            continue
        r = json.loads(json.dumps(r))
        t = r["target"]
        new_sub = d.get("subcategory") or ""
        if d["action"] == "change" and (t["category"], t.get("subcategory") or "") != (
            d["category"],
            new_sub,
        ):
            r["meta"]["original_target"] = {"category": t["category"], "subcategory": t.get("subcategory")}
            counts["rows_category_changed"] += t["category"] != d["category"]
            t["category"], t["subcategory"] = d["category"], new_sub
            r["meta"]["label_review"] = "changed"
            counts["rows_changed"] += 1
        else:
            r["meta"]["label_review"] = "kept"
            counts["rows_kept"] += 1
        out.append(r)
    counts["groups_reviewed"] = len(by_group)
    counts["groups_keep"] = sum(d["action"] == "keep" for d in by_group.values())
    counts["groups_change"] = sum(d["action"] == "change" for d in by_group.values())
    return out, dict(counts)


def retarget(preds: list[dict], targets: dict[str, dict]) -> list[dict]:
    return [{**p, "target": targets[p["id"]]} if p["id"] in targets else p for p in preds]


def arm_stats(rows: list[dict], reps: int, seed: int) -> dict:
    lo, hi = stats.clustered_ci(rows, reps, seed)
    return {
        "n": len(rows),
        "accuracy": stats.accuracy(rows),
        "ci95": [lo, hi],
        "merchant_macro_accuracy": stats.merchant_macro_accuracy(rows),
    }


def rescore(
    arms: dict[str, list[dict]], gold_v2: list[dict], ref: str, reps: int = 2000, seed: int = 0
) -> dict:
    """Score every arm against the original labels (as saved) and the operator-reviewed labels."""
    targets = {r["id"]: r["target"] for r in gold_v2}
    reviewed = {r["id"] for r in gold_v2 if (r.get("meta") or {}).get("label_review")}
    versions = {"original": arms, "reviewed": {a: retarget(p, targets) for a, p in arms.items()}}
    rep: dict = {"ref": ref, "reps": reps, "seed": seed, "n_reviewed_rows": len(reviewed), "versions": {}}
    for v, va in versions.items():
        out_arms, vs_ref = {}, {}
        for a, rows in va.items():
            s = arm_stats(rows, reps, seed)
            sub = [r for r in rows if r["id"] in reviewed]
            s["reviewed_subset"] = {"n": len(sub), "accuracy": stats.accuracy(sub) if sub else None}
            out_arms[a] = s
            if ref in va and a != ref:
                vs_ref[a] = stats.paired_comparison(rows, va[ref], reps, seed)
        rep["versions"][v] = {"arms": out_arms, "vs_ref": vs_ref}
    return rep


def pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}"


def to_markdown(rep: dict, counts: dict) -> str:
    L = [
        "# Golden re-score: original vs operator-reviewed labels",
        "",
        f"Merchant-clustered bootstrap, {rep['reps']} reps, seed {rep['seed']}. Category accuracy.",
        "",
        "Review: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())) + ".",
        "",
        "| Arm | n | Original % (95% CI) | Reviewed % (95% CI) | Change (pts) | Reviewed rows: orig % / rev % |",
        "|---|---|---|---|---|---|",
    ]
    o, r = rep["versions"]["original"]["arms"], rep["versions"]["reviewed"]["arms"]
    for a in o:
        oa, ra = o[a], r[a]
        L.append(
            f"| {a} | {oa['n']} | {pct(oa['accuracy'])} ({pct(oa['ci95'][0])} to {pct(oa['ci95'][1])}) | "
            f"{pct(ra['accuracy'])} ({pct(ra['ci95'][0])} to {pct(ra['ci95'][1])}) | "
            f"{100 * (ra['accuracy'] - oa['accuracy']):+.1f} | "
            f"{pct(oa['reviewed_subset']['accuracy'])} / {pct(ra['reviewed_subset']['accuracy'])} "
            f"(n={ra['reviewed_subset']['n']}) |"
        )
    L += ["", f"## Paired vs `{rep['ref']}`", "", "| Arm | Original diff (pts), p | Reviewed diff (pts), p |"]
    L.append("|---|---|---|")
    vo, vr = rep["versions"]["original"]["vs_ref"], rep["versions"]["reviewed"]["vs_ref"]
    for a in vo:
        L.append(
            f"| {a} | {100 * vo[a]['diff']:+.2f}, p={vo[a]['mcnemar_p']:.3f} | "
            f"{100 * vr[a]['diff']:+.2f}, p={vr[a]['mcnemar_p']:.3f} |"
        )
    return "\n".join(L) + "\n"


def cmd_sheet(a: argparse.Namespace) -> None:
    out = Path(a.out)
    require_private(out)
    gold = load_jsonl(Path(a.golden))
    arms = load_arms([Path(f) for f in sorted(glob.glob(a.glob))])
    if not arms:
        raise SystemExit("no saved golden results matched")
    groups = group_rows(gold)
    sel = select_groups(groups, arms, a.min_arms)
    order = sorted(sel, key=lambda k: (-len(groups[k]), k))
    summaries = [summarize(k, groups[k], sel[k], arms) for k in order]
    intro = (
        f"{len(summaries)} merchant groups: {sum('conflicting' in s['reasons'] for s in summaries)} conflicting, "
        f"{sum('disputed' in s['reasons'] for s in summaries)} disputed by at least {a.min_arms} Claude arms; "
        f"{sum(s['n'] for s in summaries)} of {len(gold)} rows. Arms: {', '.join(arms)}."
    )
    created = Path(a.golden).stat().st_mtime_ns
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_sheet(summaries, str(created), a.suggest, intro))
    print(f"wrote {out}: {intro}")


def cmd_apply(a: argparse.Namespace) -> None:
    out_gold, stem = Path(a.out_golden), Path(a.out)
    require_private(out_gold, stem)
    gold = load_jsonl(Path(a.golden))
    decisions = json.loads(Path(a.decisions).read_text())["decisions"]
    gold_v2, counts = apply_decisions(gold, decisions)
    out_gold.parent.mkdir(parents=True, exist_ok=True)
    out_gold.write_text("".join(json.dumps(r) + "\n" for r in gold_v2))
    arms = load_arms([Path(f) for f in sorted(glob.glob(a.glob))])
    rep = rescore(arms, gold_v2, a.ref, a.reps, a.seed)
    rep["review_counts"] = counts
    stem.parent.mkdir(parents=True, exist_ok=True)
    stem.with_suffix(".json").write_text(json.dumps(rep, indent=2) + "\n")
    stem.with_suffix(".md").write_text(to_markdown(rep, counts))
    print(f"wrote {out_gold} and {stem}.md/.json; {counts}; {len(arms)} arms re-scored")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--golden", default=GOLDEN)
    common.add_argument("--glob", default=ARM_GLOB, help="saved golden results")
    s = sub.add_parser("sheet", parents=[common], help="build the HTML review sheet")
    s.add_argument("--out", default=SHEET)
    s.add_argument("--min-arms", type=int, default=2)
    s.add_argument(
        "--suggest", default="bedrock:claude-opus-5-5", help="arm whose top prediction prefills 'change to'"
    )
    p = sub.add_parser("apply", parents=[common], help="apply decisions and re-score")
    p.add_argument("--decisions", required=True)
    p.add_argument("--out-golden", default=GOLDEN_V2)
    p.add_argument("--out", default=RESCORE, help="output stem; writes .json and .md")
    p.add_argument("--ref", default=DEFAULT_REF)
    p.add_argument("--reps", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    (cmd_sheet if a.cmd == "sheet" else cmd_apply)(a)


if __name__ == "__main__":
    main()
