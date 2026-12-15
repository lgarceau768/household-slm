"""Generate the synthetic categorization dataset: brand-split, oracle-checked, deterministic."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from hrc_slm.oracle import Categorizer
from hrc_slm.synth.catalog import CATALOG_V2_DIR, CATALOG_V3_DIR, Brand, Catalog, load_catalog
from hrc_slm.synth.nonmerchant import (
    TEMPLATES,
    TEMPLATES_V2,
    V2_EXTRA,
    V3_EXTRA,
    NMTemplate,
    title_case_copies,
)
from hrc_slm.synth.render import FORMATS, pick_format, render_merchant, render_nonmerchant

SPLITS = ("train", "dev", "test")
VERSIONS = (
    "v1",
    "v2",
    "v3",
)  # v2 / v3: retrain data (docs/plans/retrain-v2.md, retrain-v3.md); v1 stays reproducible
SPLIT_CUTS = (80, 90, 100)  # sha256 bucket thresholds: 80 / 10 / 10
NONMERCHANT_SHARE = 0.15
REFUND_SHARE = 0.04  # of credit-card merchant rows
MAX_TRIES = 12
CATEGORY_WEIGHTS = {
    "Dining & Bars": 22, "Groceries": 14, "Shopping": 12, "Transportation": 9, "Subscriptions & Software": 8,
    "Housing": 7, "Health & Fitness": 6, "Entertainment & Recreation": 5, "Travel": 4, "Personal Care": 3,
    "Pets": 2.5, "Insurance": 2, "Gifts": 2, "Loans": 1.5, "Medicinal plants": 1.5,
}  # fmt: skip

_ORACLE = Categorizer()  # no rules, no map, no overrides: built-in behaviour only


class OracleDisagreement(AssertionError):
    pass


def bucket(key: str) -> int:
    """Stable 0-99 bucket from SHA-256 (never Python's salted hash())."""
    return int(hashlib.sha256(key.lower().encode()).hexdigest(), 16) % 100


def split_of(key: str) -> str:
    b = bucket(key)
    return next(s for s, cut in zip(SPLITS, SPLIT_CUTS, strict=True) if b < cut)


def oracle(inp: dict[str, Any], row_id: str = "x") -> dict[str, Any]:
    return _ORACLE.categorize(
        {
            "id": row_id,
            **{
                k: inp[k]
                for k in ("description", "counterparty", "issuer_category", "amount", "account_kind")
            },
        }
    )


def check_nonmerchant(tpl: NMTemplate, inp: dict[str, Any]) -> dict[str, Any]:
    """The oracle's built-in rule must fire and agree with the template's target."""
    res = oracle(inp)
    t = tpl.target
    problems = []
    if res["category_source"] != "builtin":
        problems.append(f"category_source={res['category_source']!r}")
    if res["kind"] != t["kind"]:
        problems.append(f"kind {res['kind']!r} != {t['kind']!r}")
    if res["category"] != t["category"]:
        problems.append(f"category {res['category']!r} != {t['category']!r}")
    # The built-in income rule sets no subcategory; ours (Paycheck, Interest earned) refines it.
    if res["subcategory"] is not None and res["subcategory"] != t["subcategory"]:
        problems.append(f"subcategory {res['subcategory']!r} != {t['subcategory']!r}")
    if tpl.group_builtin and res["merchant_group"] != t["merchant_group"]:
        problems.append(f"merchant_group {res['merchant_group']!r} != {t['merchant_group']!r}")
    if problems:
        raise OracleDisagreement(f"{tpl.id}: {'; '.join(problems)} for {inp}")
    return res


def _merchant_ok(inp: dict[str, Any], expected_kind: str) -> dict[str, Any] | None:
    res = oracle(inp)
    return res if res["kind"] == expected_kind and res["category_source"] != "builtin" else None


def _brands_by_split(catalog: Catalog) -> dict[str, dict[str, list[Brand]]]:
    out: dict[str, dict[str, list[Brand]]] = {s: {} for s in SPLITS}
    for b in catalog.brands:
        out[split_of(b.key)].setdefault(b.category, []).append(b)
    return out


def template_splits() -> dict[str, str]:
    """Split non-merchant templates by SHA-256 rank inside each family (card_payment, fee, payroll, ...).

    Plain buckets would leave a split without e.g. any fee template (there are only ~90 templates), so the
    hash-ordered first ~10% of a family goes to test and the next ~10% to dev, at least one each.
    """
    families: dict[str, list[str]] = {}
    for t in TEMPLATES:
        families.setdefault(t.id.split(":")[0], []).append(t.id)
    out: dict[str, str] = {}
    for ids in families.values():
        ids.sort(key=lambda i: hashlib.sha256(i.encode()).hexdigest())
        k = max(1, round(len(ids) * 0.1))
        for j, i in enumerate(ids):
            out[i] = "test" if j < k else "dev" if j < 2 * k else "train"
    return out


def _letters(s: str) -> str:
    return "".join(c for c in s.lower() if c.isalpha())


def template_splits_v2() -> dict[str, str]:
    """v1 templates keep their v1 split (so the v1 dev/test sets stay unseen); every v2 addition is train-only.

    Refuses a v2 wording that matches a v1 dev/test wording once case, digits and punctuation are dropped.
    """
    out = template_splits()
    held = {_letters(t.description) for t in TEMPLATES if out[t.id] != "train"}
    for t in V2_EXTRA:
        if _letters(t.description) in held:
            raise ValueError(f"v2 template {t.id} repeats a v1 dev/test wording")
        out[t.id] = "train"
    return out


def templates_v3() -> tuple[dict[str, str], list[NMTemplate]]:
    """v2 templates and splits plus the train-only v3 additions: V3_EXTRA and title-case twins of the wordings
    v1/v2 keep in train. Refuses a v3 wording equal (letters only) to a v1 dev/test wording."""
    out = template_splits_v2()
    held = {_letters(t.description) for t in TEMPLATES if out[t.id] != "train"}
    extra = V3_EXTRA + title_case_copies([t for t in TEMPLATES_V2 if out[t.id] == "train"])
    for t in extra:
        if _letters(t.description) in held:
            raise ValueError(f"v3 template {t.id} repeats a v1 dev/test wording")
        out[t.id] = "train"
    return out, TEMPLATES_V2 + extra


def _templates_by_split(version: str = "v1") -> dict[str, list[NMTemplate]]:
    if version == "v3":
        splits, templates = templates_v3()
    elif version == "v2":
        splits, templates = template_splits_v2(), TEMPLATES_V2
    else:
        splits, templates = template_splits(), TEMPLATES
    out: dict[str, list[NMTemplate]] = {s: [] for s in SPLITS}
    for t in templates:
        out[splits[t.id]].append(t)
    return out


def load_catalog_for(version: str = "v1") -> Catalog:
    """v1: catalog/*.yaml. v2: plus catalog_v2/*.yaml (thin-subcategory brands). v3: plus catalog_v3/*.yaml."""
    if version not in VERSIONS:
        raise ValueError(f"unknown version {version!r}")
    extra = {"v1": None, "v2": [CATALOG_V2_DIR], "v3": [CATALOG_V2_DIR, CATALOG_V3_DIR]}[version]
    return load_catalog(extra_dirs=extra)


def split_sizes(n: int) -> dict[str, int]:
    train, dev = round(n * 0.8), round(n * 0.1)
    return {"train": train, "dev": dev, "test": n - train - dev}


def build_rows(
    n: int, seed: int = 7, catalog: Catalog | None = None, version: str = "v1"
) -> tuple[dict[str, list[dict]], dict]:
    """Return ({split: rows}, info). Deterministic for a given (n, seed, catalog, version).

    version "v2" uses the v2 templates and the v2 renderer style (realistic description shapes, credit-heavy
    issuer mix); "v1" is byte-for-byte the original generator.
    """
    catalog = catalog or load_catalog_for(version)
    brands = _brands_by_split(catalog)
    templates = _templates_by_split(version)
    style = "v1" if version == "v1" else "v2"  # v3 keeps the v2 renderer; it changes brands and templates
    rows: dict[str, list[dict]] = {}
    rejected: Counter[str] = Counter()
    for split, size in split_sizes(n).items():
        rng = random.Random(f"hrc-synth:{seed}:{split}")
        cats = sorted(brands[split])
        weights = [CATEGORY_WEIGHTS.get(c, 1) for c in cats]
        out: list[dict] = []
        while len(out) < size:
            i = len(out)
            rid = f"syn{seed}-{split}-{i:06d}"
            row = None
            if templates[split] and rng.random() < NONMERCHANT_SHARE:
                tpl = rng.choice(templates[split])
                fmt = pick_format(rng, tpl.account_kind, style)
                inp = render_nonmerchant(tpl, fmt, rng)
                res = check_nonmerchant(tpl, inp) if tpl.verified else oracle(inp)
                row = _row(rid, split, inp, tpl.target, None, fmt, tpl.id, res)
            else:
                brand = rng.choice(brands[split][rng.choices(cats, weights)[0]])
                fmt = pick_format(rng, None, style)
                refund = FORMATS[fmt] == "credit" and rng.random() < REFUND_SHARE
                for _ in range(MAX_TRIES):
                    inp = render_merchant(brand, fmt, rng, refund, style)
                    res = _merchant_ok(inp, "refund" if refund else "spend")
                    if res:
                        target = {
                            "merchant_group": brand.merchant_group,
                            "category": brand.category,
                            "subcategory": brand.subcategory,
                            "kind": "refund" if refund else "spend",
                        }
                        row = _row(
                            rid, split, inp, target, brand.brand, fmt, "refund" if refund else "merchant", res
                        )
                        break
                    fmt = pick_format(rng, None, style)
                    refund = refund and FORMATS[fmt] == "credit"
                if row is None:
                    rejected[brand.brand] += 1  # descriptors collide with a built-in rule; skip, redraw
                    continue
            out.append(row)
        rows[split] = out
    return rows, {"rejected_builtin_collisions": dict(rejected)}


def _row(rid, split, inp, target, brand, fmt, template, res) -> dict:
    return {
        "id": rid,
        "split": split,
        "input": inp,
        "target": target,
        "meta": {
            "brand": brand,
            "issuer_format": fmt,
            "template": template,
            "oracle_source": res["category_source"],
        },
    }


def stats(rows: dict[str, list[dict]], catalog: Catalog, info: dict) -> dict[str, Any]:
    allrows = [r for rs in rows.values() for r in rs]
    brand_split = _brands_by_split(catalog)
    return {
        "total": len(allrows),
        "by_split": {s: len(rows[s]) for s in SPLITS},
        "by_category": dict(Counter(r["target"]["category"] for r in allrows).most_common()),
        "by_split_category": {
            s: dict(Counter(r["target"]["category"] for r in rows[s]).most_common()) for s in SPLITS
        },
        "by_issuer_format": dict(Counter(r["meta"]["issuer_format"] for r in allrows).most_common()),
        "by_kind": dict(Counter(r["target"]["kind"] for r in allrows).most_common()),
        "by_oracle_source": dict(Counter(r["meta"]["oracle_source"] for r in allrows).most_common()),
        "nonmerchant_rows": sum(1 for r in allrows if r["meta"]["brand"] is None),
        "nonmerchant_templates": dict(
            Counter(r["meta"]["template"] for r in allrows if r["meta"]["brand"] is None)
        ),
        "brand_rows": dict(Counter(r["meta"]["brand"] for r in allrows if r["meta"]["brand"]).most_common()),
        "brands_by_split": {s: sum(len(v) for v in brand_split[s].values()) for s in SPLITS},
        "catalog": catalog.summary(),
        **info,
    }


def sample_rows(rows: dict[str, list[dict]], k: int = 50, seed: int = 7) -> list[dict]:
    """A small mixed sample (60% train, 20% dev, 20% test), at least a few non-merchant rows."""
    rng = random.Random(f"hrc-synth-sample:{seed}")
    quotas = {"train": k - 2 * (k // 5), "dev": k // 5, "test": k // 5}
    out: list[dict] = []
    for s, q in quotas.items():
        out += rng.sample(rows[s], min(q, len(rows[s])))
    return out


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=False) + "\n" for r in rows))


def build(
    n: int, seed: int, out_dir: str | Path, sample_path: str | Path | None = None, version: str = "v1"
) -> dict[str, Any]:
    out = Path(out_dir)
    catalog = load_catalog_for(version)
    rows, info = build_rows(n, seed, catalog, version)
    info = {"version": version, **info}
    for s in SPLITS:
        write_jsonl(out / f"{s}.jsonl", rows[s])
    st = stats(rows, catalog, info)
    (out / "stats.json").write_text(json.dumps(st, indent=2, ensure_ascii=False) + "\n")
    if sample_path:
        write_jsonl(Path(sample_path), sample_rows(rows, 50, seed))
    return st
