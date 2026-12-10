"""Private real-data golden set: convert household labels into the categorization JSONL contract.

Reads local CSV ledgers / category maps (or a SQLite export of the live HRC DB) and writes rows
{id, split:"golden", input, target, meta}. Output lives under data/private/ (gitignored); never commit it.
Rows whose label cannot be mapped to hrc_slm.taxonomy are dropped and counted, not guessed.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sqlite3
from collections import Counter
from pathlib import Path

from hrc_slm.eval.categorize import norm
from hrc_slm.taxonomy import CATEGORIES, TXN_KINDS

LEGACY_CATEGORIES = {
    "Dining": "Dining & Bars",
    "Food & Drink": "Dining & Bars",
    "Health": "Health & Fitness",
    "Subscriptions": "Subscriptions & Software",
    "Entertainment": "Entertainment & Recreation",
    "Transfers": "Transfers & Payments",
    "Income": "Income & Credits",
    "Fees": "Fees & Interest",
}

# Legacy free-text subcategories -> current taxonomy (same category). Unlisted unknowns are dropped.
LEGACY_SUBCATEGORIES = {
    "dessert": "Bakery",
    "vending / micro-market": "Vending",
    "tea house": "Coffee",
    "cafe": "Coffee",
    "hotel cafe": "Coffee",
    "bar & live music": "Bar",
    "bar & burgers": "Bar",
    "hotel restaurant": "Restaurant",
    "hotel restaurant / bar": "Restaurant",
    "fuel / car wash": "Gas",
    "mobile app subscription": "App Store & iCloud",
    "developer api": "Cloud services",
    "developer tools": "Cloud services",
    "conference / professional event": "Events",
    "motorsports event": "Events",
}

_SUB_TO_CATS: dict[str, list[str]] = {}
for _cat, _subs in CATEGORIES.items():
    for _sub in _subs:
        _SUB_TO_CATS.setdefault(_sub, []).append(_cat)

_KIND_BY_SUB = {
    "Card payment": "payment",
    "Internal transfer": "transfer",
    "Paycheck": "income",
    "Interest earned": "income",
    "Cash back reward": "credit",
    "Refund": "refund",
    "Reimbursement": "refund",
}

MAP_FILES = ("category_map.csv", "category_map_nov.csv", "category_map_recovered_from_transcripts.csv")
MAP_COLUMNS = ("merchant_clean", "merchant_group", "category", "subcategory")


def resolve_label(category: str | None, subcategory: str | None) -> tuple[str, str] | None:
    """Map a (possibly legacy) label to a valid (category, subcategory), or None if it cannot be mapped."""
    cat = (category or "").strip()
    sub = (subcategory or "").strip()
    cat = LEGACY_CATEGORIES.get(cat, cat)
    if cat not in CATEGORIES:
        return None
    subs = CATEGORIES[cat]
    if sub in subs or (not sub and not subs):
        return cat, sub
    sub = LEGACY_SUBCATEGORIES.get(sub.casefold(), sub)
    if sub in subs:
        return cat, sub
    owners = _SUB_TO_CATS.get(sub, [])
    if len(owners) == 1:  # right subcategory, wrong parent: repair the parent
        return owners[0], sub
    return None


def derive_kind(category: str, subcategory: str, amount: float | None) -> str:
    if subcategory in _KIND_BY_SUB:
        return _KIND_BY_SUB[subcategory]
    if category == "Income & Credits":
        return "credit"
    if amount is not None and amount > 0:
        return "refund"
    return "spend"


def seen_brands(train_path: str | Path) -> set[str]:
    brands: set[str] = set()
    for line in Path(train_path).read_text().splitlines():
        if line.strip():
            b = json.loads(line).get("meta", {}).get("brand")
            if b:
                brands.add(norm(b))
    return brands


def _rid(*parts: object) -> str:
    return "golden-" + hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:10]


def _row(rid, inp, merchant_group, cat, sub, kind, source, brands) -> dict:
    return {
        "id": rid,
        "split": "golden",
        "input": inp,
        "target": {"merchant_group": merchant_group, "category": cat, "subcategory": sub, "kind": kind},
        "meta": {"source": source, "seen_brand": norm(merchant_group) in brands},
    }


def _num(x) -> float | None:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _read_csv(path: Path, default_columns: tuple[str, ...] | None = None) -> list[dict]:
    """Read a CSV; if the first row is not a header and default_columns is given, treat it as data."""
    rows = list(csv.reader(path.read_text().splitlines()))
    if not rows:
        return []
    if default_columns and rows[0][0] != default_columns[0]:
        return [dict(zip(default_columns, r)) for r in rows]
    return [dict(zip(rows[0], r)) for r in rows[1:]]


def rows_from_ledger(path: str | Path, brands: set[str], stats: Counter) -> list[dict]:
    out = []
    for r in _read_csv(Path(path)):
        stats["ledger_read"] += 1
        label = resolve_label(r.get("category"), r.get("subcategory"))
        group = (r.get("merchant_group") or "").strip()
        if label is None or not group:
            stats["ledger_dropped_unmapped"] += 1
            continue
        if (r.get("category"), r.get("subcategory")) != label:
            stats["ledger_label_remapped"] += 1
        amount = _num(r.get("amount"))
        if amount is None:
            stats["ledger_dropped_bad_amount"] += 1
            continue
        inp = {
            "description": r.get("merchant_raw") or r.get("merchant_clean") or "",
            "counterparty": None,
            "issuer_category": r.get("issuer_category") or None,
            "amount": amount,
            "account_kind": "credit",
            "date": r.get("date") or None,
        }
        kind = derive_kind(*label, amount)
        out.append(
            _row(_rid("ledger", r.get("txn_id") or len(out)), inp, group, *label, kind, "ledger-csv", brands)
        )
        stats["ledger_kept"] += 1
    return out


def rows_from_maps(paths: list[Path], brands: set[str], stats: Counter) -> list[dict]:
    """Merchant-level rows; earlier files win on duplicate merchant strings."""
    seen: dict[str, tuple] = {}
    out = []
    for p in paths:
        for r in _read_csv(p, MAP_COLUMNS):
            stats["map_read"] += 1
            desc = (r.get("merchant_clean") or "").strip()
            group = (r.get("merchant_group") or "").strip()
            label = resolve_label(r.get("category"), r.get("subcategory"))
            if label is None or not desc or not group:
                stats["map_dropped_unmapped"] += 1
                continue
            key = norm(desc)
            if key in seen:
                stats[
                    "map_duplicate_merchant" if seen[key] == (group, *label) else "map_conflicting_merchant"
                ] += 1
                continue
            seen[key] = (group, *label)
            inp = {
                "description": desc,
                "counterparty": None,
                "issuer_category": None,
                "amount": None,
                "account_kind": None,
                "date": None,
            }
            out.append(
                _row(_rid("map", key), inp, group, *label, derive_kind(*label, None), "category-map", brands)
            )
            stats["map_kept"] += 1
    return out


def rows_from_hrc_db(path: str | Path, brands: set[str], stats: Counter) -> list[dict]:
    """Verified labels from a SQLite export of the HRC DB (override / rule:* / map; never 'llm')."""
    con = sqlite3.connect(f"file:{Path(path).resolve()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        cur = con.execute(
            """SELECT t.id, t.description, t.counterparty, t.issuer_category, t.amount, t.date,
                      t.kind, t.merchant_group, t.merchant_clean, t.category, t.subcategory, a.kind AS account_kind
               FROM transactions t JOIN accounts a ON a.id = t.account_id
               WHERE t.category IS NOT NULL AND t.superseded_by IS NULL
                 AND (t.category_source IN ('override', 'map') OR t.category_source LIKE 'rule:%')
               ORDER BY t.date, t.id"""
        )
        out = []
        for r in cur:
            stats["db_read"] += 1
            label = resolve_label(r["category"], r["subcategory"])
            group = (r["merchant_group"] or r["merchant_clean"] or "").strip()
            if label is None or not group:
                stats["db_dropped_unmapped"] += 1
                continue
            kind = r["kind"] if r["kind"] in TXN_KINDS else derive_kind(*label, r["amount"])
            inp = {
                "description": r["description"],
                "counterparty": r["counterparty"],
                "issuer_category": r["issuer_category"],
                "amount": r["amount"],
                "account_kind": r["account_kind"],
                "date": r["date"],
            }
            out.append(_row(_rid("db", r["id"]), inp, group, *label, kind, "hrc-db", brands))
            stats["db_kept"] += 1
        return out
    finally:
        con.close()


def write_jsonl(path: str | Path, rows: list[dict]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def build(
    *,
    data_dir: str | Path | None = None,
    hrc_db: str | Path | None = None,
    train_path: str | Path = "data/synth/train.jsonl",
    out_dir: str | Path = "data/private",
) -> dict:
    """Build golden.jsonl and golden_map.jsonl; returns counts only (no row content)."""
    brands = seen_brands(train_path)
    stats: Counter = Counter()
    golden: list[dict] = []
    gmap: list[dict] = []
    if data_dir:
        d = Path(data_dir)
        golden += rows_from_ledger(d / "nov_ledger.csv", brands, stats)
        gmap = rows_from_maps([d / f for f in MAP_FILES if (d / f).exists()], brands, stats)
    if hrc_db:
        golden += rows_from_hrc_db(hrc_db, brands, stats)
    out = Path(out_dir)
    write_jsonl(out / "golden.jsonl", golden)
    write_jsonl(out / "golden_map.jsonl", gmap)
    stats["golden_rows"] = len(golden)
    stats["golden_seen_brand"] = sum(r["meta"]["seen_brand"] for r in golden)
    stats["golden_unseen_brand"] = len(golden) - stats["golden_seen_brand"]
    stats["golden_map_rows"] = len(gmap)
    stats["golden_map_seen_brand"] = sum(r["meta"]["seen_brand"] for r in gmap)
    stats["by_category"] = dict(Counter(r["target"]["category"] for r in golden))  # type: ignore[assignment]
    return dict(stats)
