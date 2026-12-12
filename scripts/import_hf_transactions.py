"""Import a public Hugging Face transaction dataset as an external categorization test set (decision-log 39).

Source: misatadata/us-bank-transactions, free preview (CC BY 4.0, synthetic, 100 simulated households). Credit:
"US Bank and Card Transactions preview, Misata (misata.studio), CC BY 4.0". See docs/plans/external-data.md.

Steps: map the dataset's (category, subcategory) to HRC with the reviewed table in configs/hf_category_map_misata.yaml
(unmappable rows are dropped and counted) -> cross-check with HRC's built-in rule oracle -> drop rows whose merchant
or non-merchant description appears in our synthetic train/dev or SFT data -> dedupe -> stratified test sample
(about 2,000 rows) in the row format of data/synth/test.jsonl -> the rest, minus test merchants, as an unused pool.

    uv run python scripts/import_hf_transactions.py download          # public files from huggingface.co, pinned
    uv run python scripts/import_hf_transactions.py build [--real data/private/golden_v2.jsonl]

Outputs (gitignored): data/external/misata_test.jsonl, misata_pool.jsonl, misata_stats.json. With --real only the
real data's category shares go into the stats (aggregates, never rows). Network is used only by `download`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import re
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

REPO = "misatadata/us-bank-transactions"
REVISION = "a3d5d6d2ee8c9e4a88e23ed35f82e6fb9d82983b"  # Hub commit sha, read 2026-12-12
LICENSE = "CC-BY-4.0"
ZIP_NAME = "us-bank-transactions-preview.zip"
MEMBERS = ("transactions.csv", "accounts.csv")
SOURCE = "misata"

MAPPING = Path("configs/hf_category_map_misata.yaml")
RAW_DIR = Path("data/external/raw/misata")
OUT_DIR = Path("data/external")
DECONTAM = [
    "data/synth/train.jsonl",
    "data/synth/dev.jsonl",
    "data/synth_v2/train.jsonl",
    "data/synth_v2/dev.jsonl",
    "data/sft/train.jsonl",
    "data/sft/dev.jsonl",
    "data/sft_v2/train.jsonl",
    "data/sft_v2/dev.jsonl",
]
ACCOUNT_KIND = {"credit_card": "credit", "checking": "checking", "savings": "savings"}
MIN_PREFIX = (
    6  # shortest normalized name that may match another name by prefix ("walmart" ~ "walmartsupercenter")
)


def norm(s: str | None) -> str:
    """Same normalization as hrc_slm.eval.categorize.norm (casefold, drop non-word characters)."""
    return re.sub(r"[\W_]+", "", (s or "").casefold())


def desc_key(s: str) -> str:
    """Description with digits removed, for template-level matching and dedupe."""
    return norm(re.sub(r"[0-9]+", "", s or ""))


# ---------------------------------------------------------------------------------------------------- download


def download(raw_dir: Path = RAW_DIR) -> dict:
    """Fetch the pinned preview zip and extract the two CSVs this importer reads. Returns provenance."""
    url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{ZIP_NAME}"
    with urllib.request.urlopen(url, timeout=120) as r:
        blob = r.read()
    raw_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for name in z.namelist():
            if Path(name).name in MEMBERS:
                (raw_dir / Path(name).name).write_bytes(z.read(name))
    prov = {
        "repo": REPO,
        "revision": REVISION,
        "license": LICENSE,
        "url": url,
        "sha256": hashlib.sha256(blob).hexdigest(),
    }
    (raw_dir / "provenance.json").write_text(json.dumps(prov, indent=2))
    return prov


# ----------------------------------------------------------------------------------------------------- mapping


def load_mapping(path: Path = MAPPING) -> dict:
    import yaml

    return yaml.safe_load(path.read_text())


def validate_mapping(mapping: dict, categories: dict[str, list[str]]) -> list[str]:
    """Every non-drop target must be a real HRC (category, subcategory). Returns the problems found."""
    bad = []
    for pair, entry in mapping["pairs"].items():
        targets = entry["by_merchant"].values() if "by_merchant" in entry else [entry]
        for t in targets:
            if "drop" in t:
                continue
            if t.get("subcategory") not in categories.get(t.get("category"), []):
                bad.append(f"{pair}: {t.get('category')} / {t.get('subcategory')}")
    return bad


def map_row(tx: dict, account_type: str, mapping: dict) -> tuple[dict | None, str]:
    """One source transaction -> (HRC row or None, reason). Reason is 'ok' or why it was dropped."""
    pair = f"{tx['category']}/{tx['subcategory']}"
    entry = mapping["pairs"].get(pair)
    if entry is None:
        return None, "unmapped"
    if "by_merchant" in entry:
        entry = entry["by_merchant"].get(tx["merchant_name"]) or {"drop": "merchant not in by_merchant"}
    if "drop" in entry:
        return None, f"drop:{pair}"
    if tx.get("channel") in entry.get("drop_channels", []):
        return None, f"drop_channel:{pair}"
    if tx.get("is_fraud") == "True":
        return None, "fraud"
    account_kind = ACCOUNT_KIND.get(account_type)
    if account_kind is None:
        return None, "account_type"
    amount = float(tx["amount"])
    kind = entry.get("kind")
    if kind is None:
        if amount < 0:
            kind = "spend"
        elif account_kind == "credit":
            kind = "refund"  # HRC convention: a merchant refund keeps the spend category
        else:
            return (
                None,
                "refund_on_depository",
            )  # HRC's built-in reads a depository inflow as income: ambiguous
    elif kind in ("income", "payment") and amount <= 0:
        return None, "sign"
    merchant_group = entry.get("merchant_group") or (tx.get("merchant_name") or "").strip()
    if not merchant_group:
        return None, "no_merchant_name"
    row = {
        "id": f"{SOURCE}-{tx['transaction_id']}",
        "split": "test",
        "input": {
            "description": tx["description"],
            "counterparty": None,
            "issuer_category": None,
            "amount": amount,
            "account_kind": account_kind,
            "date": tx["transaction_date"],
        },
        "target": {
            "merchant_group": merchant_group,
            "category": entry["category"],
            "subcategory": entry["subcategory"],
            "kind": kind,
        },
        "meta": {
            "brand": None if "merchant_group" in entry else merchant_group,
            "issuer_format": f"{SOURCE}-{account_type}",
            "template": f"{SOURCE}:{pair}",
            "oracle_source": None,
            "seen_brand": False,
            "source": SOURCE,
        },
    }
    return row, "ok"


# --------------------------------------------------------------------------------------------- oracle check


def oracle_check(rows: list[dict]) -> dict:
    """Run HRC's built-in rules (no household rules or map) and compare where a rule fires."""
    from hrc_slm.oracle import Categorizer

    cz = Categorizer()
    fired = cat = sub = sub_n = kind = 0
    disagree: Counter = Counter()
    for r in rows:
        res = cz.categorize({"id": r["id"], **r["input"]})
        r["meta"]["oracle_source"] = res["category_source"]
        if res["category_source"] == "none" or not res["category"]:
            continue
        fired += 1
        t = r["target"]
        cat += res["category"] == t["category"]
        kind += res["kind"] == t["kind"]
        if res["subcategory"]:
            sub_n += 1
            sub += res["category"] == t["category"] and res["subcategory"] == t["subcategory"]
        if res["category"] != t["category"] or (
            res["subcategory"] and res["subcategory"] != t["subcategory"]
        ):
            disagree[f"{t['category']}/{t['subcategory']} -> {res['category']}/{res['subcategory']}"] += 1
    return {
        "rows": len(rows),
        "oracle_fired": fired,
        "category_agree": cat / fired if fired else None,
        "cat_sub_agree": sub / sub_n if sub_n else None,
        "kind_agree": kind / fired if fired else None,
        "disagreements": dict(disagree.most_common(10)),
    }


# ------------------------------------------------------------------------------------------- decontamination

_MG = re.compile(r'merchant_group\\?"\s*:\s*\\?"([^"\\]+)')


def contamination_keys(paths: list[str | Path]) -> tuple[set[str], set[str]]:
    """(normalized merchant/brand names, digit-free description keys) seen in our train/dev and SFT files."""
    names: set[str] = set()
    descs: set[str] = set()
    for p in paths:
        p = Path(p)
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            names.update(
                norm(m) for m in _MG.findall(line)
            )  # synth targets, SFT replies and agent tool results
            r = json.loads(line)
            if "input" in r:
                descs.add(desc_key(r["input"].get("description", "")))
                if (r.get("meta") or {}).get("brand"):
                    names.add(norm(r["meta"]["brand"]))
            for m in r.get("messages", []):
                for d in re.findall(r"^description: (.*)$", m.get("content") or "", re.MULTILINE):
                    descs.add(desc_key(d))
    names.discard("")
    descs.discard("")
    return names, descs


def name_hit(name: str, names: set[str], by_len: list[str] | None = None) -> bool:
    n = norm(name)
    if not n:
        return False
    if n in names:
        return True
    if len(n) < MIN_PREFIX:
        return False
    for k in by_len or sorted(names, key=len, reverse=True):
        if len(k) >= MIN_PREFIX and (n.startswith(k) or k.startswith(n)):
            return True
    return False


def decontaminate(rows: list[dict], names: set[str], descs: set[str]) -> tuple[list[dict], Counter]:
    by_len = sorted(names, key=len, reverse=True)
    cache: dict[str, bool] = {}
    kept, dropped = [], Counter()
    for r in rows:
        brand = r["meta"]["brand"]
        if brand is not None:
            if brand not in cache:
                cache[brand] = name_hit(brand, names, by_len)
            if cache[brand]:
                dropped["merchant_seen"] += 1
                continue
        elif desc_key(r["input"]["description"]) in descs:
            dropped["description_seen"] += 1
            continue
        kept.append(r)
    return kept, dropped


def dedupe(rows: list[dict]) -> list[dict]:
    """One row per (digit-free description, account kind, sign): identical lines add no information."""
    seen, out = set(), []
    for r in rows:
        k = (desc_key(r["input"]["description"]), r["input"]["account_kind"], r["input"]["amount"] > 0)
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out


# ------------------------------------------------------------------------------------------------- sampling


def stratum(r: dict) -> tuple[str, str]:
    return r["target"]["category"], r["target"]["subcategory"]


def stratified_sample(rows: list[dict], n: int, seed: int = 0, floor: int = 15) -> list[dict]:
    """About n rows: proportional per HRC (category, subcategory) with a floor, round-robin over merchants inside
    a stratum so one merchant cannot fill it."""
    rng = random.Random(seed)
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[stratum(r)].append(r)
    total = len(rows)
    quota = {k: min(len(v), max(floor, round(n * len(v) / total))) for k, v in groups.items()}
    # Trim the largest quotas until the sum fits n (the floors can push it over).
    while sum(quota.values()) > n:
        k = max(quota, key=lambda q: quota[q])
        if quota[k] <= floor:
            break
        quota[k] -= 1
    out = []
    for k in sorted(groups):
        by_merchant: dict[str, list[dict]] = defaultdict(list)
        for r in groups[k]:
            by_merchant[r["target"]["merchant_group"]].append(r)
        lists = list(by_merchant.values())
        for lst in lists:
            rng.shuffle(lst)
        rng.shuffle(lists)
        ordered = [lst[i] for i in range(max(map(len, lists))) for lst in lists if i < len(lst)]
        out.extend(ordered[: quota[k]])
    rng.shuffle(out)
    return out


# ---------------------------------------------------------------------------------------------------- stats


def mix(rows: list[dict]) -> dict[str, float]:
    c = Counter(r["target"]["category"] for r in rows)
    n = sum(c.values()) or 1
    return {k: round(v / n, 4) for k, v in sorted(c.items(), key=lambda kv: -kv[1])}


def total_variation(a: dict[str, float], b: dict[str, float]) -> float:
    return round(0.5 * sum(abs(a.get(k, 0) - b.get(k, 0)) for k in set(a) | set(b)), 3)


def read_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def build(
    raw_dir: Path = RAW_DIR,
    out_dir: Path = OUT_DIR,
    mapping_path: Path = MAPPING,
    decontam_paths: list[str | Path] | None = None,
    n: int = 2000,
    seed: int = 0,
    synth_test: str | Path | None = "data/synth/test.jsonl",
    real: str | Path | None = None,
) -> dict:
    from hrc_slm.taxonomy import CATEGORIES

    mapping = load_mapping(mapping_path)
    bad = validate_mapping(mapping, CATEGORIES)
    if bad:
        raise ValueError(f"mapping targets not in the HRC taxonomy: {bad}")
    with (raw_dir / "accounts.csv").open() as f:
        acct = {a["account_id"]: a["account_type"] for a in csv.DictReader(f)}
    reasons: Counter = Counter()
    mapped = []
    source_rows = 0
    with (raw_dir / "transactions.csv").open() as f:
        for tx in csv.DictReader(f):
            source_rows += 1
            row, why = map_row(tx, acct.get(tx["account_id"], ""), mapping)
            reasons[why] += 1
            if row:
                mapped.append(row)
    oracle = oracle_check(mapped)
    names, descs = contamination_keys(DECONTAM if decontam_paths is None else decontam_paths)
    clean, contam = decontaminate(mapped, names, descs)
    unique = dedupe(clean)
    test = stratified_sample(unique, n, seed)
    test_ids = {r["id"] for r in test}
    test_merchants = {norm(r["target"]["merchant_group"]) for r in test if r["meta"]["brand"]}
    pool, pool_overlap = [], 0
    for r in unique:
        if r["id"] in test_ids:
            continue
        if r["meta"]["brand"] and norm(r["target"]["merchant_group"]) in test_merchants:
            pool_overlap += 1  # keeps the pool merchant-disjoint from the test set
            continue
        pool.append({**r, "split": "pool"})
    for i, r in enumerate(test):
        r["meta"]["source_id"] = r["id"]
        r["id"] = f"{SOURCE}-test-{i:06d}"
    write_jsonl(out_dir / f"{SOURCE}_test.jsonl", test)
    write_jsonl(out_dir / f"{SOURCE}_pool.jsonl", pool)
    test_mix = mix(test)
    stats = {
        "source": {"repo": REPO, "revision": REVISION, "license": LICENSE, "rows": source_rows},
        "mapping": {
            "mapped": len(mapped),
            "coverage": round(len(mapped) / source_rows, 4) if source_rows else None,
            "dropped_by_reason": dict(
                sorted(((k, v) for k, v in reasons.items() if k != "ok"), key=lambda kv: -kv[1])
            ),
        },
        "oracle_check": oracle,
        "decontamination": {
            "names_in_our_data": len(names),
            "descriptions_in_our_data": len(descs),
            **contam,
            "kept": len(clean),
        },
        "dedupe": {"before": len(clean), "after": len(unique)},
        "test": {
            "rows": len(test),
            "merchants": len(test_merchants),
            "subcategories": len({stratum(r) for r in test}),
            "kind": dict(Counter(r["target"]["kind"] for r in test).most_common()),
            "account_kind": dict(Counter(r["input"]["account_kind"] for r in test).most_common()),
            "non_merchant_rows": sum(1 for r in test if r["meta"]["brand"] is None),
            "by_subcategory": {f"{c}/{s}": v for (c, s), v in sorted(Counter(map(stratum, test)).items())},
        },
        "pool": {"rows": len(pool), "dropped_test_merchant_overlap": pool_overlap},
        "category_mix": {"external_test": test_mix, "external_all_mapped": mix(unique)},
    }
    if synth_test and Path(synth_test).exists():
        s = mix(read_jsonl(synth_test))
        stats["category_mix"]["synthetic_test"] = s
        stats["category_mix"]["tv_external_vs_synthetic"] = total_variation(test_mix, s)
    if real and Path(real).exists():
        rm = mix(read_jsonl(real))  # aggregate shares only; no row leaves this function
        stats["category_mix"]["real_household"] = rm
        stats["category_mix"]["tv_external_vs_real"] = total_variation(test_mix, rm)
    (out_dir / f"{SOURCE}_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    return stats


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="import_hf_transactions")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download")
    d.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    b = sub.add_parser("build")
    b.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    b.add_argument("--out-dir", type=Path, default=OUT_DIR)
    b.add_argument("--mapping", type=Path, default=MAPPING)
    b.add_argument("--n", type=int, default=2000)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--real", help="private golden JSONL: only its category shares are recorded")
    a = ap.parse_args(argv)
    if a.cmd == "download":
        print(json.dumps(download(a.raw_dir), indent=2))
    else:
        s = build(a.raw_dir, a.out_dir, a.mapping, n=a.n, seed=a.seed, real=a.real)
        print(json.dumps({k: s[k] for k in ("mapping", "decontamination", "dedupe", "pool")}, indent=2))
        print(json.dumps({k: s["test"][k] for k in ("rows", "merchants", "subcategories", "kind")}, indent=2))


if __name__ == "__main__":
    main()
