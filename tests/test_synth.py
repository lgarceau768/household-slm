"""Synthetic data generator: catalog validation, determinism, brand split, oracle agreement, conventions."""

import json
import random
from collections import Counter
from pathlib import Path

import pytest
import yaml

from hrc_slm.synth import build as sb
from hrc_slm.synth.catalog import CatalogError, load_catalog
from hrc_slm.synth.nonmerchant import TEMPLATES
from hrc_slm.synth.render import FORMATS, MAX_DESCRIPTION_LEN, render_merchant, render_nonmerchant
from hrc_slm.taxonomy import CATEGORIES

N = 3000
SEED = 7


@pytest.fixture(scope="module")
def catalog():
    return load_catalog()


@pytest.fixture(scope="module")
def built(catalog):
    rows, info = sb.build_rows(N, SEED, catalog)
    return rows, info


def all_rows(built):
    return [r for rs in built[0].values() for r in rs]


# --- catalog ---------------------------------------------------------------------------------


def test_catalog_loads_and_is_valid(catalog):
    assert len(catalog.brands) >= 1000
    keys = [b.key for b in catalog.brands]
    assert len(keys) == len(set(keys)), "brands must be deduplicated across files"
    for b in catalog.brands:
        assert b.subcategory in CATEGORIES[b.category]
        assert b.descriptors and b.amount[0] <= b.amount[1]
    per_cat = catalog.summary()["per_category"]
    assert all(v >= 10 for v in per_cat.values())


def _write_catalog(tmp_path: Path, brands: list[dict], category="Groceries", name="a.yaml"):
    (tmp_path / name).write_text(yaml.safe_dump({"category": category, "brands": brands}))


def _brand(name="Foo Mart", sub="Supermarket", **kw):
    b = {
        "brand": name,
        "merchant_group": name,
        "subcategory": sub,
        "descriptors": ["FOO MART #{store}"],
        "amount": [5, 50],
        "processor": "none",
        "issuer": {
            "capitalone": "Merchandise",
            "chase": "Groceries",
            "truist": "Grocery",
            "simplefin": "groceries",
        },
    }
    b.update(kw)
    return b


@pytest.mark.parametrize(
    "bad",
    [
        {"subcategory": "Not a subcategory"},
        {"descriptors": ["FOO {nonsense}"]},
        {"descriptors": []},
        {"amount": [50, 5]},
        {"processor": "venmo"},
        {"issuer": {"capitalone": "x"}},
        {"category": "Made Up"},
    ],
)
def test_catalog_rejects_invalid_brands(tmp_path, bad):
    _write_catalog(tmp_path, [_brand(**bad)])
    with pytest.raises(CatalogError):
        load_catalog(tmp_path)


def test_catalog_rejects_bad_yaml(tmp_path):
    (tmp_path / "a.yaml").write_text("category: [unclosed")
    with pytest.raises(CatalogError):
        load_catalog(tmp_path)


def test_catalog_dedupe_and_conflicts(tmp_path):
    _write_catalog(
        tmp_path, [_brand("Same"), _brand("Clash"), _brand("Gen", sub="Supermarket")], name="a.yaml"
    )
    _write_catalog(
        tmp_path,
        [
            _brand("Same", descriptors=["SAME EXTRA"]),
            _brand("Clash", sub="Warehouse club"),
        ],
        name="b.yaml",
    )
    cat = load_catalog(tmp_path)
    by = {b.key: b for b in cat.brands}
    assert cat.merged == 2 and set(by["same"].descriptors) == {"FOO MART #{store}", "SAME EXTRA"}
    # same category, different subcategory: first file wins when neither is generic
    assert by["clash"].subcategory == "Supermarket"
    # cross-category conflict is dropped
    _write_catalog(tmp_path, [_brand("Gen", sub="Restaurant")], category="Dining & Bars", name="c.yaml")
    cat = load_catalog(tmp_path)
    assert "Gen" in cat.conflicts and "gen" not in {b.key for b in cat.brands}


def test_generic_subcategory_loses_to_specific(tmp_path):
    cat_dir = tmp_path
    _write_catalog(cat_dir, [_brand("TJ", sub="General merchandise")], category="Shopping", name="a.yaml")
    _write_catalog(cat_dir, [_brand("TJ", sub="Clothing")], category="Shopping", name="b.yaml")
    assert load_catalog(cat_dir).brands[0].subcategory == "Clothing"


# --- determinism, size and splits ------------------------------------------------------------


def test_deterministic(catalog, built):
    again, _ = sb.build_rows(N, SEED, catalog)
    assert again == built[0]
    other, _ = sb.build_rows(N, SEED + 1, catalog)
    assert other != built[0]


def test_split_sizes_and_ids(built):
    rows = built[0]
    assert {s: len(v) for s, v in rows.items()} == {"train": 2400, "dev": 300, "test": 300}
    ids = [r["id"] for r in all_rows(built)]
    assert len(ids) == len(set(ids))
    assert all(r["split"] == s for s, v in rows.items() for r in v)


def test_split_by_brand_has_no_overlap(built):
    brands = {s: {r["meta"]["brand"] for r in v if r["meta"]["brand"]} for s, v in built[0].items()}
    assert brands["train"].isdisjoint(brands["dev"]) and brands["train"].isdisjoint(brands["test"])
    assert brands["dev"].isdisjoint(brands["test"])
    assert all(brands[s] for s in sb.SPLITS)
    for s, bs in brands.items():
        assert all(sb.split_of(b) == s for b in bs)
    # merchant groups (the thing the model must produce) are brand-level too, apart from shared names
    templates = {
        s: {r["meta"]["template"] for r in v if r["meta"]["brand"] is None} for s, v in built[0].items()
    }
    tsplit = sb.template_splits()
    assert all(tsplit[t] == s for s, ts in templates.items() for t in ts)
    assert {"fee", "interest", "cashback", "payroll", "transfer"} <= {
        t.split(":")[0] for t in templates["test"]
    }
    assert {"fee", "interest", "cashback", "payroll", "transfer"} <= {
        t.split(":")[0] for t in templates["dev"]
    }


def test_bucket_uses_sha256_and_is_case_insensitive():
    assert sb.bucket("Starbucks") == sb.bucket("STARBUCKS")
    assert sb.bucket("starbucks") == int(__import__("hashlib").sha256(b"starbucks").hexdigest(), 16) % 100
    assert 0 <= sb.bucket("x") < 100


def test_split_ratio_over_catalog(catalog):
    c = Counter(sb.split_of(b.key) for b in catalog.brands)
    n = len(catalog.brands)
    assert 0.74 < c["train"] / n < 0.86 and c["dev"] / n > 0.05 and c["test"] / n > 0.05


# --- labels and oracle agreement -------------------------------------------------------------


def test_targets_are_in_taxonomy(built):
    for r in all_rows(built):
        t = r["target"]
        assert t["category"] in CATEGORIES and t["category"] != "Uncategorized"
        assert t["subcategory"] in CATEGORIES[t["category"]]
        assert t["kind"] in {"spend", "refund", "payment", "transfer", "income", "credit"}
        assert t["merchant_group"]


def test_oracle_agrees_on_builtin_rows(built):
    tpl_by_id = {t.id: t for t in TEMPLATES}
    builtin = 0
    for r in all_rows(built):
        res = sb.oracle(r["input"], r["id"])
        if res["category_source"] == "builtin":
            builtin += 1
            assert r["meta"]["brand"] is None, "a merchant row must never hit a built-in rule"
            sb.check_nonmerchant(tpl_by_id[r["meta"]["template"]], r["input"])
        else:
            assert r["meta"]["brand"] is not None
            assert res["kind"] == r["target"]["kind"]
        assert res["category_source"] == r["meta"]["oracle_source"]
    assert builtin == sum(1 for r in all_rows(built) if r["meta"]["brand"] is None) > 100


def test_every_template_agrees_with_oracle_in_every_format():
    rng = random.Random(1)
    for tpl in TEMPLATES:
        fmts = [f for f, k in FORMATS.items() if k == tpl.account_kind]
        assert fmts
        for fmt in fmts:
            for _ in range(5):
                sb.check_nonmerchant(tpl, render_nonmerchant(tpl, fmt, rng))


def test_check_nonmerchant_flags_disagreement():
    tpl = TEMPLATES[0]
    inp = render_nonmerchant(tpl, "capitalone-card", random.Random(0))
    bad = type(tpl)(**{**tpl.__dict__, "category": "Groceries"})
    with pytest.raises(sb.OracleDisagreement):
        sb.check_nonmerchant(bad, inp)


def test_template_catalog_is_broad():
    kinds = {t.kind for t in TEMPLATES}
    assert kinds == {"payment", "transfer", "income", "credit", "spend"}
    assert {t.subcategory for t in TEMPLATES} >= {
        "Card payment", "Internal transfer", "Interest", "Late fee", "Bank fee", "Cash back reward", "Paycheck", "Interest earned",
    }  # fmt: skip
    assert not any("ZELLE" in t.description or "VENMO" in t.description for t in TEMPLATES)


# --- surface conventions ---------------------------------------------------------------------


def test_descriptor_length_limits(built):
    for r in all_rows(built):
        d = r["input"]["description"]
        assert 3 <= len(d) <= MAX_DESCRIPTION_LEN
        if (
            r["meta"]["issuer_format"] in ("capitalone-card", "chase-card", "simplefin-credit")
            and r["meta"]["brand"]
        ):
            assert len(d) <= 45, d  # card-network descriptors stay short


def test_truncation_to_card_network_widths(catalog):
    rng = random.Random(3)
    long_brand = max(catalog.brands, key=lambda b: max(len(x) for x in b.descriptors))
    lens = [len(render_merchant(long_brand, "capitalone-card", rng)["description"]) for _ in range(300)]
    assert any(22 <= n <= 25 for n in lens) and max(lens) < 60


def test_sign_conventions(built):
    for r in all_rows(built):
        i, t = r["input"], r["target"]
        fmt = r["meta"]["issuer_format"]
        assert (
            i["account_kind"] == "credit"
            if FORMATS[fmt] == "credit"
            else i["account_kind"] in ("checking", "savings")
        )
        assert i["amount"] == round(i["amount"], 2) and i["amount"] != 0
        if t["kind"] == "spend":
            assert i["amount"] < 0
        elif t["kind"] in ("refund", "credit", "income"):
            assert i["amount"] > 0
        elif t["kind"] == "payment":
            assert i["account_kind"] == "credit" and i["amount"] > 0
        elif t["kind"] == "transfer":
            assert i["account_kind"] != "credit"
        if t["kind"] == "refund":
            assert i["account_kind"] == "credit"
    # transfers go both ways, card payments from checking go out
    pay = [r for r in all_rows(built) if str(r["meta"]["template"]).startswith("pay_card:")]
    assert pay and all(r["input"]["amount"] < 0 for r in pay)


def test_provider_field_conventions(built):
    fmts = Counter()
    for r in all_rows(built):
        i, fmt = r["input"], r["meta"]["issuer_format"]
        fmts[fmt] += 1
        if fmt.startswith("simplefin"):
            assert i["issuer_category"] is None
        if fmt == "simplefin-depository" and r["meta"]["brand"]:
            assert i["counterparty"]
        if fmt in ("capitalone-card", "sofi"):
            assert i["counterparty"] is None
        if fmt == "chase-card" and r["meta"]["brand"]:
            assert i["issuer_category"].endswith(("|Sale", "|Return"))
        if fmt == "truist-checking" and r["meta"]["brand"]:
            assert i["description"].split(" ")[0] in {"DEBIT", "POS", "CHECKCARD", "PURCHASE"}
    assert set(fmts) == set(FORMATS)


def test_processor_prefixes_and_refunds_appear(built):
    descs = [r["input"]["description"] for r in all_rows(built)]
    for p in ("SQ *", "TST*", "APPLE.COM/BILL"):
        assert any(p in d for d in descs), p
    refunds = [r for r in all_rows(built) if r["target"]["kind"] == "refund"]
    assert refunds and all(r["meta"]["template"] == "refund" for r in refunds)
    nc = sum(" NC" in r["input"]["description"] for r in all_rows(built))
    assert nc > 100


def test_render_guards(catalog):
    rng = random.Random(0)
    with pytest.raises(ValueError):
        render_merchant(catalog.brands[0], "sofi", rng, refund=True)
    with pytest.raises(ValueError):
        render_nonmerchant(TEMPLATES[0], "sofi", rng)  # credit template on a depository format


# --- CLI / outputs ---------------------------------------------------------------------------


def test_build_writes_outputs(tmp_path):
    out = tmp_path / "synth"
    sample = tmp_path / "sample.jsonl"
    st = sb.build(600, 5, out, sample)
    for name in ("train.jsonl", "dev.jsonl", "test.jsonl", "stats.json"):
        assert (out / name).exists()
    rows = [json.loads(line) for s in sb.SPLITS for line in (out / f"{s}.jsonl").read_text().splitlines()]
    assert len(rows) == st["total"] == 600
    assert set(rows[0]) == {"id", "split", "input", "target", "meta"}
    assert set(rows[0]["input"]) == {
        "description",
        "counterparty",
        "issuer_category",
        "amount",
        "account_kind",
        "date",
    }
    assert set(rows[0]["target"]) == {"merchant_group", "category", "subcategory", "kind"}
    assert set(rows[0]["meta"]) >= {"brand", "issuer_format", "template"}
    stats = json.loads((out / "stats.json").read_text())
    assert stats["by_split"] == {"train": 480, "dev": 60, "test": 60}
    assert len(sample.read_text().splitlines()) == 50


def test_committed_sample_fixture():
    path = Path(__file__).parent / "fixtures" / "synth_sample.jsonl"
    if not path.exists():
        pytest.skip("synth sample not generated")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 50
    assert {r["split"] for r in rows} == set(sb.SPLITS)
    assert all(r["target"]["category"] in CATEGORIES for r in rows)
