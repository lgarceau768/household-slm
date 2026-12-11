"""Household generator: shape, determinism, seed/brand/template split discipline."""

import itertools
import json
from datetime import date

import pytest

from hrc_slm.synth.build import split_of, template_splits
from hrc_slm.synth.catalog import load_catalog
from hrc_slm.synth.nonmerchant import TEMPLATES
from hrc_slm.taxonomy import CATEGORIES
from hrc_slm.tools.household import SEED_RANGES, generate_household, owed, split_for_seed

SEEDS = {
    "train": [0, 1, 2, 3, 4, 5],
    "dev": [100_000, 100_001, 100_002],
    "test": [200_000, 200_001, 200_002, 200_003, 200_004],
}


@pytest.fixture(scope="module")
def states():
    return {(sp, s): generate_household(s, sp) for sp, ss in SEEDS.items() for s in ss}


def test_deterministic():
    assert generate_household(7, "train") == generate_household(7, "train")
    assert generate_household(7, "train") != generate_household(8, "train")


def test_json_serializable(states):
    for st in states.values():
        assert json.loads(json.dumps(st)) == st


def test_seed_ranges_disjoint_and_enforced():
    ranges = sorted(SEED_RANGES.values())
    assert all(a[1] <= b[0] for a, b in itertools.pairwise(ranges))
    with pytest.raises(ValueError):
        generate_household(5, "test")
    with pytest.raises(ValueError):
        generate_household(200_000, "train")
    assert [split_for_seed(s) for s in (0, 100_000, 299_999, 300_000)] == ["train", "dev", "test", "heldout"]
    with pytest.raises(ValueError):
        split_for_seed(400_000)


def test_heldout_household_uses_new_seeds_and_test_brands():
    st = generate_household(300_001, "heldout")
    assert st["split"] == "heldout" and st["seed"] == 300_001
    with pytest.raises(ValueError):
        generate_household(200_000, "heldout")
    assert generate_household(300_001, "heldout") == st


def test_shape_within_spec(states):
    for st in states.values():
        s = st["settings"]
        assert len(s["personalAllowances"]) == 2
        assert 3 <= len(st["accounts"]) <= 6
        assert 12 <= len([ln for ln in st["budget"]]) <= 20
        assert 2 <= len(s["debts"]) <= 5
        assert 0 <= len([t for t in s["trips"] if t["end"] < st["today"]]) <= 2
        assert 3 <= len(s["decisions"]) <= 8
        assert 3 <= len(st["months"]) <= 6
        kinds = {ln["kind"] for ln in st["budget"]}
        assert {"bill", "spend", "buffer", "personal", "debt"} <= kinds
        assert len({ln["item"] for ln in st["budget"]}) == len(st["budget"])


def test_transactions_are_categorized_and_dated(states):
    for st in states.values():
        ids = [r["id"] for r in st["transactions"]]
        assert len(set(ids)) == len(ids) > 50
        assert all(r["date"] <= st["today"] for r in st["transactions"])
        assert st["transactions"][0]["date"] >= st["months"][0] + "-01"
        for r in st["transactions"]:
            assert r["category"] in CATEGORIES
            assert r["subcategory"] is None or r["subcategory"] in CATEGORIES[r["category"]]
            date.fromisoformat(r["date"])


def test_monthly_rhythm(states):
    st = states[("train", 1)]
    full = st["months"][:-1]
    rows = st["transactions"]
    for p in full:
        mo = [r for r in rows if r["date"][:7] == p]
        assert sum(1 for r in mo if r["subcategory"] == "Rent") == 1
        assert (
            sum(1 for r in mo if r["category"] == "Income & Credits" and r["subcategory"] == "Paycheck") >= 4
        )
        assert sum(1 for r in mo if r["category"] == "Groceries") >= 3


def test_credit_card_balances_consistent(states):
    for st in states.values():
        for d in st["settings"]["debts"]:
            if d["kind"] == "card":
                acct = next(a for a in st["accounts"] if a["last4"] == d["last4"])
                assert d["balance"] == owed(st, acct["id"], None)


def test_brands_and_templates_stay_inside_their_split(states):
    brand_key = {b.brand: b.key for b in load_catalog().brands}
    tpl_split = template_splits()
    families: dict[str, set[str]] = {}
    for t in TEMPLATES:
        families.setdefault(t.group, set()).add(tpl_split[t.id])
    for (sp, _), st in states.items():
        for r in st["transactions"]:
            if r["brand"]:
                assert split_of(brand_key[r["brand"]]) == sp, (sp, r["brand"])
            elif r["subcategory"] == "Rent":
                assert split_of(r["merchant_group"]) == sp
            elif r["merchant_group"] in families:
                assert sp in families[r["merchant_group"]]


def test_train_and_test_households_share_no_brand():
    def brands(split, seeds):
        return {r["brand"] for s in seeds for r in generate_household(s, split)["transactions"] if r["brand"]}

    a, b = brands("train", range(8)), brands("test", range(200_000, 200_008))
    assert a and b and not a & b
