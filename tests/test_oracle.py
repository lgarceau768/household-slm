import json
from pathlib import Path

import pytest

from hrc_slm.oracle import Categorizer, clean_merchant, detect_kind

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "hrc_parity.json").read_text())


def test_fixture_is_large_enough():
    assert len(FIXTURE["clean_merchant"]["inputs"]) >= 150


@pytest.mark.parametrize(
    "raw,expected", list(zip(FIXTURE["clean_merchant"]["inputs"], FIXTURE["clean_merchant"]["outputs"]))
)
def test_clean_merchant_parity(raw, expected):
    assert clean_merchant(raw) == expected


def test_detect_kind_parity():
    f = FIXTURE["detect_kind"]
    for inp, expected in zip(f["inputs"], f["outputs"]):
        got = detect_kind(inp["description"], inp["amount"], inp["account_kind"], inp["issuer_category"])
        assert got == expected, inp


def test_categorizer_parity():
    f = FIXTURE["categorizer"]
    cat = Categorizer(f["rules"], f["map_rows"], f["overrides"])
    for t, expected, rule_id in zip(f["txns"], f["outputs"], f["first_rule_ids"]):
        assert cat.categorize(t) == expected, t
        assert cat.first_rule_id(t) == rule_id, t


def test_vape_fix_and_precedence():
    cat = Categorizer(
        category_map=[
            {
                "merchant_clean": "CLOUD VAPE",
                "merchant_group": None,
                "category": "Shopping",
                "subcategory": "Vape & tobacco",
            }
        ]
    )
    t = {
        "id": "x",
        "description": "CLOUD VAPE 12",
        "counterparty": None,
        "issuer_category": None,
        "amount": -5,
        "account_kind": "credit",
    }
    r = cat.categorize(t)
    assert (r["category"], r["category_source"]) == ("Personal Care", "map")
