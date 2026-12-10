import json
from pathlib import Path

import pytest

from hrc_slm.tools.grading import GRACE, grade, grade_for, js_round, letter_for_gpa

FIXTURES = json.loads((Path(__file__).parent / "fixtures" / "hrc_grade_parity.json").read_text())["scenarios"]
LINE_KEYS = [
    "item",
    "kind",
    "target",
    "graded_target",
    "actual",
    "txns",
    "measured",
    "ratio",
    "grade",
    "delta",
    "one_off",
    "ratio_ex_one_off",
    "grade_ex_one_off",
    "relief",
    "adjusted",
    "grade_adjusted",
    "projected",
    "exhausted_on",
    "subtotal",
]


def test_fixture_count():
    assert len(FIXTURES) >= 30


@pytest.mark.parametrize("sc", FIXTURES, ids=[s["name"] for s in FIXTURES])
def test_parity_with_hrc(sc):
    got = grade(sc["input"]["ledger"], sc["input"]["budget"], sc["input"]["ctx"])
    exp = sc["expected"]
    assert got["overall"] == exp["overall"]
    assert [{k: ln[k] for k in LINE_KEYS} for ln in got["lines"]] == exp["lines"]
    assert {k: got["headline"][k] for k in exp["headline"]} == exp["headline"]
    assert got["debt_by_account"] == exp["debt_by_account"]


def test_grade_thresholds():
    assert grade_for(0.85) == "A" and grade_for(0.851) == "B"
    assert grade_for(1.0) == "B" and grade_for(GRACE) == "B"
    assert grade_for(1.021) == "C" and grade_for(1.15) == "C"
    assert grade_for(1.151) == "D" and grade_for(1.4) == "D" and grade_for(1.41) == "F"


def test_letter_for_gpa():
    assert letter_for_gpa(None) is None
    assert [letter_for_gpa(x) for x in (3.5, 2.5, 1.5, 0.5, 0.49)] == ["A", "B", "C", "D", "F"]


def test_js_round_half_up():
    assert js_round(2.5) == 3 and js_round(-2.5) == -2 and js_round(0.5) == 1


def _line(item, target, **kw):
    base = {
        "position": 0,
        "item": item,
        "target": target,
        "kind": "spend",
        "prorated": True,
        "match": {},
        "donor": False,
        "relief_recipient": False,
        "expected_day": None,
        "personal_funded_by": None,
        "subtotal_of": None,
        "note": None,
        "active": True,
    }
    return {**base, **kw}


def _row(i, cat, amount, **kw):
    base = {
        "id": str(i),
        "date": "2026-03-05",
        "account_id": "a",
        "account_kind": "checking",
        "account_name": "A",
        "kind": "spend",
        "amount": -amount,
        "merchant_group": "m",
        "category": cat,
        "subcategory": None,
        "one_off": False,
        "reimbursable": False,
    }
    return {**base, **kw}


CTX = {"as_of": "2026-03-16", "prorate": 0.5, "net_refunds": False, "balances": []}


def test_relief_goes_to_worst_ratio_first():
    budget = [
        _line("Food", 100, position=0, match={"categories": ["Food"]}, relief_recipient=True),
        _line("Fun", 100, position=1, match={"categories": ["Fun"]}, relief_recipient=True),
        _line("Buffer", 20, position=2, kind="buffer"),
    ]
    ledger = [_row(1, "Food", 80), _row(2, "Fun", 60)]
    out = grade(ledger, budget, CTX)
    assert out["overall"]["relief_order"] == ["Food", "Fun"]
    assert out["overall"]["relief_pool"] == 10
    food, fun = out["lines"][0], out["lines"][1]
    assert (food["grade"], food["relief"]) == ("F", 10) and fun["relief"] == 0


def test_unpaid_bill_not_graded_and_empty_ledger_ungraded():
    budget = [_line("Power", 100, kind="bill", match={"categories": ["Utilities"]}, expected_day=20)]
    out = grade([_row(1, "Food", 5)], budget, CTX)
    assert out["lines"][0]["grade"] is None and out["overall"]["gpa"] is None
    assert grade([], [_line("Food", 100, match={"categories": ["Food"]})], CTX)["lines"][0]["grade"] is None
