"""Offline tests for scripts/import_hf_transactions.py on tiny hand-made fixtures (no network, no real data)."""

import csv
import importlib.util
import json
from pathlib import Path

import pytest

from hrc_slm.eval import categorize
from hrc_slm.taxonomy import CATEGORIES

ROOT = Path(__file__).parent.parent
_spec = importlib.util.spec_from_file_location("import_hf", ROOT / "scripts" / "import_hf_transactions.py")
imp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(imp)

MAPPING = {
    "pairs": {
        "food_and_drink/coffee": {"category": "Dining & Bars", "subcategory": "Coffee"},
        "housing/rent": {"category": "Housing", "subcategory": "Rent", "drop_channels": ["zelle"]},
        "income/payroll": {"category": "Income & Credits", "subcategory": "Paycheck", "kind": "income"},
        "transfer_in/credit_card_payment": {
            "category": "Transfers & Payments",
            "subcategory": "Card payment",
            "kind": "payment",
            "merchant_group": "Card payment",
        },
        "cash/atm_withdrawal": {"drop": "no cash category"},
        "software/subscription": {
            "by_merchant": {
                "Adobe": {"category": "Subscriptions & Software", "subcategory": "Design software"}
            }
        },
    }
}


def tx(i, cat, sub, merchant, desc, amount, account="K1", channel="in_store", fraud="False"):
    return {
        "transaction_id": f"T{i:04d}",
        "account_id": account,
        "transaction_date": "2025-03-01",
        "amount": str(amount),
        "description": desc,
        "merchant_name": merchant,
        "category": cat,
        "subcategory": sub,
        "channel": channel,
        "is_fraud": fraud,
    }


def test_shipped_mapping_targets_are_real_hrc_labels():
    mapping = imp.load_mapping(ROOT / "configs" / "hf_category_map_misata.yaml")
    assert imp.validate_mapping(mapping, CATEGORIES) == []
    assert len(mapping["pairs"]) > 90
    for pair, entry in mapping["pairs"].items():
        assert "/" in pair
        assert "drop" in entry or "by_merchant" in entry or "category" in entry, pair


def test_validate_mapping_flags_labels_outside_the_taxonomy():
    bad = {"pairs": {"a/b": {"category": "Dining & Bars", "subcategory": "Teahouse"}}}
    assert imp.validate_mapping(bad, CATEGORIES) == ["a/b: Dining & Bars / Teahouse"]


def test_map_row_spend_refund_and_drops():
    row, why = imp.map_row(
        tx(1, "food_and_drink", "coffee", "Kettle Coffee", "SQ *KETTLE COFFEE", -5.5), "credit_card", MAPPING
    )
    assert why == "ok"
    assert row["input"] == {
        "description": "SQ *KETTLE COFFEE",
        "counterparty": None,
        "issuer_category": None,
        "amount": -5.5,
        "account_kind": "credit",
        "date": "2025-03-01",
    }
    assert row["target"] == {
        "merchant_group": "Kettle Coffee",
        "category": "Dining & Bars",
        "subcategory": "Coffee",
        "kind": "spend",
    }
    assert row["meta"]["brand"] == "Kettle Coffee" and row["meta"]["seen_brand"] is False

    refund, _ = imp.map_row(
        tx(2, "food_and_drink", "coffee", "Kettle Coffee", "KETTLE COFFEE", 5.5), "credit_card", MAPPING
    )
    assert refund["target"]["kind"] == "refund" and refund["target"]["category"] == "Dining & Bars"
    assert imp.map_row(tx(3, "food_and_drink", "coffee", "K", "K", 5.5), "checking", MAPPING) == (
        None,
        "refund_on_depository",
    )
    assert imp.map_row(tx(4, "cash", "atm_withdrawal", "", "ATM", -40), "checking", MAPPING) == (
        None,
        "drop:cash/atm_withdrawal",
    )
    assert imp.map_row(tx(5, "giving", "charity", "X", "X", -1), "checking", MAPPING) == (None, "unmapped")
    zelle_rent = tx(6, "housing", "rent", "Zelle", "Zelle payment to landlord", -900, channel="zelle")
    assert imp.map_row(zelle_rent, "checking", MAPPING) == (None, "drop_channel:housing/rent")
    assert (
        imp.map_row(tx(7, "food_and_drink", "coffee", "K", "K", -3, fraud="True"), "checking", MAPPING)[1]
        == "fraud"
    )
    assert (
        imp.map_row(tx(8, "income", "payroll", "Acme", "ACME PAYROLL", -10), "checking", MAPPING)[1] == "sign"
    )


def test_map_row_fixed_merchant_group_and_by_merchant():
    pay, _ = imp.map_row(
        tx(1, "transfer_in", "credit_card_payment", "", "PAYMENT - THANK YOU", 50), "credit_card", MAPPING
    )
    assert pay["target"] == {
        "merchant_group": "Card payment",
        "category": "Transfers & Payments",
        "subcategory": "Card payment",
        "kind": "payment",
    }
    assert pay["meta"]["brand"] is None
    adobe, _ = imp.map_row(
        tx(2, "software", "subscription", "Adobe", "ADOBE *CC", -20), "credit_card", MAPPING
    )
    assert adobe["target"]["subcategory"] == "Design software"
    other = imp.map_row(tx(3, "software", "subscription", "Zoom", "ZOOM", -15), "credit_card", MAPPING)
    assert other == (None, "drop:software/subscription")


def test_decontaminate_by_merchant_name_prefix_and_description(tmp_path):
    synth = tmp_path / "train.jsonl"
    synth.write_text(
        json.dumps(
            {
                "input": {"description": "PURCHASE INTEREST CHARGE 12"},
                "target": {"merchant_group": "Walmart"},
                "meta": {"brand": "Walmart Supercenter"},
            }
        )
        + "\n"
    )
    names, descs = imp.contamination_keys([synth, tmp_path / "missing.jsonl"])
    assert {"walmart", "walmartsupercenter"} <= names and "purchaseinterestcharge" in descs
    rows = [
        imp.map_row(tx(1, "food_and_drink", "coffee", "Walmart Inc", "WAL-MART #1", -5), "checking", MAPPING)[
            0
        ],
        imp.map_row(tx(2, "food_and_drink", "coffee", "Kettle Coffee", "KETTLE", -5), "checking", MAPPING)[0],
        imp.map_row(
            tx(3, "transfer_in", "credit_card_payment", "", "PURCHASE INTEREST CHARGE 99", 5),
            "credit_card",
            MAPPING,
        )[0],
    ]
    kept, dropped = imp.decontaminate(rows, names, descs)
    assert [r["target"]["merchant_group"] for r in kept] == ["Kettle Coffee"]
    assert dropped == {"merchant_seen": 1, "description_seen": 1}


def test_short_names_match_only_exactly():
    assert imp.name_hit("Tim", {"timhortons"}) is False
    assert imp.name_hit("Tim Hortons Cafe", {"timhortons"}) is True


def test_dedupe_ignores_digits_but_keeps_sign_and_account():
    def r(desc, amount, kind="checking"):
        return {"input": {"description": desc, "amount": amount, "account_kind": kind}}

    rows = [
        r("STARBUCKS 123", -5),
        r("STARBUCKS 456", -6),
        r("STARBUCKS 456", 6),
        r("STARBUCKS 1", -5, "credit"),
    ]
    assert len(imp.dedupe(rows)) == 3


def test_stratified_sample_floor_and_merchant_round_robin():
    rows = []
    for i in range(100):
        rows.append(
            {
                "id": f"a{i}",
                "target": {
                    "category": "Dining & Bars",
                    "subcategory": "Coffee",
                    "merchant_group": f"M{i % 2}",
                },
            }
        )
    for i in range(4):
        rows.append(
            {"id": f"b{i}", "target": {"category": "Housing", "subcategory": "Rent", "merchant_group": "R"}}
        )
    out = imp.stratified_sample(rows, 20, seed=1, floor=3)
    subs = [r["target"]["subcategory"] for r in out]
    assert len(out) == 20 and subs.count("Rent") == 3
    coffee = [r["target"]["merchant_group"] for r in out if r["target"]["subcategory"] == "Coffee"]
    assert abs(coffee.count("M0") - coffee.count("M1")) <= 1
    assert imp.stratified_sample(rows, 20, seed=1, floor=3) == out  # deterministic


def test_mix_and_total_variation():
    rows = [{"target": {"category": c}} for c in ["A", "A", "B", "C"]]
    assert imp.mix(rows) == {"A": 0.5, "B": 0.25, "C": 0.25}
    assert imp.total_variation({"A": 1.0}, {"B": 1.0}) == 1.0
    assert imp.total_variation({"A": 0.5, "B": 0.5}, {"A": 0.5, "B": 0.5}) == 0.0


def test_build_end_to_end_writes_eval_ready_rows(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    with (raw / "accounts.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, ["account_id", "account_type"])
        w.writeheader()
        w.writerows(
            [
                {"account_id": "K1", "account_type": "checking"},
                {"account_id": "K2", "account_type": "credit_card"},
            ]
        )
    txs = [
        tx(i, "food_and_drink", "coffee", f"Cafe {i % 7}", f"SQ *CAFE {chr(65 + i % 26)}{i}", -4 - i, "K2")
        for i in range(40)
    ]
    txs += [
        tx(100 + i, "income", "payroll", "Acme Co", f"ACME CO PAYROLL {'X' * (i + 1)}", 900, "K1")
        for i in range(5)
    ]
    txs += [tx(200, "cash", "atm_withdrawal", "", "ATM 1", -60, "K1")]
    txs += [tx(201, "transfer_in", "credit_card_payment", "", "PAYMENT THANK YOU", 120, "K2")]
    with (raw / "transactions.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, list(txs[0]))
        w.writeheader()
        w.writerows(txs)
    mapping = tmp_path / "map.yaml"
    import yaml

    mapping.write_text(yaml.safe_dump(MAPPING))
    seen = tmp_path / "train.jsonl"
    seen.write_text(
        json.dumps({"target": {"merchant_group": "Cafe 3"}, "input": {"description": "PAYMENT THANK YOU"}})
        + "\n"
    )
    out = tmp_path / "out"
    stats = imp.build(raw, out, mapping, decontam_paths=[seen], n=12, seed=0, synth_test=None, real=None)

    assert stats["source"]["rows"] == 47
    assert stats["mapping"]["mapped"] == 46 and stats["mapping"]["dropped_by_reason"] == {
        "drop:cash/atm_withdrawal": 1
    }
    assert (
        stats["decontamination"]["merchant_seen"] == 6 and stats["decontamination"]["description_seen"] == 1
    )
    assert stats["oracle_check"]["oracle_fired"] >= 5  # depository inflows: HRC's built-in says income
    test = categorize.load_rows(out / "misata_test.jsonl")
    assert len(test) == stats["test"]["rows"] > 0  # floor of 15 per subcategory wins over n here
    assert all(r["id"].startswith("misata-test-") and r["split"] == "test" for r in test)
    assert all(set(r["target"]) == {"merchant_group", "category", "subcategory", "kind"} for r in test)
    pool = categorize.load_rows(out / "misata_pool.jsonl")
    test_merchants = {r["target"]["merchant_group"] for r in test if r["meta"]["brand"]}
    assert not any(r["target"]["merchant_group"] in test_merchants for r in pool if r["meta"]["brand"])
    assert not {r["meta"]["source_id"] for r in test} & {r["id"] for r in pool}
    saved = json.loads((out / "misata_stats.json").read_text())
    assert saved["test"]["rows"] == len(test)


def test_build_refuses_a_mapping_outside_the_taxonomy(tmp_path):
    mapping = tmp_path / "map.yaml"
    mapping.write_text('pairs:\n  a/b: {category: "Dining & Bars", subcategory: "Teahouse"}\n')
    with pytest.raises(ValueError, match="Teahouse"):
        imp.build(tmp_path, tmp_path, mapping, decontam_paths=[], synth_test=None)
