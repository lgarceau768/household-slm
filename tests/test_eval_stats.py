import importlib.util
import json
from pathlib import Path

import pytest

from hrc_slm.eval import stats

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("report_stats", ROOT / "scripts" / "report_stats.py")
report_stats = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report_stats)


def row(i, mg, ok=True, cat="Dining & Bars", kind="spend", brand=None, pred_none=False):
    return {
        "id": i,
        "meta": {"brand": brand},
        "target": {"merchant_group": mg, "category": cat, "subcategory": "x", "kind": kind},
        "pred": None if pred_none else {"category": cat if ok else "Other", "subcategory": "x"},
    }


def test_cluster_key_fallbacks():
    assert stats.cluster_key(row("1", "Joe's  Pizza!")) == "joespizza"
    assert stats.cluster_key(row("2", "", brand="Acme Co")) == "acmeco"
    assert stats.cluster_key(row("3", None)) == "id:3"


def test_accuracy_counts_invalid_as_wrong():
    rows = [row("1", "a"), row("2", "a", ok=False), row("3", "b", pred_none=True)]
    assert stats.accuracy(rows) == pytest.approx(1 / 3)


def test_macro_accuracy_weights_merchants_equally():
    rows = [row(str(i), "big") for i in range(8)] + [row("x", "small", ok=False), row("y", "small", ok=False)]
    assert stats.accuracy(rows) == pytest.approx(0.8)
    assert stats.merchant_macro_accuracy(rows) == pytest.approx(0.5)


def test_clustered_ci_is_seeded_and_wider_than_row_bootstrap():
    # errors concentrated in two merchants out of twenty
    rows = []
    for m in range(20):
        for j in range(10):
            rows.append(row(f"{m}-{j}", f"m{m}", ok=not (m < 2)))
    a = stats.clustered_ci(rows, reps=300, seed=1)
    assert a == stats.clustered_ci(rows, reps=300, seed=1)
    assert a[0] < 0.9 < a[1]
    assert a[1] - a[0] > 0.1  # a row-level bootstrap would give about +-0.04


def test_clustered_ci_degenerate():
    rows = [row(str(i), f"m{i}") for i in range(5)]
    assert stats.clustered_ci(rows, reps=50) == (1.0, 1.0)
    assert stats.clustered_ci([], reps=10)[0] != stats.clustered_ci([], reps=10)[0]  # nan


def test_mcnemar_exact():
    assert stats.mcnemar_exact(0, 0) == 1.0
    assert stats.mcnemar_exact(5, 5) == 1.0
    assert stats.mcnemar_exact(0, 10) == pytest.approx(2 / 1024)
    assert stats.mcnemar_exact(10, 0) == stats.mcnemar_exact(0, 10)


def test_paired_comparison_uses_shared_ids_only():
    a = [row(str(i), f"m{i % 5}", ok=(i % 4 != 0)) for i in range(40)]
    b = [row(str(i), f"m{i % 5}", ok=True) for i in range(20, 60)]
    out = stats.paired_comparison(a, b, reps=200, seed=3)
    assert out["n"] == 20
    assert out["a_only_correct"] == 0
    assert out["b_only_correct"] == 5
    assert out["diff"] == pytest.approx(-0.25)
    assert out["mcnemar_p"] == pytest.approx(stats.mcnemar_exact(0, 5))
    assert out["diff_ci"][0] <= out["diff"] <= out["diff_ci"][1]


def test_strata_exact_substring_description_and_non_merchant():
    train = [
        {"meta": {"brand": "Starbucks"}, "target": {"merchant_group": "Starbucks", "kind": "spend"}},
        {"meta": {"brand": None}, "target": {"merchant_group": "Transfer", "kind": "transfer"}},
    ]
    brands = stats.train_brand_keys(train)
    assert brands == {"starbucks"}
    rows = [
        row("1", "Starbucks"),  # exact
        row("2", "Starbucks Reserve Roastery"),  # substring of merchant_group
        row("3", "Zed's Diner"),  # strict-unseen by name...
        row("4", "Obscure Cafe"),  # ...seen via description
        row("5", "Transfer", cat="Transfers & Payments", kind="transfer"),
        row("6", "Paycheck Co", cat="Income & Credits"),  # category-only non-merchant
        row("7", "Zed's Diner", ok=False),
    ]
    desc = {"4": "SQ *STARBUCKS #12 CITY"}
    s = {r["id"]: stats.stratum(r, brands, desc.get(r["id"])) for r in rows}
    assert s == {
        "1": "seen",
        "2": "seen",
        "3": "strict_unseen",
        "4": "seen",
        "5": "non_merchant",
        "6": "non_merchant",
        "7": "strict_unseen",
    }
    acc = stats.strata_accuracy(rows, brands, desc)
    assert acc["seen"]["n"] == 3
    assert acc["strict_unseen"] == {"n": 2, "accuracy": 0.5}
    assert acc["non_merchant"]["n"] == 2


def test_short_brand_does_not_match_by_substring():
    assert stats.stratum(row("1", "Cafe Zed"), {"ca"}, "CA CAFE") == "strict_unseen"


def _write_results(path, arm, rows):
    path.write_text(json.dumps({"arm": arm, "runid": "r", "predictions": rows}))


def test_privacy_guard(tmp_path):
    priv = tmp_path / "results" / "private"
    priv.mkdir(parents=True)
    f = priv / "in.json"
    with pytest.raises(SystemExit):
        report_stats.check_privacy([f], tmp_path / "results" / "stats")
    report_stats.check_privacy([f], priv / "stats")
    report_stats.check_privacy([tmp_path / "in.json"], tmp_path / "anything")


def test_report_has_no_row_identifiers(tmp_path):
    priv = tmp_path / "results" / "private"
    priv.mkdir(parents=True)
    rows = [row(f"secret-id-{i}", f"Secret Merchant {i % 6}", ok=(i % 5 != 0)) for i in range(60)]
    _write_results(priv / "a.json", "bedrock:claude-haiku-5-5", rows)
    _write_results(priv / "b.json", "other", rows[::-1])
    train = tmp_path / "train.jsonl"
    train.write_text(
        json.dumps(
            {"meta": {"brand": "Other Brand"}, "target": {"merchant_group": "Other Brand", "kind": "spend"}}
        )
    )
    report_stats.main(
        [
            "--dir",
            str(tmp_path),
            "--glob",
            "results/private/*.json",
            "--out",
            str(priv / "stats"),
            "--train",
            str(train),
            "--sources",
            "--reps",
            "50",
        ]
    )
    text = (priv / "stats.md").read_text() + (priv / "stats.json").read_text()
    assert "secret" not in text.lower()
    rep = json.loads((priv / "stats.json").read_text())
    assert rep["vs_ref"]["other"]["n"] == 60
    assert rep["arms"]["other"]["strata"]["strict_unseen"]["n"] == 60
