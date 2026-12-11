import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("label_review", ROOT / "scripts" / "label_review.py")
lr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lr)


def gold_row(i, mg, cat, sub="Restaurant", desc=None):
    return {
        "id": i,
        "split": "golden",
        "input": {"description": desc or f"{mg} 123"},
        "target": {"merchant_group": mg, "category": cat, "subcategory": sub, "kind": "spend"},
        "meta": {"source": "fixture", "seen_brand": False},
    }


def pred(g, cat, sub="Restaurant"):
    return {**g, "pred": {"category": cat, "subcategory": sub}}


GOLD = [
    gold_row("1", "Fake Diner", "Dining & Bars"),
    gold_row("2", "Fake Diner", "Dining & Bars"),
    gold_row("3", "Mixed Mart", "Groceries", "Supermarket"),
    gold_row("4", "Mixed Mart", "Shopping", "General merchandise"),
    gold_row("5", "Odd Shop", "Shopping", "Clothing", desc="ODD </script> SHOP"),
]


def arms():
    good = [pred(g, g["target"]["category"], g["target"]["subcategory"]) for g in GOLD]
    # two Claude arms call Fake Diner groceries; one calls only half of it wrong
    bad = [pred(g, "Groceries", "Supermarket") if g["id"] in ("1", "2") else p for g, p in zip(GOLD, good)]
    half = [pred(g, "Groceries", "Supermarket") if g["id"] == "1" else p for g, p in zip(GOLD, good)]
    return {
        "bedrock:claude-haiku-5-5": bad,
        "bedrock:claude-opus-5-5": half,
        "bedrock:claude-sonnet-5-5+json": good,
        "sagemaker:hrc-slm-tuned": bad,
    }


def test_select_groups_flags_conflicting_and_disputed():
    groups = lr.group_rows(GOLD)
    sel = lr.select_groups(groups, arms(), min_arms=2)
    assert sel == {"fakediner": ["disputed"], "mixedmart": ["conflicting"]}
    # the tuned arm never counts toward a dispute
    assert lr.select_groups(groups, arms(), min_arms=3) == {"mixedmart": ["conflicting"]}


def test_summary_and_sheet_escape_script_close():
    groups = lr.group_rows(GOLD)
    s = lr.summarize("oddshop", groups["oddshop"], ["disputed"], arms())
    assert s["n"] == 1 and s["labels"] == [("Shopping / Clothing", 1)]
    page = lr.render_sheet([s], "x", "bedrock:claude-opus-5-5", "1 group <b>")
    assert "</script> SHOP" not in page
    assert "1 group &lt;b&gt;" in page
    blob = page.split('type="application/json">')[1].split("</script>")[0]
    assert json.loads(blob)["groups"][0]["samples"] == ["ODD </script> SHOP"]


def test_apply_keep_and_change():
    decisions = [
        {"group": "fakediner", "action": "change", "category": "Groceries", "subcategory": "Supermarket"},
        {"group": "mixedmart", "action": "keep", "note": "both fine"},
    ]
    v2, counts = lr.apply_decisions(GOLD, decisions)
    assert [r["target"]["category"] for r in v2] == [
        "Groceries",
        "Groceries",
        "Groceries",
        "Shopping",
        "Shopping",
    ]
    assert v2[0]["meta"]["original_target"]["category"] == "Dining & Bars"
    assert v2[2]["meta"]["label_review"] == "kept" and "label_review" not in v2[4]["meta"]
    assert GOLD[0]["target"]["category"] == "Dining & Bars"  # input untouched
    assert counts == {
        "rows_changed": 2,
        "rows_category_changed": 2,
        "rows_kept": 2,
        "groups_reviewed": 2,
        "groups_keep": 1,
        "groups_change": 1,
    }


@pytest.mark.parametrize(
    "d",
    [
        {"group": "nope", "action": "keep"},
        {"group": "fakediner", "action": "maybe"},
        {"group": "fakediner", "action": "change", "category": "Groceries", "subcategory": "Bar"},
        {"group": "fakediner", "action": "change", "category": "Made up", "subcategory": ""},
    ],
)
def test_apply_rejects_bad_decisions(d):
    with pytest.raises(SystemExit):
        lr.apply_decisions(GOLD, [d])


def test_valid_label_allows_uncategorized_without_sub():
    assert lr.valid_label("Uncategorized", "")
    assert not lr.valid_label("Uncategorized", "Bar")


def test_rescore_original_vs_reviewed():
    decisions = [
        {"group": "fakediner", "action": "change", "category": "Groceries", "subcategory": "Supermarket"}
    ]
    v2, _ = lr.apply_decisions(GOLD, decisions)
    rep = lr.rescore(arms(), v2, "bedrock:claude-sonnet-5-5+json", reps=50)
    o, r = rep["versions"]["original"]["arms"], rep["versions"]["reviewed"]["arms"]
    assert o["bedrock:claude-haiku-5-5"]["accuracy"] == pytest.approx(3 / 5)
    assert r["bedrock:claude-haiku-5-5"]["accuracy"] == pytest.approx(1.0)
    assert r["bedrock:claude-sonnet-5-5+json"]["reviewed_subset"] == {"n": 2, "accuracy": 0.0}
    assert rep["n_reviewed_rows"] == 2
    assert rep["versions"]["reviewed"]["vs_ref"]["bedrock:claude-haiku-5-5"]["a_only_correct"] == 2
    md = lr.to_markdown(rep, {"rows_changed": 2})
    assert "| bedrock:claude-haiku-5-5 | 5 | 60.0" in md and "+40.0" in md


def write_inputs(tmp_path):
    priv = tmp_path / "results" / "private"
    priv.mkdir(parents=True)
    golden = tmp_path / "golden.jsonl"
    golden.write_text("".join(json.dumps(r) + "\n" for r in GOLD))
    for i, (name, preds) in enumerate(arms().items()):
        (priv / f"categorize_{i}_golden2.json").write_text(
            json.dumps({"arm": name, "runid": "t", "predictions": preds})
        )
    return golden, priv


def test_cli_sheet_and_apply(tmp_path, capsys):
    golden, priv = write_inputs(tmp_path)
    common = ["--golden", str(golden), "--glob", str(priv / "categorize_*_golden2.json")]
    lr.main(["sheet", *common, "--out", str(priv / "sheet.html")])
    assert "2 merchant groups" in (priv / "sheet.html").read_text()
    dec = priv / "dec.json"
    dec.write_text(json.dumps({"version": 1, "decisions": [{"group": "mixedmart", "action": "keep"}]}))
    lr.main(
        [
            "apply",
            *common,
            "--decisions",
            str(dec),
            "--out-golden",
            str(priv / "g2.jsonl"),
            "--out",
            str(priv / "rescore"),
            "--reps",
            "20",
        ]
    )
    assert len((priv / "g2.jsonl").read_text().splitlines()) == 5
    rep = json.loads((priv / "rescore.json").read_text())
    assert rep["review_counts"]["groups_keep"] == 1
    assert "Fake Diner" not in capsys.readouterr().out


def test_cli_refuses_public_outputs(tmp_path):
    golden, priv = write_inputs(tmp_path)
    with pytest.raises(SystemExit, match="refusing"):
        lr.main(
            [
                "sheet",
                "--golden",
                str(golden),
                "--glob",
                str(priv / "*.json"),
                "--out",
                str(tmp_path / "x.html"),
            ]
        )
