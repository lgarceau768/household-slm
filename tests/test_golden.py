"""Golden-set builder, using tiny synthetic CSV/SQLite inputs only (never real data)."""

import json
import sqlite3

import pytest

from hrc_slm.eval import golden as g
from hrc_slm.taxonomy import CATEGORIES, TXN_KINDS

LEDGER_HDR = (
    "date,merchant_raw,merchant_clean,issuer_category,amount,merchant_group,category,subcategory,txn_id"
)
LEDGER = [
    LEDGER_HDR,
    "2026-01-02,ACME COFFEE #1,ACME COFFEE,Dining,-4.50,Acme Coffee,Dining & Bars,Coffee,t1",
    "2026-01-03,ZED MART,ZED MART,Merchandise,-20.00,Zed Mart,Shopping,General merchandise,t2",
    "2026-01-04,CARD PMT,CARD PMT,Payment/Credit,100.00,Card Payment,Transfers & Payments,Card payment,t3",
    "2026-01-05,CASHBACK,CASHBACK,Payment/Credit,5.00,Cash Back,Transfers & Payments,Cash back reward,t4",
    "2026-01-06,SWEETS,SWEETS,Dining,-3.00,Sweets,Dining & Bars,Dessert,t5",
    "2026-01-07,WEIRD,WEIRD,Other,-3.00,Weird,Nonsense,Nope,t6",
    "2026-01-08,BAD,BAD,Other,abc,Bad,Shopping,General merchandise,t7",
]
MAP_NO_HEADER = [
    "ACME COFFEE,Acme Coffee,Dining & Bars,Coffee,X,NO,n",
    "ZED MART,Zed Mart,Shopping,General merchandise,X,NO,n",
]
MAP_HEADER = [
    "merchant_clean,merchant_group,category,subcategory,necessity,likely_recurring,notes",
    "ZED MART,Zed Corp,Shopping,Electronics,X,NO,n",
    "NEW PLACE,New Place,Dining & Bars,Hotel cafe,X,NO,n",
    "BROKEN,Broken,Dining & Bars,Mystery,X,NO,n",
]


@pytest.fixture
def train(tmp_path):
    p = tmp_path / "train.jsonl"
    p.write_text(
        json.dumps({"meta": {"brand": "Acme Coffee"}}) + "\n" + json.dumps({"meta": {"brand": None}}) + "\n"
    )
    return p


@pytest.fixture
def data_dir(tmp_path):
    d = tmp_path / "csv"
    d.mkdir()
    (d / "nov_ledger.csv").write_text("\n".join(LEDGER) + "\n")
    (d / "category_map.csv").write_text("\n".join(MAP_NO_HEADER) + "\n")
    (d / "category_map_nov.csv").write_text("\n".join(MAP_HEADER) + "\n")
    return d


def _read(p):
    return [json.loads(line) for line in p.read_text().splitlines()]


def test_resolve_label():
    assert g.resolve_label("Dining & Bars", "Coffee") == ("Dining & Bars", "Coffee")
    assert g.resolve_label("Dining", "Coffee") == ("Dining & Bars", "Coffee")  # legacy category
    assert g.resolve_label("Dining & Bars", "Dessert") == ("Dining & Bars", "Bakery")  # legacy sub
    assert g.resolve_label("Transfers & Payments", "Cash back reward") == (
        "Income & Credits",
        "Cash back reward",
    )
    assert g.resolve_label("Uncategorized", "") == ("Uncategorized", "")
    assert g.resolve_label("Dining & Bars", "Mystery") is None
    assert g.resolve_label("Nonsense", "Coffee") is None
    assert g.resolve_label("Shopping", "Home goods") == ("Shopping", "Home goods")


def test_derive_kind():
    assert g.derive_kind("Transfers & Payments", "Card payment", 10) == "payment"
    assert g.derive_kind("Income & Credits", "Cash back reward", 5) == "credit"
    assert g.derive_kind("Shopping", "Clothing", 9) == "refund"
    assert g.derive_kind("Shopping", "Clothing", -9) == "spend"
    assert g.derive_kind("Shopping", "Clothing", None) == "spend"


def test_build_csv(tmp_path, data_dir, train):
    out = tmp_path / "private"
    stats = g.build(data_dir=data_dir, train_path=train, out_dir=out)
    rows = _read(out / "golden.jsonl")
    assert len(rows) == 5
    assert stats["ledger_read"] == 7 and stats["ledger_kept"] == 5
    assert stats["ledger_dropped_unmapped"] == 1 and stats["ledger_dropped_bad_amount"] == 1
    assert stats["ledger_label_remapped"] == 2
    for r in rows:
        assert r["split"] == "golden" and r["id"].startswith("golden-")
        assert set(r["input"]) == {
            "description",
            "counterparty",
            "issuer_category",
            "amount",
            "account_kind",
            "date",
        }
        t = r["target"]
        assert t["subcategory"] in CATEGORIES[t["category"]] and t["kind"] in TXN_KINDS
        assert r["meta"]["source"] == "ledger-csv"
        assert r["input"]["account_kind"] == "credit"
    by = {r["input"]["description"]: r for r in rows}
    assert by["ACME COFFEE #1"]["meta"]["seen_brand"] is True
    assert by["ZED MART"]["meta"]["seen_brand"] is False
    assert by["CASHBACK"]["target"]["category"] == "Income & Credits"
    assert by["CASHBACK"]["target"]["kind"] == "credit"
    assert by["CARD PMT"]["target"]["kind"] == "payment"
    assert stats["golden_seen_brand"] == 1 and stats["golden_unseen_brand"] == 4


def test_build_map(tmp_path, data_dir, train):
    out = tmp_path / "private"
    stats = g.build(data_dir=data_dir, train_path=train, out_dir=out)
    rows = {r["input"]["description"]: r for r in _read(out / "golden_map.jsonl")}
    assert set(rows) == {"ACME COFFEE", "ZED MART", "NEW PLACE"}  # header-less file read; broken dropped
    assert rows["ZED MART"]["target"]["merchant_group"] == "Zed Mart"  # earlier file wins
    assert rows["NEW PLACE"]["target"]["subcategory"] == "Coffee"
    assert rows["ACME COFFEE"]["meta"] == {"source": "category-map", "seen_brand": True}
    assert rows["ACME COFFEE"]["input"]["amount"] is None
    assert stats["map_dropped_unmapped"] == 1 and stats["map_conflicting_merchant"] == 1
    assert "map_duplicate_merchant" not in stats


def _make_db(path):
    con = sqlite3.connect(path)
    con.executescript(
        """
        CREATE TABLE accounts (id TEXT PRIMARY KEY, kind TEXT NOT NULL);
        CREATE TABLE transactions (
          id TEXT PRIMARY KEY, account_id TEXT, description TEXT, counterparty TEXT, issuer_category TEXT,
          amount REAL, date TEXT, kind TEXT, merchant_group TEXT, merchant_clean TEXT, category TEXT,
          subcategory TEXT, category_source TEXT, superseded_by TEXT);
        INSERT INTO accounts VALUES ('a1','credit'), ('a2','checking');
        """
    )
    rows = [
        (
            "1",
            "a1",
            "ACME COFFEE 9",
            None,
            "Dining",
            -4.0,
            "2026-02-01",
            "spend",
            "Acme Coffee",
            None,
            "Dining & Bars",
            "Coffee",
            "override",
            None,
        ),
        (
            "2",
            "a1",
            "ZED 1",
            None,
            None,
            -9.0,
            "2026-02-02",
            "spend",
            None,
            "Zed",
            "Shopping",
            "General merchandise",
            "rule:5",
            None,
        ),
        (
            "3",
            "a2",
            "PAYROLL",
            "Employer",
            None,
            900.0,
            "2026-02-03",
            "income",
            "Employer",
            None,
            "Income & Credits",
            "Paycheck",
            "map",
            None,
        ),
        (
            "4",
            "a1",
            "LLM ONE",
            None,
            None,
            -1.0,
            "2026-02-04",
            "spend",
            "Llm",
            None,
            "Shopping",
            "Clothing",
            "llm",
            None,
        ),
        (
            "5",
            "a1",
            "NO CAT",
            None,
            None,
            -1.0,
            "2026-02-04",
            "spend",
            "Nocat",
            None,
            None,
            None,
            "override",
            None,
        ),
        (
            "6",
            "a1",
            "SUPERSEDED",
            None,
            None,
            -1.0,
            "2026-02-04",
            "spend",
            "Sup",
            None,
            "Shopping",
            "Clothing",
            "override",
            "7",
        ),
        (
            "8",
            "a1",
            "LEGACY",
            None,
            None,
            -1.0,
            "2026-02-05",
            "spend",
            "Legacy",
            None,
            "Dining & Bars",
            "Nope",
            "map",
            None,
        ),
    ]
    con.executemany("INSERT INTO transactions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    con.commit()
    con.close()


def test_build_hrc_db(tmp_path, train):
    db = tmp_path / "hrc.sqlite"
    _make_db(db)
    out = tmp_path / "private"
    stats = g.build(hrc_db=db, train_path=train, out_dir=out)
    rows = _read(out / "golden.jsonl")
    assert [r["input"]["description"] for r in rows] == ["ACME COFFEE 9", "ZED 1", "PAYROLL"]
    assert stats["db_read"] == 4 and stats["db_kept"] == 3 and stats["db_dropped_unmapped"] == 1
    assert rows[0]["input"]["account_kind"] == "credit" and rows[0]["meta"]["seen_brand"] is True
    assert rows[1]["target"]["merchant_group"] == "Zed"  # falls back to merchant_clean
    assert rows[2]["target"]["kind"] == "income" and rows[2]["input"]["counterparty"] == "Employer"
    assert rows[2]["input"]["account_kind"] == "checking"
    assert _read(out / "golden_map.jsonl") == []


def test_cli(tmp_path, data_dir, train, capsys):
    from scripts import build_golden

    out = tmp_path / "o"
    rc = build_golden.main(["--data-dir", str(data_dir), "--train", str(train), "--out-dir", str(out)])
    assert rc == 0
    assert json.loads(capsys.readouterr().out)["golden_rows"] == 5
    assert (out / "golden.jsonl").exists()
