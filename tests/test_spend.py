import json
import threading

import pytest

from hrc_slm.spend import SpendCapExceeded, SpendGuard, default_cap


def test_no_cap_by_default_but_env_and_flag_opt_in(monkeypatch, tmp_path):
    monkeypatch.delenv("HRC_SPEND_CAP_TEACHER", raising=False)
    monkeypatch.delenv("HRC_SPEND_CAP_BASELINE", raising=False)
    assert default_cap("teacher") is None and default_cap("baseline") is None
    monkeypatch.setenv("HRC_SPEND_CAP_BASELINE", "3.5")
    assert default_cap("baseline") == 3.5
    assert SpendGuard(None, "baseline", tmp_path / "l.jsonl").cap_usd == 3.5
    assert SpendGuard(2, "baseline", tmp_path / "l.jsonl").cap_usd == 2.0  # the flag wins


def test_without_a_cap_nothing_stops_but_the_ledger_still_records(monkeypatch, tmp_path):
    monkeypatch.delenv("HRC_SPEND_CAP_TEACHER", raising=False)
    g = SpendGuard(None, "teacher", tmp_path / "l.jsonl")
    g.record("m", {}, 1_000_000.0)
    g.check()  # never raises
    assert g.total() == 1_000_000.0


def test_check_raises_once_cap_reached(tmp_path):
    g = SpendGuard(1.0, "teacher", tmp_path / "l.jsonl")
    g.check()
    g.record("claude-sonnet-5-5", {"input_tokens": 10}, 0.6)
    g.check()
    g.record("claude-sonnet-5-5", {"input_tokens": 10}, 0.5)
    with pytest.raises(SpendCapExceeded, match="teacher"):
        g.check()
    assert g.total() == pytest.approx(1.1)


def test_purposes_are_separate_and_ledger_persists(tmp_path):
    p = tmp_path / "sub" / "l.jsonl"
    SpendGuard(10, "teacher", p).record("m", {}, 9.0)
    SpendGuard(10, "baseline", p).record("m", {}, 4.0)
    again = SpendGuard(10, "teacher", p)  # new process: reads the ledger
    assert again.total() == 9.0
    rows = [json.loads(x) for x in p.read_text().splitlines()]
    assert {r["purpose"] for r in rows} == {"teacher", "baseline"}
    assert set(rows[0]) == {"ts", "purpose", "model", "usage", "cost_usd"}  # never prompt text


def test_sees_appends_from_another_guard_and_partial_line(tmp_path):
    p = tmp_path / "l.jsonl"
    a, b = SpendGuard(1, "teacher", p), SpendGuard(1, "teacher", p)
    assert a.total() == 0
    b.record("m", {}, 0.4)
    assert a.total() == pytest.approx(0.4)
    with p.open("a") as f:
        f.write('{"purpose": "teacher", "cost_usd": 5')  # half-written line is ignored for now
    assert a.total() == pytest.approx(0.4)
    with p.open("a") as f:
        f.write("}\n")
    assert a.total() == pytest.approx(5.4)


def test_threaded_records(tmp_path):
    g = SpendGuard(100, "teacher", tmp_path / "l.jsonl")
    ts = [threading.Thread(target=lambda: [g.record("m", {}, 0.01) for _ in range(20)]) for _ in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert g.total() == pytest.approx(0.8)
    assert len((tmp_path / "l.jsonl").read_text().splitlines()) == 80
