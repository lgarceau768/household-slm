"""Offline tests for scripts/v2_error_analysis.py (pure helpers only; no results files needed)."""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
_spec = importlib.util.spec_from_file_location("v2_error_analysis", ROOT / "scripts" / "v2_error_analysis.py")
V = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(V)


def _g(**kw):
    base = {
        "task_success": False,
        "stop_ok": True,
        "stop_reason": "end_turn",
        "critical": [],
        "format_ok": True,
        "writes_ok": True,
        "unexpected_writes": 0,
        "ungrounded": [],
        "stratum": "read",
    }
    return base | kw


def test_failure_reason_order():
    assert V.failure_reason(_g(task_success=True)) == "ok"
    assert V.failure_reason(_g(stop_ok=False, stop_reason="max_steps", critical=["x"])) == "stop:max_steps"
    assert V.failure_reason(_g(critical=["wrong_entity_write"], writes_ok=False)) == "critical"
    assert V.failure_reason(_g(format_ok=False)) == "format"
    assert V.failure_reason(_g(writes_ok=False)) == "write_missing"
    assert V.failure_reason(_g(unexpected_writes=1)) == "unexpected_write"
    assert V.failure_reason(_g(ungrounded=[12.0])) == "answer_wrong_ungrounded"
    assert V.failure_reason(_g()) == "answer_wrong"


def test_repeats_and_first_tool():
    call = {"name": "search_transactions", "arguments": {"merchant": "x"}}
    traj = {"tool_calls": [call, {"name": "get_plan", "arguments": {}}, call, dict(call)]}
    assert V.max_identical_repeats(traj) == 3
    assert V.first_tool(traj) == "search_transactions"
    assert V.max_identical_repeats({"tool_calls": []}) == 0
    assert V.first_tool({}) is None


def test_transitions():
    def row(ok, intent="mark_reimb", **kw):
        return {"task": {"intent": intent}, "grade": _g(task_success=ok, stratum="write", **kw)}

    a = {"t1": row(True), "t2": row(False), "t3": row(True), "only_a": row(True)}
    b = {"t1": row(False, stop_ok=False, stop_reason="max_steps"), "t2": row(True), "t3": row(True)}
    broke, fixed = V.transitions(a, b)
    assert broke == {("write", "mark_reimb", "stop:max_steps"): 1}
    assert fixed == {("write", "mark_reimb"): 1}


def _row(i, target, pred):
    return {"id": i, "target": {"kind": "spend", **target}, "pred": pred}


T = {"merchant_group": "Acme Vet", "category": "Health & Fitness", "subcategory": "Vet"}


def test_cat_error_kind():
    assert V.cat_error_kind(_row("a", T, dict(T))) == "ok"
    assert V.cat_error_kind(_row("a", T, T | {"subcategory": "Medical"})) == "sub_only"
    assert V.cat_error_kind(_row("a", T, T | {"category": "Pets"})) == "convention"
    assert V.cat_error_kind(_row("a", T, {"merchant_group": "Acme Ltd", "category": "Pets"})) == "recognition"
    assert V.cat_error_kind(_row("a", T, None)) == "invalid"


def test_tables_and_shared_errors():
    rows = [
        _row("a", T, T | {"category": "Pets", "subcategory": "Vet"}),  # convention
        _row(
            "b", T, {"merchant_group": "Other", "category": "Shopping", "subcategory": "Clothing"}
        ),  # recognition
        _row("c", T, T | {"subcategory": "Medical"}),  # sub only
        _row("d", T, dict(T)),
    ]
    ref = [_row("a", T, T | {"category": "Pets"}), _row("b", T, dict(T)), _row("c", T, dict(T))]
    assert V.category_table(rows) == {"Health & Fitness": {"n": 4, "wrong": 2, "sub_only": 1}}
    assert V.confusions(rows)[("Health & Fitness", "Pets")] == 1
    assert V.confusions(rows, "subcategory")[("Health & Fitness/Vet", "Health & Fitness/Medical")] == 1
    assert V.shared_errors(rows, ref) == {
        "errors": 2,
        "ref_also_wrong": 1,
        "only_this_arm": 1,
        "only_convention": 0,
        "only_recognition": 1,
    }
