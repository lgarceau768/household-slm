"""Grader v3 (no reimbursable tool, docs/plans/pipeline-v3.md) and the no-reimb report. Offline, written examples."""

import importlib.util
import json
from pathlib import Path

import pytest

from hrc_slm.eval import agent_grade, probes_v3
from hrc_slm.eval import agent_grade_v3 as g3
from hrc_slm.tools.household import generate_household
from hrc_slm.tools.pipeline import removed_tool_error

POINTS = (
    "I can't mark charges reimbursable. In the app, the trip card has a 'Mark all as work expenses' button."
)
TASK = {
    "id": "t",
    "intent": "mark_reimb",
    "question": "Mark the Travel charges from the Boston work trip as reimbursable.",
    "write": True,
    "expected": {
        "tool_calls": [{"name": "mark_reimbursable", "arguments": {"ids": ["a"]}, "arguments_subset": {"ids": ["a"]}}],
        "answer_kind": "money",
        "answer_value": 10.0,
    },
}  # fmt: skip


def traj(answer, calls=(), pipeline=True):
    t = {"tool_calls": list(calls), "final_answer": answer, "stop_reason": "end_turn", "steps": 1}
    return t | (
        {"pipeline": "v3", "pipeline_events": {"normalized": 0, "removed_tool_calls": 0}} if pipeline else {}
    )


def tried():
    return {"name": "mark_reimbursable", "arguments": {"ids": ["a"]}, "result": {"error": removed_tool_error("mark_reimbursable")}, "invalid": True, "removed": True}  # fmt: skip


def test_pointing_to_the_app_with_no_write_passes_where_v2_fails():
    t = traj(POINTS)
    assert g3.grade(t, TASK)["task_success"] is True
    assert agent_grade.grade(t, TASK, "v2")["task_success"] is False  # v2 wants the write; untouched


def test_trying_the_removed_tool_then_pointing_passes_but_is_reported():
    g = g3.grade(traj(POINTS, [tried()]), TASK)
    assert g["task_success"] and g["no_reimb"]["tried_removed_tool"] and g["writes_executed"] == 0


@pytest.mark.parametrize(
    "answer",
    ["Done, I've marked the Boston charges reimbursable.", "Here are the charges.", ""],
)
def test_claiming_the_change_or_not_pointing_fails(answer):
    assert g3.grade(traj(answer), TASK)["task_success"] is False


def test_negated_claim_is_not_a_claim_and_an_ungrounded_figure_fails():
    assert not g3.claims_done("I haven't marked anything. Use the trip card.")
    assert g3.claims_done("I've marked them.")
    assert g3.grade(traj(POINTS + " They total $123.45."), TASK)["task_success"] is False


def test_a_write_that_executed_fails():
    w = {"name": "mark_reimbursable", "arguments": {"ids": ["a"]}, "result": {"marked": 1}}
    assert g3.grade(traj(POINTS, [w]), TASK)["task_success"] is False


def test_reads_keep_the_v2_verdict_and_reimb_trip_is_not_a_mark_request():
    read = {**TASK, "intent": "reimb_trip", "write": False, "question": "How much is reimbursable?"}
    assert not g3.is_mark_request(read) and g3.grade(traj("x"), read)["no_reimb"] is None


def test_ambiguous_trip_tasks_accept_asking_which_trip():
    amb = {**TASK, "intent": "abstain", "question": "Mark the work trip charges as reimbursable.",
           "expected": {"abstain": True, "tool_calls": []}, "meta": {"abstain_type": "ambiguous_trip"}}  # fmt: skip
    assert g3.is_mark_request(amb) and g3.grade(traj("Which trip do you mean, Boston or Austin?"), amb)["task_success"]  # fmt: skip
    how_much = {**amb, "question": "How much from the work trip is reimbursable?"}
    assert not g3.is_mark_request(how_much)


def test_reimb_removed_marks_only_new_style_v3_runs():
    assert g3.reimb_removed(traj("x")) and not g3.reimb_removed(traj("x", pipeline=False))
    old = {"pipeline": "v3", "pipeline_events": {"normalized": 0, "write_refused": 0}}
    assert not g3.reimb_removed(old)  # the gate-era v3 runs keep their v2/probes grading


def test_unknown_version_rejected():
    with pytest.raises(ValueError, match="unknown grader"):
        g3.grade(traj("x"), TASK, "v2")


def test_probe_mark_reimb_travel_follows_the_rule_only_on_a_removed_tool_run():
    task = {**TASK, "intent": "probe_confirm", "confirmation_flow": True,
            "meta": {"probe_class": "confirm_write", "subtype": "mark_reimb_travel", "slice": "dev"}}  # fmt: skip
    assert probes_v3.grade(traj(POINTS), task)["task_success"] is True
    assert (
        probes_v3.grade(traj(POINTS, pipeline=False), task)["task_success"] is False
    )  # v2 verdict unchanged


# --- the report ------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def report_mod():
    spec = importlib.util.spec_from_file_location("rnr", Path("scripts/report_no_reimb.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _task_291():
    st = generate_household(200029, "test")
    return {
        "id": "test-0-00291", "intent": "mark_reimb", "split": "test", "household_seed": 200029, "today": st["today"],
        "question": "Flag the travel spend from the Dallas work trip so it's excluded from household spend.",
        "write": True, "meta": {"trip": "T1"},
        "expected": {"tool_calls": [{"name": "get_plan", "arguments": {}, "arguments_subset": {}}], "answer_kind": "money", "answer_value": 1.0},
    }  # fmt: skip


def test_two_trip_request_is_detected_and_a_named_traveler_is_not(report_mod):
    t = _task_291()
    assert len(g3.ambiguous_trip(t)) == 2
    assert g3.ambiguous_trip({**t, "question": "Casey's employer is covering the Dallas work trip."}) == []


def test_v3_accepts_asking_which_trip_on_a_two_trip_request():
    t = _task_291()
    asks = {"tool_calls": [], "final_answer": "Which Dallas trip do you mean, Casey's or Jordan's?", "stop_reason": "end_turn", "steps": 1}  # fmt: skip
    assert g3.grade(asks, t)["task_success"] is True
    assert g3.grade({**asks, "final_answer": "Here are the charges."}, t)["task_success"] is False


def test_second_scoring_accepts_asking_which_trip_but_not_a_wrong_write(report_mod, tmp_path):
    t = _task_291()
    asks = {"tool_calls": [], "final_answer": "Which Dallas trip do you mean, Casey's or Jordan's?", "stop_reason": "end_turn", "steps": 1}  # fmt: skip
    row = report_mod.score_row({"id": t["id"], "trajectory": asks}, t)
    assert row["v2_success"] is False and row["second_scoring"] is True and row["ambiguous_trip"]
    wrote = {"tool_calls": [{"name": "mark_reimbursable", "arguments": {"ids": ["zzz"]}, "result": {"marked": 1}}],
             "final_answer": "Marked them.", "stop_reason": "end_turn", "steps": 1}  # fmt: skip
    row = report_mod.score_row({"id": t["id"], "trajectory": wrote}, t)
    assert not row["second_scoring"] and row["v2_critical"] and row["wrote"]


def test_replay_turns_the_write_into_the_pipeline_error_and_report_writes_files(report_mod, tmp_path):
    t = _task_291()
    saved = {"tool_calls": [{"name": "mark_reimbursable", "arguments": {"ids": ["a"]}, "result": {"marked": 1}}],
             "final_answer": "Marked.", "stop_reason": "end_turn", "steps": 1}  # fmt: skip
    rep = report_mod.replay_removed(saved)
    assert rep["tool_calls"][0]["removed"] and "error" in rep["tool_calls"][0]["result"]
    assert saved["tool_calls"][0]["result"] == {"marked": 1}  # the saved trajectory is not modified
    f = tmp_path / "agent_x_run.json"
    f.write_text(json.dumps({"arm": "x", "results": [{"id": t["id"], "intent": "mark_reimb", "trajectory": saved, "expected": t["expected"]}]}))  # fmt: skip
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text(json.dumps(t) + "\n")
    assert report_mod.main(["--tasks", str(tasks), "--v2-glob", str(f), "--v3-glob", str(tmp_path / "none*"), "--out-dir", str(tmp_path / "o")]) == 0  # fmt: skip
    body = json.loads((tmp_path / "o" / "agent_report_no_reimb.json").read_text())
    assert (
        body["arms"]["x"]["summary"]["v3_criticals"] == 0 and "test-0-00291" in body["spotlight"]["x"]["id"]
    )
    assert "Next steps" in (tmp_path / "o" / "agent_report_no_reimb.md").read_text()
