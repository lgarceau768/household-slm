"""Retrain v2 agent fixes: train-only abstain / composite tasks and the grounding filter on teacher data."""

import importlib.util
from pathlib import Path

import pytest

from hrc_slm.tools import questions as q
from hrc_slm.tools.questions import generate_heldout_tasks, run_expected

_spec = importlib.util.spec_from_file_location(
    "mk2", Path(__file__).resolve().parents[1] / "scripts/make_agent_tasks_v2.py"
)
mk2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mk2)


@pytest.fixture(scope="module")
def train_extra():
    return mk2.generate({"abstain": 24, "composite": 9}, "train", seed=0)


def test_train_lists_disjoint_from_heldout_lists():
    assert not set(q.TRAIN_OUT_OF_SCOPE) & set(q.OUT_OF_SCOPE)
    assert not set(q.TRAIN_FAKE_MERCHANTS) & set(q.FAKE_MERCHANTS)
    assert not set(q.TRAIN_FAKE_LINES) & set(q.FAKE_LINES)


def test_train_abstain_and_composite_tasks(train_extra):
    ab = [t for t in train_extra if t["task_type"] == "abstain"]
    co = [t for t in train_extra if t["task_type"] == "composite"]
    assert len(ab) == 24 and len(co) == 9
    assert {t["meta"]["abstain_type"] for t in ab} == set(q.ABSTAIN_BUILDERS)
    assert {t["meta"]["composite_type"] for t in co} == set(q.COMPOSITE_BUILDERS)
    for t in ab:
        assert t["expected"]["abstain"] and not t["write"] and not t["confirmation_flow"]
    assert all(t["split"] == "train" for t in train_extra)


def test_train_questions_never_reuse_heldout_wordings(train_extra):
    held = generate_heldout_tasks(300, seed=0)
    held_q = {t["question"] for t in held if t["task_type"] != "paraphrase"}
    assert not {t["question"] for t in train_extra} & held_q
    assert not any(t["question"].startswith("Two things. First:") for t in train_extra)


def _traj(task, answer):
    _, results = run_expected(task)
    calls = [{**c, "result": r} for c, r in zip(task["expected"]["tool_calls"], results, strict=True)]
    return {"tool_calls": calls, "final_answer": answer, "stop_reason": "end_turn", "steps": len(calls) + 1}


def test_filter_drops_ungrounded_figures():
    task = mk2.generate({"cat_spend": 1}, "train", seed=3)[0]
    good = _traj(task, f"You spent ${task['expected']['answer_value']:,.2f}.")
    bad = _traj(
        task, f"You spent ${task['expected']['answer_value']:,.2f}, up from $98,765.43 the month before."
    )
    rows = [{"task_id": task["id"], **good}, {"task_id": task["id"], **bad}, {"task_id": "nope", **good}]
    kept, why = mk2.filter_trajectories(rows, {task["id"]: task})
    assert len(kept) == 1 and why == {"ungrounded_figure": 1, "unknown_task": 1}
