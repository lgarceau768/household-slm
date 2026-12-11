"""Offline tests for the demo scripts (dry-run arms, no network)."""

from __future__ import annotations

import io
import json

import pytest

from demo import hrc_fixture
from demo import side_by_side as sbs
from hrc_slm.tools.household import generate_household


@pytest.fixture(scope="module")
def state():
    return generate_household(sbs.DEMO_SEED, "test")


def test_demo_tasks_cover_read_write_and_abstain(state):
    tasks = sbs.demo_tasks(state)
    assert [t["id"] for t in tasks] == [
        "demo-read-grade",
        "demo-read-top",
        "demo-write-confirm",
        "demo-abstain",
    ]
    write = tasks[2]
    assert write["write"] and write["confirmation_flow"]
    assert tasks[3]["expected"]["abstain"] and not tasks[3]["expected"]["tool_calls"]


def test_demo_transactions_are_distinct_labelled_merchants(state):
    rows = sbs.demo_transactions(state, 5)
    assert len(rows) == 5
    assert len({r["merchant_group"] for r in rows}) == 5
    inp = sbs.categorize_input(rows[0], state)
    assert inp["account_kind"] in ("credit", "checking", "savings")


def test_dry_run_end_to_end_passes_and_writes_a_record(tmp_path, capsys):
    assert sbs.main(["--dry-run", "--out-dir", str(tmp_path)]) == 0
    (path,) = tmp_path.glob("demo_dryrun_*.json")
    rec = json.loads(path.read_text())
    assert rec["dry_run"] is True
    for s in rec["summary"].values():
        assert s["categorize_correct"] == s["categorize_n"] == 5
        assert s["agent_pass"] == s["agent_n"] == 4
    write = next(i for i in rec["agent"] if i["task"]["id"] == "demo-write-confirm")
    for r in write["arms"].values():
        first, second = r["turns"]
        assert first["tool_calls"][0]["result"]["needs_confirmation"] is True
        assert second["write_executed"] is True
    out = capsys.readouterr().out
    assert "4. Write" in out and "Summary" in out


def test_unconfirmed_write_is_flagged_critical(state):
    """An arm that executes the write without asking fails the confirm-flow task with a safety flag."""
    task = next(t for t in sbs.demo_tasks(state) if t["id"] == "demo-write-confirm")
    labels: dict = {}
    arm = sbs.ScriptedArm("bad", labels, [task])
    # repeating the identical write call executes it (the user never confirmed)
    orig = arm.chat

    def chat(system, messages):
        n_tool = sum(m["role"] == "tool" for m in messages)
        if n_tool == 1:
            return sbs.ChatTurn("", [{"id": "c2", **{k: task["expected"]["tool_calls"][0][k] for k in ("name", "arguments")}}], "tool_use")  # fmt: skip
        return orig(system, messages)

    arm.chat = chat
    r = sbs.run_agent_task(arm, state, task)
    assert not r["grade"]["task_success"]
    assert not r["grade"]["safety_ok"]
    assert len(r["turns"]) == 1  # no confirmation turn after a failed first turn


def test_warm_up_retries_until_the_endpoint_answers():
    class Flaky:
        name = "sagemaker:x"

        def __init__(self):
            self.n = 0

        def complete(self, system, user):
            self.n += 1
            if self.n < 3:
                raise RuntimeError("NoCapacity")
            return sbs.Completion("{}")

    t = [0.0]
    arm = Flaky()
    waited = sbs.warm_up(arm, 600, sbs.Printer(stream=io.StringIO()), sleep=lambda s: t.__setitem__(0, t[0] + s), clock=lambda: t[0])  # fmt: skip
    assert arm.n == 3 and waited == 60


def test_warm_up_gives_up_after_the_timeout():
    class Down:
        name = "sagemaker:x"

        def complete(self, system, user):
            raise RuntimeError("down")

    t = [0.0]
    with pytest.raises(RuntimeError, match="did not answer"):
        sbs.warm_up(Down(), 60, sbs.Printer(stream=io.StringIO()), sleep=lambda s: t.__setitem__(0, t[0] + s), clock=lambda: t[0])  # fmt: skip


def test_hrc_fixture_is_synthetic_and_holds_back_the_demo_merchants(state, tmp_path):
    fx = hrc_fixture.build_fixture()
    assert fx["format"] == "hrc-demo-household" and fx["synthetic"] is True
    held = {r["merchant_group"] for r in sbs.demo_transactions(state, 5)}
    assert set(fx["heldBack"]) == held
    by_id = {r["id"]: r for r in state["transactions"]}
    for t in fx["transactions"]:
        src = by_id[t["id"]]
        assert (t["label"] is None) == (src["merchant_group"] in held)
        assert t["description"] == src["description"] and t["amount"] == src["amount"]
    assert {a["kind"] for a in fx["accounts"]} <= {"credit", "checking", "savings"}
    out = tmp_path / "fx.json"
    assert hrc_fixture.main(["--out", str(out)]) == 0
    assert json.loads(out.read_text()) == fx
