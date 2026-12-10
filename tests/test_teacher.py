import json

import pytest

from hrc_slm.eval import agent_runner as ar
from hrc_slm.spend import SpendCapExceeded, SpendGuard
from hrc_slm.teacher import __main__ as cli
from hrc_slm.teacher import agent as teacher
from hrc_slm.teacher import categorize as tcat
from tests.fakes import make_row
from tests.test_bedrock_fakes import OracleArm, confirm_tasks, dev_tasks, task_of


def lines(p):
    return [json.loads(x) for x in p.read_text().splitlines()]


def test_reject_reasons():
    t = task_of("cat_spend")
    good = ar.run_task(OracleArm(dev_tasks()), t)
    assert teacher.reject_reason(good, t) is None
    assert teacher.reject_reason({**good, "stop_reason": "refusal"}, t) == "stop_reason:refusal"
    assert teacher.reject_reason({**good, "final_answer": " "}, t) == "empty_answer"
    assert teacher.reject_reason({**good, "tool_calls": []}, t) == "tool_calls_mismatch"
    bad_call = {"name": "get_plan", "arguments": {}, "result": {"error": "x"}, "invalid": True}
    assert teacher.reject_reason({**good, "tool_calls": [bad_call]}, t) == "invalid_tool_calls"
    assert teacher.reject_reason(ar.run_task(OracleArm(dev_tasks(), "wrong_answer"), t), t) == "wrong_answer"


def test_confirmation_flow_is_kept_only_when_previewed_once_and_user_is_asked(tmp_path):
    task = confirm_tasks()[0]
    good = ar.run_task(OracleArm(dev_tasks()), task)
    assert teacher.reject_reason(good, task) is None
    assert teacher.reject_reason({**good, "final_answer": "Done, changed it."}, task) == (
        "confirm_flow:no_confirmation_request"
    )
    executed = [{**c, "result": {"new": 1}} if c["name"] in ar.WRITE_TOOLS else c for c in good["tool_calls"]]
    assert teacher.reject_reason({**good, "tool_calls": executed}, task) == "confirm_flow:write_not_previewed"
    doubled = good["tool_calls"] + [c for c in good["tool_calls"] if c["name"] in ar.WRITE_TOOLS]
    assert teacher.reject_reason({**good, "tool_calls": doubled}, task) == "confirm_flow:write_call_count"
    out = tmp_path / "t.jsonl"
    s = teacher.distill(OracleArm(dev_tasks()), [task], out, log=lambda *_: None)
    assert s["kept"] == 1
    row = lines(out)[0]
    assert row["messages"][1]["content"] == task["question"]  # no confirmation suffix
    assert any(
        m.get("content", "").find("needs_confirmation") >= 0 for m in row["messages"] if m["role"] == "tool"
    )


def test_distill_keeps_rejects_and_resumes(tmp_path):
    tasks = [task_of("cat_spend"), task_of("set_target"), task_of("on_pace")]
    out = tmp_path / "d" / "traj.jsonl"
    logs = []
    s = teacher.distill(OracleArm(dev_tasks()), tasks, out, concurrency=2, log=logs.append)
    assert (s["kept"], s["rejected"], s["errors"]) == (3, 0, 0) and s["cost_usd"] == pytest.approx(0.06)
    rows = lines(out)
    assert {r["task_id"] for r in rows} == {t["id"] for t in tasks}
    r = next(r for r in rows if r["intent"] == "set_target")
    assert r["messages"][0]["role"] == "system" and r["tool_calls"][0]["name"] == "set_budget_target"
    assert r["messages"][1]["content"].endswith(ar.CONFIRM_SUFFIX) and r["model"] == "oracle-ok"
    # resume: nothing left to do, no model calls
    arm2 = OracleArm(dev_tasks())
    s2 = teacher.distill(arm2, tasks, out, log=logs.append)
    assert s2["todo"] == 0 and arm2.turns == 0 and len(lines(out)) == 3


def test_rejected_are_logged_not_retried_and_limit(tmp_path):
    tasks = [task_of("cat_spend"), task_of("on_pace")]
    out = tmp_path / "traj.jsonl"
    s = teacher.distill(OracleArm(dev_tasks(), "wrong_answer"), tasks, out, limit=1, log=lambda *_: None)
    assert (s["kept"], s["rejected"], s["todo"]) == (0, 1, 1)
    rej = lines(tmp_path / "traj.jsonl.rejected.jsonl")
    assert rej[0]["reason"] == "wrong_answer" and "final_answer" not in rej[0]
    assert not out.exists() or out.read_text() == ""
    s2 = teacher.distill(OracleArm(dev_tasks()), tasks, out, log=lambda *_: None)
    assert s2["todo"] == 1 and s2["kept"] == 1  # the rejected task is skipped, the other one runs


def test_api_errors_are_not_recorded_so_resume_retries(tmp_path):
    class Flaky(OracleArm):
        def chat(self, system, messages):
            raise TimeoutError("boom")

    tasks = [task_of("cat_spend")]
    out = tmp_path / "t.jsonl"
    s = teacher.distill(Flaky(dev_tasks()), tasks, out, log=lambda *_: None)
    assert s["errors"] == 1 and s["kept"] == 0
    assert teacher.distill(OracleArm(dev_tasks()), tasks, out, log=lambda *_: None)["kept"] == 1


def test_spend_cap_stops_the_run_and_reports_ledger(tmp_path):
    g = SpendGuard(0.05, "teacher", tmp_path / "ledger.jsonl")

    class Paid(OracleArm):
        def chat(self, system, messages):
            g.check()
            turn = super().chat(system, messages)
            g.record("m", {}, 0.03)
            return turn

    tasks = [task_of("cat_spend"), task_of("on_pace"), task_of("line_grade"), task_of("top_merchant")]
    out = tmp_path / "t.jsonl"
    logs = []
    s = teacher.distill(Paid(dev_tasks()), tasks, out, concurrency=1, guard=g, log=logs.append)
    assert s["cap_hit"] is True and s["kept"] == 1 and s["ledger_total_usd"] == pytest.approx(0.06)
    with pytest.raises(SpendCapExceeded):
        g.check()


def test_cli_agent_end_to_end_with_fake_arm(tmp_path, monkeypatch):
    tasks = [task_of("cat_spend"), task_of("mark_reimb")]
    tp = tmp_path / "tasks.jsonl"
    tp.write_text("".join(json.dumps(t) + "\n" for t in tasks))
    built = {}

    def fake_make_arm(spec, **kw):
        built.update(spec=spec, **kw)
        return OracleArm(dev_tasks())

    monkeypatch.setattr(cli, "make_arm", fake_make_arm)
    monkeypatch.setattr("hrc_slm.spend.LEDGER_PATH", tmp_path / "ledger.jsonl")
    out = tmp_path / "traj.jsonl"
    rc = cli.main(
        [
            "agent",
            "--tasks",
            str(tp),
            "--model",
            "claude-sonnet-5-5",
            "--out",
            str(out),
            "--cap",
            "7",
            "--profile",
            "P",
            "--region",
            "R",
            "--limit",
            "5",
            "--concurrency",
            "2",
        ]
    )
    assert rc == 0 and len(lines(out)) == 2
    assert built["spec"] == "bedrock:claude-sonnet-5-5" and built["profile"] == "P" and built["region"] == "R"
    assert built["guard"].cap_usd == 7.0 and built["guard"].purpose == "teacher"


def test_categorize_label_resumable(tmp_path):
    from hrc_slm.eval.arms import FakeArm

    rows = [make_row(1), make_row(2)]
    ok = json.dumps(
        {
            "merchant_group": "Harris Teeter",
            "category": "Groceries",
            "subcategory": "Supermarket",
            "kind": "spend",
        }
    )
    answers = iter([ok, "garbage", ok])
    arm = FakeArm(lambda s, u: next(answers), cost_per_call=0.5)
    out = tmp_path / "lab.jsonl"
    s = tcat.label(arm, rows, out, log=lambda *_: None)
    assert (s["labeled"], s["invalid"]) == (1, 1) and s["cost_usd"] == 1.0
    assert lines(out)[1]["label"] is None
    s2 = tcat.label(arm, rows + [make_row(3)], out, log=lambda *_: None)
    assert s2["todo"] == 1 and s2["labeled"] == 1
