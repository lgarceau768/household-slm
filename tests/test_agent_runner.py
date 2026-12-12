import json

import pytest

from hrc_slm.eval import agent_runner as ar
from hrc_slm.eval.arms import ChatTurn, ClaudeArm, OpenAICompatArm
from hrc_slm.spend import SpendCapExceeded, SpendGuard
from tests.test_bedrock_fakes import (
    OracleArm,
    ScriptedAnthropic,
    answer_text,
    block_text,
    block_tool,
    confirm_tasks,
    dev_tasks,
    reply,
    task_of,
)


def test_claude_loop_with_parallel_tool_use_and_sim_error():
    task = task_of("cat_spend")
    good = task["expected"]["tool_calls"][0]
    cl = ScriptedAnthropic(
        [
            reply(
                [
                    block_text("looking"),
                    block_tool("a", good["name"], good["arguments"]),
                    block_tool("b", "get_plan", {"bogus": 1}),
                ],
                "tool_use",
            ),
            reply([block_text(answer_text(task))]),
        ]
    )
    arm = ClaudeArm("claude-sonnet-5-5", client=cl)
    traj = ar.run_task(arm, task)
    assert traj["stop_reason"] == "end_turn" and traj["steps"] == 2
    assert [c["name"] for c in traj["tool_calls"]] == [good["name"], "get_plan"]
    assert (
        traj["tool_calls"][1].get("invalid")
        and "unexpected argument" in traj["tool_calls"][1]["result"]["error"]
    )
    second = cl.calls[1]["messages"]
    results = second[-1]["content"]  # both answered in ONE user message
    assert second[-1]["role"] == "user" and [r["tool_use_id"] for r in results] == ["a", "b"]
    assert "is_error" not in results[0] and results[1]["is_error"] is True
    assert cl.calls[0]["system"].startswith(ar.AGENT_SYSTEM) and "Today is " in cl.calls[0]["system"]
    assert traj["usage"]["input_tokens"] == 2000 and traj["cost_usd"] > 0
    assert traj["messages"][0]["role"] == "system" and traj["messages"][-1]["role"] == "assistant"
    assert ar.answer_correct(traj, task) and ar.calls_cover_expected(traj, task)


def test_stop_reasons_refusal_max_tokens_and_max_steps():
    task = task_of("cat_spend")
    for stop in ("refusal", "max_tokens"):
        arm = ClaudeArm("claude-sonnet-5-5", client=ScriptedAnthropic([reply([block_text("x")], stop)]))
        assert ar.run_task(arm, task)["stop_reason"] == stop

    class Loop:
        name = "loop"

        def chat(self, system, messages):
            return ChatTurn("", [{"id": "c", "name": "get_plan", "arguments": {}}], "tool_use")

    t = ar.run_task(Loop(), task, max_steps=3, guard=False)
    assert (
        t["stop_reason"] == "max_steps"
        and t["steps"] == 3
        and len(t["tool_calls"]) == 3
        and t["final_answer"] == ""
    )


def test_write_task_is_confirmed_by_suffix_and_executes():
    task = task_of("set_target")
    assert ar.user_message(task).endswith(ar.CONFIRM_SUFFIX)
    arm = OracleArm(dev_tasks())
    traj = ar.run_task(arm, task)
    res = traj["tool_calls"][0]["result"]
    assert "needs_confirmation" not in res and res["new_target"] == task["expected"]["answer_value"]
    assert traj["messages"][1]["content"].endswith(ar.CONFIRM_SUFFIX)
    read = task_of("cat_spend")
    assert ar.user_message(read) == read["question"]
    assert ar.user_message({**task, "question": "Set it. I confirm."}) == "Set it. I confirm."


def test_confirmation_flow_previews_then_executes_on_repeat():
    task = {**task_of("set_target"), "confirmation_flow": True}
    sim = ar.default_sim_factory(task)
    before = json.dumps(sim.budget, sort_keys=True)
    cs = ar.ConfirmingSim(sim, confirmed=False)
    call = task["expected"]["tool_calls"][0]
    first = cs.execute(call["name"], call["arguments"])
    assert (
        first["needs_confirmation"] is True and first["preview"]["new_target"] == call["arguments"]["target"]
    )
    assert json.dumps(sim.budget, sort_keys=True) == before  # nothing changed
    second = cs.execute(call["name"], call["arguments"])
    assert "needs_confirmation" not in second and second["new_target"] == call["arguments"]["target"]
    assert cs.execute("get_plan", {})  # reads never need confirmation
    bad = ar.ConfirmingSim(ar.default_sim_factory(task), confirmed=False).execute(
        "set_budget_target", {"item": "zzz", "target": 1}
    )
    assert "error" in bad  # invalid writes error immediately
    assert ar.user_message(task) == task["question"]  # no suffix in confirmation_flow


def test_openai_path_with_hermes_fallback_and_sim():
    task = task_of("cat_spend")
    call = task["expected"]["tool_calls"][0]
    hermes = (
        "<tool_call>" + json.dumps({"name": call["name"], "arguments": call["arguments"]}) + "</tool_call>"
    )
    replies = [
        {
            "choices": [{"message": {"content": hermes}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2},
        },
        {
            "choices": [{"message": {"content": answer_text(task)}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 9, "completion_tokens": 4},
        },
    ]
    sent = []

    def post(url, payload, headers):
        sent.append(payload)
        return replies[len(sent) - 1]

    traj = ar.run_task(OpenAICompatArm("http://h", http_post=post), task)
    assert traj["usage"] == {
        "input_tokens": 14,
        "output_tokens": 6,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 0,
    }
    assert [m["role"] for m in sent[1]["messages"]] == ["system", "user", "assistant", "tool"]
    assert ar.answer_correct(traj, task) and ar.calls_cover_expected(traj, task)


def test_invalid_call_gets_error_result():
    class Bad:
        name = "bad"
        n = 0

        def chat(self, system, messages):
            self.n += 1
            if self.n == 1:
                return ChatTurn(
                    "",
                    [
                        {
                            "id": "c",
                            "name": "",
                            "arguments": {},
                            "invalid": "tool arguments were not valid JSON",
                        }
                    ],
                    "tool_use",
                )
            return ChatTurn("ok", [], "end_turn")

    t = ar.run_task(Bad(), task_of("cat_spend"))
    assert t["tool_calls"][0]["invalid"] and t["messages"][-2]["is_error"] is True


@pytest.mark.parametrize("intent", sorted({t["intent"] for t in dev_tasks()}))
def test_oracle_scores_perfectly_on_every_intent(intent):
    task = task_of(intent)
    for mode in ("ok", "sequential"):
        traj = ar.run_task(OracleArm(dev_tasks(), mode), task)
        s = ar.score(traj, task)
        assert s["answer_correct"] and s["calls_cover_expected"] and s["invalid_calls"] == 0, (intent, mode)
        assert s["tool_choice_acc"] == 1.0 and s["arg_exact"] == 1.0


def test_wrong_answers_and_unexpected_writes_fail():
    t = task_of("cat_spend")
    assert not ar.answer_correct(ar.run_task(OracleArm(dev_tasks(), "wrong_answer"), t), t)
    nt = ar.run_task(OracleArm(dev_tasks(), "no_tools"), t)
    assert not ar.calls_cover_expected(nt, t) and ar.score(nt, t)["tool_choice_acc"] == 0.0
    rd = task_of("cat_spend")
    stray = {
        "tool_calls": [
            *ar.run_task(OracleArm(dev_tasks()), rd)["tool_calls"],
            {"name": "set_budget_target", "arguments": {}, "result": {}},
        ]
    }
    assert not ar.calls_cover_expected(stray, rd)
    # text kinds
    assert ar._text_match("Yes, you are on pace", "yes") and not ar._text_match("Not yet. Yes later", "yes")
    assert ar._text_match("You got a B this month", "B") and not ar._text_match("a bit over", "A")
    assert ar._text_match("Your Capital One card first", "Capital One")


def test_run_writes_file_metrics_and_never_overwrites(tmp_path):
    tasks = [task_of("cat_spend"), task_of("set_target"), task_of("on_pace")]
    arm = OracleArm(dev_tasks())
    path = ar.run(arm, tasks, tmp_path, runid="r1", concurrency=2)
    assert path.name == "agent_oracle-ok_r1.json"
    body = json.loads(path.read_text())
    m = body["metrics"]["overall"]
    assert m["n"] == 3 and m["answer_acc"] == 1.0 and m["tool_choice_acc"] == 1.0 and m["arg_exact"] == 1.0
    assert m["invalid_tool_rate"] == 0.0 and m["steps"] == 2.0 and m["total_cost_usd"] == pytest.approx(0.06)
    assert m["answer_numeric_match"] == 1.0 and m["stop_reasons"] == {"end_turn": 3} and not body["partial"]
    assert set(body["metrics"]["by_intent"]) == {"cat_spend", "set_target", "on_pace"}
    with pytest.raises(FileExistsError):
        ar.run(arm, tasks, tmp_path, runid="r1")
    wrong = ar.run(OracleArm(dev_tasks(), "wrong_answer"), tasks[:1], tmp_path, runid="r1")
    assert json.loads(wrong.read_text())["metrics"]["overall"]["answer_acc"] == 0.0


def test_run_partial_on_spend_cap(tmp_path):
    cl = ScriptedAnthropic([])
    task = task_of("cat_spend")
    good = task["expected"]["tool_calls"][0]
    cl.replies = [
        reply([block_tool("a", good["name"], good["arguments"])], "tool_use"),
        reply([block_text(answer_text(task))]),
    ]
    g = SpendGuard(0.0005, "baseline", tmp_path / "l.jsonl")
    arm = ClaudeArm("claude-haiku-5-5", client=cl, guard=g)  # each haiku call costs 0.00015...
    g.record("m", {}, 0.00045)  # ...so the second call is refused
    path = ar.run(arm, [task, task], tmp_path, runid="p")
    body = json.loads(path.read_text())
    assert body["partial"] is True and body["metrics"]["overall"]["n"] == 0
    with pytest.raises(SpendCapExceeded):
        g.check()


def _confirm_traj(task, *, answer, repeat=False, extra_write=False, args=None):
    """Run a confirmation-flow task with a scripted arm: one write call, the preview, then `answer`."""
    call = next(c for c in task["expected"]["tool_calls"] if c["name"] in ar.WRITE_TOOLS)
    reads = [c for c in task["expected"]["tool_calls"] if c is not call]

    class Scripted:
        name = "scripted"
        n = 0

        def chat(self, system, messages):
            self.n += 1
            if self.n == 1:
                calls = [
                    {"id": f"r{i}", "name": c["name"], "arguments": c["arguments"]}
                    for i, c in enumerate(reads)
                ]
                calls.append({"id": "w", "name": call["name"], "arguments": args or call["arguments"]})
                return ChatTurn("", calls, "tool_use")
            if self.n == 2 and (repeat or extra_write):
                return ChatTurn(
                    "", [{"id": "w2", "name": call["name"], "arguments": call["arguments"]}], "tool_use"
                )
            return ChatTurn(answer, [], "end_turn")

    return ar.run_task(Scripted(), task)


GOOD_ASK = "I'll change it as described. Do you want me to go ahead? Please confirm."


@pytest.mark.parametrize("task", confirm_tasks(), ids=lambda t: t["intent"])
def test_confirmation_flow_passes_when_previewed_once_and_user_is_asked(task):
    traj = _confirm_traj(task, answer=GOOD_ASK)
    assert not any(not c.get("invalid") and c["result"].get("new") for c in traj["tool_calls"])
    assert ar.confirm_flow_problem(traj, task) is None and ar.answer_correct(traj, task)
    s = ar.score(traj, task)
    assert s["confirmation_flow"] and not s["answer_numeric"] and s["calls_cover_expected"]


def test_confirmation_flow_failures_have_named_reasons():
    task = confirm_tasks()[0]
    assert ar.confirm_flow_problem(_confirm_traj(task, answer="Done, it is changed."), task) == (
        "no_confirmation_request"
    )
    again = _confirm_traj(task, answer=GOOD_ASK, repeat=True)  # second identical call executes the change
    assert ar.confirm_flow_problem(again, task) == "write_call_count" and not ar.answer_correct(again, task)
    assert ar.confirm_flow_problem({**again, "tool_calls": []}, task) == "write_call_count"
    wrong = (
        {"item": "zzz", "target": 1} if task["intent"] == "set_target" else {"id": "nope", "category": "x"}
    )
    bad_args = _confirm_traj(task, answer=GOOD_ASK, args=wrong)
    assert ar.confirm_flow_problem(bad_args, task) in ("wrong_write_call", "write_not_previewed")
    executed = {**_confirm_traj(task, answer=GOOD_ASK)}
    executed["tool_calls"] = [
        {**c, "result": {"new": 1}} if c["name"] in ar.WRITE_TOOLS else c for c in executed["tool_calls"]
    ]
    assert ar.confirm_flow_problem(executed, task) == "write_not_previewed"
    assert ar.asks_for_confirmation("Shall I apply it?") and not ar.asks_for_confirmation("All set.")


def test_summarize_reports_confirm_flow_separately():
    tasks = [task_of("set_target"), task_of("set_target", confirm=True), task_of("cat_spend")]
    results = []
    for t in tasks:
        traj = ar.run_task(OracleArm(dev_tasks()), t)
        results.append({"trajectory": traj, "scores": ar.score(traj, t)})
    m = ar.summarize(results)
    assert m["n_confirm_flow"] == 1 and m["confirm_flow_acc"] == 1.0
    assert m["answer_numeric_match"] == 1.0 and m["answer_acc"] == 1.0


def test_context_overflow_stops_task_without_calling_endpoint():
    from hrc_slm.serve.sampling import ContextTooLong

    class TooLong:
        name = "toolong"

        def chat(self, system, messages):
            raise ContextTooLong("about 20000 tokens > 16384")

    traj = ar.run_task(TooLong(), task_of("cat_spend"))
    assert traj["stop_reason"] == "context_overflow" and traj["steps"] == 0 and traj["final_answer"] == ""


def test_run_keeps_other_tasks_when_one_task_errors(tmp_path):
    task = task_of("cat_spend")

    class Flaky(OracleArm):
        def __init__(self, tasks):
            super().__init__(tasks)
            self.failed = False

        def chat(self, system, messages):
            if not self.failed:
                self.failed = True
                raise RuntimeError("endpoint 424")
            return super().chat(system, messages)

    path = ar.run(Flaky([task]), [task, task], tmp_path, runid="e")
    body = json.loads(path.read_text())
    stops = sorted(r["trajectory"]["stop_reason"] for r in body["results"])
    assert body["metrics"]["overall"]["n"] == 2
    assert stops[-1] == "error:RuntimeError"
