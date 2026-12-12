"""Step guard (decision-log 35): repeated identical read calls are not re-executed, and the loop ends with an
answer turn instead of max_steps. Offline, scripted arms only."""

import copy
import importlib.util
from pathlib import Path

from hrc_slm.eval import agent_grade
from hrc_slm.eval import agent_runner as ar
from hrc_slm.eval.arms import ChatTurn, ClaudeArm
from tests.test_bedrock_fakes import ScriptedAnthropic, block_text, block_tool, reply, task_of

PLAN = {"id": "p", "name": "get_plan", "arguments": {}}


class Scripted:
    """Neutral arm: plays turns in order and records (a deep copy of) the messages each call received."""

    name = "scripted"

    def __init__(self, turns):
        self.turns, self.seen = list(turns), []

    def chat(self, system, messages):
        self.seen.append(copy.deepcopy(messages))
        t = self.turns.pop(0)
        return t(messages) if callable(t) else t


def call(name="get_plan", args=None, id="c"):
    return ChatTurn("", [{"id": id, "name": name, "arguments": args or {}}], "tool_use")


class CountingSim:
    def __init__(self, task):
        self.inner = ar.default_sim_factory(task)
        self.state, self.calls = self.inner.state, []

    def execute(self, name, arguments):
        self.calls.append(name)
        return self.inner.execute(name, arguments)


def counting_factory():
    made = []

    def factory(task):
        made.append(CountingSim(task))
        return made[-1]

    return factory, made


def test_no_repeat_sends_byte_identical_messages():
    task = task_of("cat_spend")
    script = [call(id="a"), call("get_budget_report", id="b"), ChatTurn("done", [], "end_turn")]
    on, off = Scripted(script), Scripted(script)
    t_on, t_off = ar.run_task(on, task), ar.run_task(off, task, guard=False)
    assert on.seen == off.seen and t_on["messages"] == t_off["messages"]
    assert t_on["guard"] == {"repeats_blocked": 0, "final_turn": False, "dropped_calls": 0}
    assert "guard" not in t_off and t_on["stop_reason"] == "end_turn"


def test_repeated_read_call_is_not_executed_again():
    task = task_of("cat_spend")
    factory, made = counting_factory()
    arm = Scripted([call(id="a"), call(id="b"), ChatTurn("answer", [], "end_turn")])
    t = ar.run_task(arm, task, factory)
    assert made[0].calls == ["get_plan"]  # executed once
    second = t["tool_calls"][1]
    assert second["guarded"] and second["result"]["message"] == ar.GUARD_REPEAT_MESSAGE
    assert "invalid" not in second and t["guard"]["repeats_blocked"] == 1
    assert t["final_answer"] == "answer" and t["stop_reason"] == "end_turn"


def test_different_arguments_are_not_a_repeat():
    task = task_of("cat_spend")
    factory, made = counting_factory()
    a = {"start": "2026-10-01"}
    b = {"start": "2026-09-01"}
    arm = Scripted(
        [call("search_transactions", a), call("search_transactions", b), ChatTurn("x", [], "end_turn")]
    )
    t = ar.run_task(arm, task, factory)
    assert made[0].calls == ["search_transactions"] * 2 and t["guard"]["repeats_blocked"] == 0


def test_two_repeats_force_a_final_answer_turn():
    task = task_of("cat_spend")

    def loop_or_answer(messages):
        if messages[-1] == {"role": "user", "content": ar.GUARD_FINAL_MESSAGE}:
            return ChatTurn("I couldn't find that.", [], "end_turn")
        return call()

    arm = Scripted([loop_or_answer] * 8)
    t = ar.run_task(arm, task)
    assert t["steps"] == 4 and t["stop_reason"] == "end_turn"  # call, repeat, repeat, final turn
    assert t["final_answer"] == "I couldn't find that."
    assert t["guard"] == {"repeats_blocked": 2, "final_turn": True, "dropped_calls": 0}
    assert agent_grade.efficiency(t)["stop_ok"]


def test_last_step_is_an_answer_turn_and_its_tool_calls_are_dropped():
    task = task_of("cat_spend")
    factory, made = counting_factory()
    searches = [call("search_transactions", {"start": f"2026-0{i}-01"}, id=str(i)) for i in range(1, 3)]
    arm = Scripted([*searches, ChatTurn("partial answer", [PLAN], "tool_use")])
    t = ar.run_task(arm, task, factory, max_steps=3)
    assert arm.seen[2][-1] == {"role": "user", "content": ar.GUARD_FINAL_MESSAGE}
    assert made[0].calls == ["search_transactions"] * 2  # get_plan in the final turn never ran
    assert t["stop_reason"] == "guard_answer" and t["final_answer"] == "partial answer"
    assert t["guard"]["dropped_calls"] == 1 and t["guard"]["final_turn"]

    arm = Scripted([*searches, ChatTurn("", [PLAN], "tool_use")])  # no text: still a max_steps failure
    t = ar.run_task(arm, task, max_steps=3)
    assert t["stop_reason"] == "max_steps" and t["final_answer"] == ""


def test_write_tools_are_never_guarded():
    task = task_of("set_target")
    write = next(c for c in task["expected"]["tool_calls"] if c["name"] in ar.WRITE_TOOLS)
    factory, made = counting_factory()
    arm = Scripted([call(write["name"], write["arguments"], id=str(i)) for i in range(2)] + [ChatTurn("ok")])
    t = ar.run_task(arm, task, factory)
    assert made[0].calls == [write["name"]] * 2
    assert not any(c.get("guarded") for c in t["tool_calls"]) and t["guard"]["repeats_blocked"] == 0


def test_claude_arm_goes_through_the_same_guard():
    task = task_of("cat_spend")
    loop = reply([block_tool("a", "get_plan", {})], "tool_use")
    cl = ScriptedAnthropic([loop, loop, loop, reply([block_text("Here is what I found.")])])
    t = ar.run_task(ClaudeArm("claude-sonnet-5-5", client=cl), task)
    assert t["steps"] == 4 and t["final_answer"] == "Here is what I found."
    last = cl.calls[-1]["messages"]
    assert last[-1] == {"role": "user", "content": ar.GUARD_FINAL_MESSAGE}
    assert last[-2]["role"] == "user" and last[-2]["content"][0]["type"] == "tool_result"


def _check_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "step_guard_check.py"
    spec = importlib.util.spec_from_file_location("step_guard_check", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_offline_check_flags_repeats_and_last_step():
    check = _check_module().check
    c = lambda name, args: {"name": name, "arguments": args, "result": {}}
    plain = {"tool_calls": [c("get_plan", {}), c("search_transactions", {"q": 1})], "steps": 3}
    assert check(plain, 8) == {"repeat": False, "last_step": False, "changed": False}
    rep = {"tool_calls": [c("get_plan", {}), c("get_plan", {})], "steps": 3}
    assert check(rep, 8)["repeat"] and check(rep, 8)["changed"]
    w = min(ar.WRITE_TOOLS)
    writes = {"tool_calls": [c(w, {"x": 1}), c(w, {"x": 1})], "steps": 8}
    assert check(writes, 8) == {"repeat": False, "last_step": True, "changed": True}
