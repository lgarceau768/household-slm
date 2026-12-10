"""Shared fakes for the Bedrock / agent-loop tests (no tests here)."""

from __future__ import annotations

from types import SimpleNamespace

from hrc_slm.eval.arms import ChatTurn
from hrc_slm.tools.questions import generate_tasks

_USAGE = {"input_tokens": 1000, "output_tokens": 100}
_cache: dict = {}


def dev_tasks() -> list[dict]:
    if "t" not in _cache:
        _cache["t"] = generate_tasks(60, "dev", seed=1)
    return _cache["t"]


def task_of(intent: str, confirm: bool = False) -> dict:
    """First dev task of the intent; by default one whose write (if any) is explicitly confirmed in the text."""
    return next(t for t in dev_tasks() if t["intent"] == intent and t["confirmation_flow"] == confirm)


def confirm_tasks() -> list[dict]:
    return [t for t in dev_tasks() if t["confirmation_flow"]]


def block_text(text: str):
    return SimpleNamespace(type="text", text=text)


def block_tool(id: str, name: str, input: dict):
    return SimpleNamespace(type="tool_use", id=id, name=name, input=input)


def reply(blocks, stop_reason="end_turn", **usage):
    u = {
        "input_tokens": 1000,
        "output_tokens": 100,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 0,
    }
    u.update(usage)
    return SimpleNamespace(content=blocks, usage=SimpleNamespace(**u), stop_reason=stop_reason)


class ScriptedAnthropic:
    """Mimics client.messages.create, replaying scripted responses and recording every request."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls: list[dict] = []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kw):
        # snapshot: the loop keeps appending to the same list
        self.calls.append({**kw, "messages": [dict(m) for m in kw["messages"]]})
        return self.replies.pop(0)


def answer_text(task: dict) -> str:
    exp = task["expected"]
    v = exp["answer_value"]
    if task.get("confirmation_flow"):
        return "I can make this change. Do you want me to go ahead? Please confirm."
    if task["intent"] == "categorize_txn":
        return "Done, I moved it."
    if exp["answer_kind"] == "money":
        return f"It comes to ${v:,.2f}."
    return f"{v}."


class OracleArm:
    """Chat arm that solves a known task set: expected calls in parallel, then the right answer."""

    def __init__(self, tasks, mode="ok", cost=0.01):
        self.tasks, self.mode, self.cost = tasks, mode, cost
        self.name = f"oracle-{mode}"
        self.turns = 0

    def _task(self, messages):
        q = messages[0]["content"]
        return next(t for t in self.tasks if q.startswith(t["question"]))

    def chat(self, system, messages) -> ChatTurn:
        self.turns += 1
        task = self._task(messages)
        if messages[-1]["role"] == "user":
            if self.mode == "no_tools":
                return ChatTurn("I think it is 42.", [], "end_turn", dict(_USAGE), 0.1, self.cost)
            calls = [
                {"id": f"c{i}", "name": c["name"], "arguments": c["arguments"]}
                for i, c in enumerate(task["expected"]["tool_calls"])
            ]
            if self.mode == "sequential":
                calls = calls[:1]
            return ChatTurn("", calls, "tool_use", dict(_USAGE), 0.1, self.cost)
        done = sum(1 for m in messages if m["role"] == "tool")
        if self.mode == "sequential" and done < len(task["expected"]["tool_calls"]):
            c = task["expected"]["tool_calls"][done]
            call = {"id": f"c{done}", "name": c["name"], "arguments": c["arguments"]}
            return ChatTurn("", [call], "tool_use", dict(_USAGE), 0.1, self.cost)
        text = "It is 999999." if self.mode == "wrong_answer" else answer_text(task)
        return ChatTurn(text, [], "end_turn", dict(_USAGE), 0.1, self.cost)
