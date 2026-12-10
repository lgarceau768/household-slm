"""Agent-task metrics over recorded trajectories (live loop runner comes later).

trajectory: {messages, tool_calls: [{name, arguments}], final_answer}
expected:   {tool_calls: [{name, arguments}], answer_value}
"""

from __future__ import annotations

import re


def tool_choice_acc(traj: dict, expected: dict) -> float:
    exp = [c["name"] for c in expected.get("tool_calls", [])]
    got = [c["name"] for c in traj.get("tool_calls", [])]
    if not exp:
        return 1.0 if not got else 0.0
    return sum(1 for e, g in zip(exp, got) if e == g) / len(exp)


def _canon(v):
    return sorted(v) if isinstance(v, list) and all(isinstance(x, str) for x in v) else v  # id lists are sets


def _args_match(e: dict, got: dict) -> bool:
    """Expected calls from tools/questions carry arguments_subset (what the model must get right)."""
    if "arguments_subset" in e:
        return all(k in got and _canon(got[k]) == _canon(v) for k, v in e["arguments_subset"].items())
    return {k: _canon(v) for k, v in e.get("arguments", {}).items()} == {k: _canon(v) for k, v in got.items()}


def arg_exact(traj: dict, expected: dict) -> float:
    exp = expected.get("tool_calls", [])
    got = traj.get("tool_calls", [])
    if not exp:
        return 1.0 if not got else 0.0
    hits = 0
    for e, g in zip(exp, got):
        if e["name"] == g["name"] and _args_match(e, g.get("arguments") or {}):
            hits += 1
    return hits / len(exp)


_NUM = re.compile(r"-?\$?\s?-?\d[\d,]*(?:\.\d+)?")


def extract_numbers(text: str) -> list[float]:
    out = []
    for m in _NUM.findall(text or ""):
        try:
            out.append(float(m.replace("$", "").replace(",", "").replace(" ", "")))
        except ValueError:
            pass
    return out


def answer_numeric_match(traj: dict, expected: dict) -> bool:
    """True if any number in the final answer is within max($1, 1%) of answer_value."""
    want = expected.get("answer_value")
    if want is None:
        return False
    tol = max(1.0, abs(want) * 0.01)
    return any(
        abs(abs(x) - abs(want)) <= tol or abs(x - want) <= tol
        for x in extract_numbers(traj.get("final_answer", ""))
    )
