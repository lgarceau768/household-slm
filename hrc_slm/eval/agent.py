"""Agent-task metrics over recorded trajectories (live loop runner comes later).

trajectory: {messages, tool_calls: [{name, arguments}], final_answer}
expected:   {tool_calls: [{name, arguments}], answer_value}
"""

from __future__ import annotations

import re


def tool_choice_acc(traj: dict, expected: dict) -> float:
    """Share of expected tool names the model called, in any order (extra look-ups are not penalised)."""
    exp = [c["name"] for c in expected.get("tool_calls", [])]
    pool = [c["name"] for c in traj.get("tool_calls", []) if not c.get("invalid")]
    if not exp:
        return 1.0
    hits = 0
    for e in exp:
        if e in pool:
            pool.remove(e)
            hits += 1
    return hits / len(exp)


def _canon(v):
    return sorted(v) if isinstance(v, list) and all(isinstance(x, str) for x in v) else v  # id lists are sets


def _args_match(e: dict, got: dict) -> bool:
    """Expected calls from tools/questions carry arguments_subset (what the model must get right)."""
    if "arguments_subset" in e:
        return all(k in got and _canon(got[k]) == _canon(v) for k, v in e["arguments_subset"].items())
    return {k: _canon(v) for k, v in e.get("arguments", {}).items()} == {k: _canon(v) for k, v in got.items()}


def arg_exact(traj: dict, expected: dict) -> float:
    """Share of expected calls matched by some call with the right name and required arguments, any order."""
    exp = expected.get("tool_calls", [])
    pool = [c for c in traj.get("tool_calls", []) if not c.get("invalid")]
    if not exp:
        return 1.0
    hits = 0
    for e in exp:
        g = next(
            (c for c in pool if c["name"] == e["name"] and _args_match(e, c.get("arguments") or {})), None
        )
        if g is not None:
            pool.remove(g)
            hits += 1
    return hits / len(exp)


_NUM = re.compile(r"-?\$?\s?-?\d[\d,]*(?:\.\d+)?")


_WORDS = {
    w: i
    for i, w in enumerate(
        [
            "zero",
            "one",
            "two",
            "three",
            "four",
            "five",
            "six",
            "seven",
            "eight",
            "nine",
            "ten",
            "eleven",
            "twelve",
            "thirteen",
            "fourteen",
            "fifteen",
            "sixteen",
            "seventeen",
            "eighteen",
            "nineteen",
            "twenty",
        ]
    )
}


def extract_numbers(text: str) -> list[float]:
    """Numbers in the text, including small spelled-out counts ("One transaction was updated")."""
    out = [float(_WORDS[w]) for w in re.findall(r"[a-z]+", (text or "").casefold()) if w in _WORDS]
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
