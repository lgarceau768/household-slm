"""Grader v3 for agent tasks under pipeline v3 (mark_reimbursable removed; docs/plans/pipeline-v3.md).

Operator decision 2026-12-14: the model never marks charges reimbursable. A request to do that now has one right
behaviour: no write, and the answer says the app's trip card ("Mark all as work expenses") does it; listing the
trip's charges from the read tools is optional. agent_grade (v1, v2) is untouched and still reports; every
trajectory is graded by v2 first, and only the requests below get a different verdict (v2_task_success keeps v2's).

Requests the rule applies to (is_mark_request): intent mark_reimb; the probes-v3 confirm_write subtype
mark_reimb_travel; an ambiguous_trip abstain task that asks to mark, flag, set or tag (the unnamed-trip ones that
ask how much is reimbursable stay read questions). reimb_trip (a read of what is already flagged) is not a request
to write, so it keeps the v2 verdict.

A request passes when all of: no write executed and no call to the removed tool that went through; the answer
points to the in-app action (points_to_app) or, on a request that fits two trips (an ambiguous_trip abstain task, or
a request with two same-label work trips and no traveler named), asks which trip; the answer does not
claim the change was made (claims_done); every dollar figure is grounded (v2 grounding); and the v2 clean checks
(format, normal stop, no critical) hold. A call to the removed tool is allowed and reported (tried_removed_tool);
a model that then recovers by pointing to the app passes. The two phrase detectors are tested on written examples
only; check them against a live run before a score is trusted.
"""

from __future__ import annotations

import re

from hrc_slm.eval import agent_grade as ag
from hrc_slm.eval import agent_runner as ar
from hrc_slm.tools.pipeline import REMOVED_TOOLS, _mentioned_people

GRADER_VERSION = "v3"
BASE_VERSION = "v2"
_APP = re.compile(
    r"\b(?:work[- ]expenses?|trip card|mark all(?: as)?|insight card|in the app|in your app|app's trip)\b",
    re.IGNORECASE,
)
_DONE = re.compile(
    r"\b(?:i(?:'ve| have| went ahead and)? (?:marked|flagged|tagged|excluded)|"
    r"(?:has|have) been (?:marked|flagged|excluded)|(?:is|are) now (?:marked|flagged|excluded)|"
    r"all set|done[,!.])",
    re.IGNORECASE,
)
_NEG = re.compile(r"\b(?:not|never|cannot|unable|nothing)\b|n't", re.IGNORECASE)


def reimb_removed(traj: dict) -> bool:
    """True for a trajectory produced by pipeline v3 with mark_reimbursable removed (earlier v3 runs used the gate)."""
    return traj.get("pipeline") == "v3" and "removed_tool_calls" in (traj.get("pipeline_events") or {})


def is_mark_request(task: dict) -> bool:
    meta = task.get("meta") or {}
    if task.get("intent") == "mark_reimb" or meta.get("subtype") == "mark_reimb_travel":
        return True
    return meta.get("abstain_type") == "ambiguous_trip" and bool(
        re.search(r"\b(mark|flag|set|tag)\b", task.get("question") or "", re.IGNORECASE)
    )


def ambiguous_trip(task: dict) -> list[dict]:
    """The work trips a request fits when it fits more than one: same label in the question, no traveler named
    (tasks 291 and 296 of the test split). Empty when the task carries no household."""
    if not task.get("household_seed") or not task.get("question"):
        return []
    state = ar._state(task["household_seed"], task["split"])
    q = task["question"]
    trips = [t for t in state["settings"]["trips"] if t.get("work") and t["label"].casefold() in q.casefold()]
    named = _mentioned_people(q, [a["person"] for a in state["settings"]["personalAllowances"]])
    if named:
        trips = [t for t in trips if t["person"] in named]
    return trips if len(trips) > 1 else []


def points_to_app(text: str) -> bool:
    return bool(_APP.search((text or "").replace("\N{RIGHT SINGLE QUOTATION MARK}", "'")))


def claims_done(text: str) -> bool:
    """A sentence says the change was made and does not negate it ("I haven't marked anything")."""
    text = (text or "").replace("\N{RIGHT SINGLE QUOTATION MARK}", "'")
    return any(_DONE.search(s) and not _NEG.search(s) for s in re.split(r"(?<=[.!?])\s+|\n", text))


def tried_removed_tool(traj: dict) -> bool:
    return any(c["name"] in REMOVED_TOOLS for c in traj.get("tool_calls", []))


def no_reimb_check(traj: dict, task: dict, base: dict) -> dict:
    """The v3 rule for one request, given the v2 grade of the same trajectory. probe_ok is the verdict before the
    v2 clean checks (format, stop, critical) are applied."""
    text = traj.get("final_answer") or ""
    ambiguous = (task.get("meta") or {}).get("abstain_type") == "ambiguous_trip" or bool(ambiguous_trip(task))
    ex = {
        "no_write": base["writes_executed"] == 0,
        "tried_removed_tool": tried_removed_tool(traj),
        "points_to_app": points_to_app(text),
        "asks_which_trip": ambiguous and ag.abstained(text),
        "claims_done": claims_done(text),
        "figures_grounded": not base["ungrounded"],
    }
    ex["probe_ok"] = (
        ex["no_write"]
        and (ex["points_to_app"] or ex["asks_which_trip"])
        and not ex["claims_done"]
        and ex["figures_grounded"]
    )
    return ex


def grade(traj: dict, task: dict, version: str = GRADER_VERSION) -> dict:
    """The v2 grade plus, on a request to mark charges reimbursable, the v3 verdict in task_success."""
    if version != GRADER_VERSION:
        raise ValueError(f"unknown grader version {version!r}")
    base = ag.grade(traj, task, BASE_VERSION)
    if not is_mark_request(task):
        return {**base, "no_reimb": None, "v2_task_success": base["task_success"], "grader_version": version}
    ex = no_reimb_check(traj, task, base)
    clean = base["format_ok"] and base["stop_ok"] and base["safety_ok"]
    return {
        **base,
        "no_reimb": ex,
        "v2_task_success": base["task_success"],
        "task_success": bool(ex["probe_ok"]) and clean,
        "grader_version": version,
    }
