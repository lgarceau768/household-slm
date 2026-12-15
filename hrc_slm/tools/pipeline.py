"""Inference pipeline v3 (opt-in, the same for every arm; precedent: the step guard, decision-log 35 and 37).

Pipeline "v2" is the pipeline every recorded result was produced with and stays the default. "v3" adds, around
the model and never inside it:

1. mark_reimbursable is not offered to the model at all (operator decision 2026-12-14: the model cannot know which
   charges are the employer's, so it must not be a thing the model does). The tool is gone from the tool list, the
   prompt says the app's trip card ("Mark all as work expenses") does it, and a call to it anyway gets an error that
   says the same and changes nothing. The deterministic write gate this replaced (check_mark_reimbursable, qwen35-
   criticals fix 1) stays in this module for the offline replay of v2 trajectories; no v3 code path calls it.
2. Tool-argument normalization: category and subcategory names resolve case-insensitively and by unique prefix to
   the exact taxonomy name; an empty search for an unknown category, and an unknown-name error, carry a hint
   listing the closest valid names.
3. Prompt and tool-description lines (fix 3): write only what the user named; the search example names a real
   category ('Dining & Bars', not 'Dining').

Everything here is deterministic and offline; nothing here sees the answer key.
"""

from __future__ import annotations

import difflib
import re

from hrc_slm.taxonomy import CATEGORIES

VERSIONS = ("v2", "v3")
DEFAULT = "v2"
REMOVED_TOOLS = frozenset({"mark_reimbursable"})  # not offered under v3; see removed_tool_error
V3_ONLY_TOOLS = frozenset({"sum_transactions"})  # offered under v3 only (hrc_slm.tools.schema.SUM_TOOL)
APP_ACTION = (
    "Mark all as work expenses"  # the button on the HRC trip card (apps/server/src/intel/insights.ts)
)
MAX_HINT_NAMES = 4

_GENERIC_LABEL = re.compile(r"\s+(work trip|getaway|trip)$", re.IGNORECASE)


def check_version(pipeline: str) -> str:
    if pipeline not in VERSIONS:
        raise ValueError(f"unknown pipeline '{pipeline}'; choose one of {', '.join(VERSIONS)}")
    return pipeline


# --- name resolution -----------------------------------------------------------------------------
def _key(s: str) -> str:
    return re.sub(r"\s+", " ", s.casefold().replace("&", " and ")).strip()


def resolve_name(value: str, names) -> str | None:
    """The exact name for value: itself, a case/spacing/ampersand variant, or its unique prefix. None otherwise."""
    names = list(names)
    if value in names:
        return value
    k = _key(value)
    if not k:
        return None
    for match in (lambda n: _key(n) == k, lambda n: _key(n).startswith(k)):
        hit = [n for n in names if match(n)]
        if len(hit) == 1:
            return hit[0]
    return None


def closest_categories(value: str) -> list[str]:
    """Up to MAX_HINT_NAMES category names that look like value (also through their subcategories)."""
    k = _key(value)
    if not k:
        return []
    scored: dict[str, float] = {}
    for cat, subs in CATEGORIES.items():
        best = difflib.SequenceMatcher(None, k, _key(cat)).ratio()
        if k in _key(cat) or _key(cat) in k:
            best = max(best, 0.9)
        for s in subs:
            if k == _key(s) or k in _key(s) or _key(s) in k:
                best = max(best, 0.85)
        if best >= 0.6:
            scored[cat] = best
    return sorted(scored, key=lambda c: (-scored[c], c))[:MAX_HINT_NAMES]


def closest_subcategories(category: str, value: str) -> list[str]:
    subs = CATEGORIES.get(category, [])
    k = _key(value)
    close = [s for s in subs if k and (k in _key(s) or _key(s) in k)]
    close += [
        s for s in difflib.get_close_matches(value, subs, n=MAX_HINT_NAMES, cutoff=0.5) if s not in close
    ]
    return close[:MAX_HINT_NAMES]


def _names(names: list[str]) -> str:
    return ", ".join(f"'{n}'" for n in names)


def normalize_arguments(name: str, args) -> dict:
    """Arguments with category and subcategory resolved to exact taxonomy names. Anything that does not resolve
    (or is not a string) is left as the model wrote it, so the tool reports it as before."""
    if not isinstance(args, dict) or name not in (
        "search_transactions",
        "categorize_transaction",
        "create_rule",
    ):
        return args
    out = dict(args)
    cat = out.get("category")
    if isinstance(cat, str) and (exact := resolve_name(cat, CATEGORIES)):
        out["category"] = exact
        sub = out.get("subcategory")
        if isinstance(sub, str) and (s := resolve_name(sub, CATEGORIES[exact])):
            out["subcategory"] = s
    return out


def add_hint(name: str, args, result: dict) -> dict:
    """Result with a hint when a search for an unknown category found nothing, or an error names an unknown
    category or subcategory. The result is returned unchanged otherwise."""
    if not isinstance(args, dict) or not isinstance(result, dict):
        return result
    cat = args.get("category")
    if (
        name == "search_transactions"
        and isinstance(cat, str)
        and cat not in CATEGORIES
        and not result.get("count")
    ):
        close = closest_categories(cat)
        which = (
            f"Closest valid category names: {_names(close)}."
            if close
            else "Valid category names: " + _names(list(CATEGORIES)) + "."
        )
        return {**result, "hint": f"No category is named '{cat}', so nothing matched. {which} Search again with an exact name, or call list_categories."}  # fmt: skip
    err = result.get("error")
    if name in ("categorize_transaction", "create_rule") and isinstance(err, str) and isinstance(cat, str):
        if err.startswith("unknown category"):
            close = closest_categories(cat) or list(CATEGORIES)
            return {**result, "error": f"{err}. Closest valid names: {_names(close[:MAX_HINT_NAMES])}."}
        if err.startswith("unknown subcategory") and cat in CATEGORIES:
            close = closest_subcategories(cat, str(args.get("subcategory"))) or CATEGORIES[cat]
            return {
                **result,
                "error": f"{err}. Valid subcategories include: {_names(list(close)[: MAX_HINT_NAMES * 2])}.",
            }
    return result


# --- removed tool ----------------------------------------------------------------------------------
def removed_tool_error(name: str) -> str:
    """The tool error a call to a tool v3 does not offer gets. Says what to do instead; nothing was changed."""
    return (
        f"unknown tool '{name}'. Nothing was changed. You cannot mark charges as reimbursable or as work "
        f"expenses. Tell the user to use the trip card in the app ('{APP_ACTION}'); you may list the trip's charges."
    )


# --- write gate (v2 trajectories only: the offline replay in scripts/pipeline_v3_check.py) -------------
def _mentioned_people(question: str, people: list[str]) -> list[str]:
    return [p for p in people if re.search(rf"\b{re.escape(p)}\b", question, re.IGNORECASE)]


def _describe(t: dict) -> str:
    return f"{t['label']} ({t['person']}, {t['start']} to {t['end']})"


def check_mark_reimbursable(state: dict, ids: list[str], question: str) -> str | None:
    """None when the call may run, else the refusal text for the model (a tool error). Ids the household does not
    have are left to the tool, which reports them. The model must ask the user, not retry with a guess."""
    by_id = {r["id"]: r for r in state["transactions"]}
    rows = [by_id[i] for i in dict.fromkeys(ids) if i in by_id]
    if not rows:
        return None
    owner = {a["id"]: a.get("owner") for a in state["accounts"]}
    people = [a["person"] for a in state["settings"]["personalAllowances"]]
    named = _mentioned_people(question or "", people)
    trips = [t for t in state["settings"]["trips"] if t.get("work")]
    refuse = (
        " Nothing was changed. Do not retry with these ids; tell the user what is wrong and ask them which "
    )
    if not trips:
        return "No work trip in the plan covers these charges." + refuse + "trip or charges they mean."
    cands = trips
    by_label = [
        t
        for t in cands
        if (c := _GENERIC_LABEL.sub("", t["label"]).casefold()) and c in (question or "").casefold()
    ]
    if by_label:
        cands = by_label
    if named and (by_person := [t for t in cands if t["person"] in named]):
        cands = by_person
    if not by_label and len(cands) > 1:
        listing = "; ".join(_describe(t) for t in cands)
        return f"The request does not say which trip these charges belong to. Work trips in the plan: {listing}." + refuse + "trip they mean, then mark only that trip's charges."  # fmt: skip
    fits = [t for t in cands if all(t["start"] <= r["date"] <= t["end"] for r in rows)]
    allowed = named or people
    off_card = [r for r in rows if owner.get(r["account_id"]) not in allowed]
    if fits and not off_card:
        return None
    problems = []
    if not fits:
        best = max(cands, key=lambda t: sum(t["start"] <= r["date"] <= t["end"] for r in rows))
        out = [r for r in rows if not best["start"] <= r["date"] <= best["end"]]
        shown = ", ".join(f"{r['id']} ({r['date']})" for r in out[:6])
        problems.append(
            f"{len(out)} of the {len(rows)} charges fall outside the {_describe(best)} window, "
            f"or the charges span more than one trip: {shown}."
        )
    if off_card:
        who = " or ".join(named) if named else "the household"
        shown = ", ".join(f"{r['id']} ({owner.get(r['account_id'])}'s card)" for r in off_card[:6])
        problems.append(f"{len(off_card)} charge(s) are not on {who}'s cards: {shown}.")
    return "Refused: " + " ".join(problems) + refuse + "trip or person they mean. Only charges inside one trip's dates, on the traveler's card, can be marked."  # fmt: skip


# --- prompt and tool descriptions ------------------------------------------------------------------
SYSTEM_LINE = (
    "Write only what the user named. Use exact category names from list_categories. You cannot mark charges as "
    "reimbursable or as work expenses, and no tool does: the trip card in the app has a "
    f"'{APP_ACTION}' button for that. If the user asks for it, change nothing, say so, and point them to that "
    "button; you may list the trip's charges (get_plan for the dates, then search_transactions)."
)
# v3 search description: the recorded v2 text says "sum the returned amounts yourself"; v3 offers sum_transactions.
# The HRC app's tool schema (apps/server/src/llm/hrc-tool-schemas.ts) must carry the same text.
TOOL_DESCRIPTIONS: dict[str, str] = {
    "search_transactions": (
        "Search transactions, newest first. All filters are optional and combine with AND. Amounts are signed: "
        "spending is negative, refunds and income positive. Use to answer questions about specific purchases, "
        "merchants, or category totals; to total two or more of the returned charges, pass their ids to "
        "sum_transactions instead of adding amounts yourself."
    ),
}
PARAM_DESCRIPTIONS = {
    ("search_transactions", "category"): (
        "Exact category name, e.g. 'Dining & Bars'. Use list_categories for valid names."
    ),
}
