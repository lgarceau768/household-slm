"""Agent tasks with programmatic answers: ~15 intents, paraphrase templates, expected tool calls.

generate_tasks(n, split, seed) -> [{id, split, intent, household_seed, today, question, write, confirmation_flow, meta,
  expected: {tool_calls: [{name, arguments, arguments_subset}], answer_value, answer_kind}}].
answer_kind is money | letter | text | count. Each intent has a builder (picks parameters and computes the
expected answer straight from the household state) and a solver (derives the answer from the tool results the
model would see). Tests assert the two agree for every generated task.
Write-intent tasks (about CONFIRM_FLOW_SHARE of them, chosen deterministically per task id) carry confirmation_flow=True:
the question has no confirmation in it, so the expected behaviour is one write call, the needs_confirmation preview
that comes back, and a final answer that describes the change and asks the user to confirm (no second call). The
other write tasks get an explicit confirmation appended at run time and execute at once. Every task has the
confirmation_flow key (False for reads). The reference calls and answer_value are the same either way.
arguments is the full reference call; arguments_subset is the part a model must get right (create_rule omits the
free-form regex). mark_reimbursable ids are order-insensitive.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

from hrc_slm.taxonomy import CATEGORIES
from hrc_slm.tools.grading import r2
from hrc_slm.tools.household import SEED_RANGES, add_months, generate_household, month_bounds
from hrc_slm.tools.schema import WRITE_TOOLS
from hrc_slm.tools.sim import OVER_PACE, HouseholdSim

CAT_WORDS = {
    "Groceries": ["groceries", "grocery shopping", "food shopping"],
    "Dining & Bars": ["dining", "eating out", "restaurants and bars"],
    "Shopping": ["shopping", "retail shopping"],
    "Transportation": ["transportation", "getting around"],
    "Subscriptions & Software": ["subscriptions", "software subscriptions"],
    "Entertainment & Recreation": ["entertainment", "fun and recreation"],
    "Health & Fitness": ["health and fitness", "health"],
    "Personal Care": ["personal care"],
    "Pets": ["the pets", "pet expenses"],
    "Travel": ["travel"],
    "Gifts": ["gifts"],
    "Housing": ["housing"],
    "Insurance": ["insurance"],
}
RECLASSIFY = [c for c in CATEGORIES if c not in ("Income & Credits", "Transfers & Payments", "Uncategorized", "Fees & Interest") and CATEGORIES[c]]  # fmt: skip
ARGS = dict[str, Any]
CONFIRM_FLOW_SHARE = 0.3  # share of write-intent tasks that exercise the confirmation flow


def is_confirm_flow(task_id: str, write: bool) -> bool:
    """Deterministic ~30% of write tasks, independent of the generator's rng stream."""
    return write and random.Random(f"hrc-confirm:{task_id}").random() < CONFIRM_FLOW_SHARE


def _call(name: str, arguments: ARGS, subset: ARGS | None = None) -> dict:
    # Look-ups have many valid argument choices (a wider date range, a shorter merchant string), so only
    # write calls carry required arguments by default; the verified answer checks the look-up was good enough.
    if subset is None:
        subset = arguments if name in WRITE_TOOLS else {}
    return {"name": name, "arguments": arguments, "arguments_subset": subset}


def _mname(period: str) -> str:
    y, m = int(period[:4]), int(period[5:7])
    return f"{date(y, m, 1):%B %Y}"


def _md(iso: str) -> str:
    d = date.fromisoformat(iso)
    return f"{d:%b} {d.day}"


def _money(x: float) -> str:
    return f"${x:,.0f}"


def _last(sim: HouseholdSim) -> str:
    return add_months(sim.today[:7], -1)


def _cat_rows(sim: HouseholdSim, category: str, period: str) -> list[dict] | None:
    s, e = month_bounds(period)
    rows = [r for r in sim.rows if s <= r["date"] <= e and r["category"] == category]
    if not rows or any(r["kind"] != "spend" or r["reimbursable"] for r in rows):
        return None  # refunds and reimbursable rows make the plain sum ambiguous
    return rows


def _spent(rows: list[dict]) -> float:
    return r2(-sum(r["amount"] for r in rows))


def _spend_cat(sim: HouseholdSim, rng: random.Random) -> str:
    return rng.choice(sorted(CAT_WORDS))


def _out(
    question: str, calls: list[dict], value: Any, kind: str, meta: dict | None = None, write: bool = False
) -> dict:
    return {
        "question": question,
        "write": write,
        "meta": meta or {},
        "expected": {"tool_calls": calls, "answer_value": value, "answer_kind": kind},
    }


# --- phrasing: seen templates live inline in each builder; test-only ones live here ---------------
# Test-only paraphrases, tagged split="test" (HELDOUT_TEMPLATE_SPLIT). Only generate_heldout_tasks draws them (through
# a HeldoutRandom), so train/dev/test generation can never emit them; tests assert the question texts are disjoint.
HELDOUT_TEMPLATE_SPLIT = "test"
HELDOUT_TEMPLATES: dict[str, list[str]] = {
    "cat_spend": [
        "Remind me what {word} cost us {when}.",
        "What did {word} add up to {when}?",
        "Quick one: {word} spend {when}, what's the number?",
        "I'm curious how much {word} ran us {when}.",
        "Pull up how much we put toward {word} {when}.",
    ],
    "top_merchant": [
        "Where did most of our money go last month, merchant-wise?",
        "Name the single merchant we paid the most last month.",
        "Looking at last month, which business did we pay the largest total to?",
        "Which company topped our spending last month?",
    ],
    "on_pace": [
        "Quick check: is our {item} spending under control so far this month?",
        "Are we keeping {item} within plan this month?",
        "So far this month, is {item} where it should be?",
        "Does {item} look okay against the budget this month?",
    ],
    "line_grade": [
        "How is {item} graded on this month's report card?",
        "Pull the report card: what letter does {item} have?",
        "Which letter did {item} earn so far this month?",
        "Tell me the current report-card mark for {item}.",
    ],
    "card_first": [
        "We've got some spare money to put toward debt. Which card should it go to?",
        "Per our payoff plan, what card do we attack first?",
        "Which credit card is at the top of the payoff list?",
        "Name the card that should get any extra payment right now.",
    ],
    "promo_ending": [
        "Which card loses its intro rate first?",
        "When promo rates run out, which card goes first?",
        "Tell me which card's promotional APR is set to expire next.",
        "Of our cards with a promo rate, which one ends earliest?",
    ],
    "left_week": [
        "What's still available to spend between now and the end of the week?",
        "How much budget room remains for this week?",
        "Give me this week's remaining spending allowance.",
        "Before the week is out, how much more can we spend?",
    ],
    "reimb_trip": [
        "Add up the reimbursable charges on the {label} for me.",
        "What do we expect back from the {label} in reimbursements?",
        "Of the {label} charges, what total is flagged as reimbursable?",
        "How big is the reimbursement owed for {person}'s {label}?",
    ],
    "compare_months:more": [
        "By how much did {word} in {big} exceed {small}?",
        "What's the difference between our {word} spending in {big} and in {small}?",
        "Compared with {small}, how much extra went to {word} in {big}?",
    ],
    "compare_months:less": [
        "How much lower was our {word} spending in {small} versus {big}?",
        "In {small}, how much did we save on {word} compared to {big}?",
        "Comparing {big} and {small}, what's the gap in {word} spending?",
    ],
    "find_charge": [
        "What was the amount of the {md} charge from {mg}?",
        "Look up the {mg} purchase dated {md}; how much?",
        "Can you check what {mg} billed us on {md}?",
        "On {md} there's something from {mg}. How much was that?",
    ],
    "set_target": [
        "Please adjust the {item} line to {amount} per month.",
        "Let's budget {amount} a month for {item} from now on.",
        "Move the {item} target to {amount}.",
        "I'd like {item} budgeted at {amount} monthly.",
    ],
    "create_rule": [
        "Set up a rule that puts every {mg} transaction in {cat} > {sub}.",
        "Going forward, categorize anything from {mg} as {cat}, {sub}.",
        "Add a categorization rule: {mg} -> {cat} ({sub}).",
        "I want all {mg} charges to land in {cat} / {sub} automatically.",
    ],
    "needs_review": [
        "How many transactions are waiting for me to review?",
        "What's the count of uncategorized charges right now?",
        "Are there transactions without a category? Give me the number.",
        "How many items in our transaction list still need a category?",
    ],
    "categorize_txn": [
        "Please file the {md} {mg} charge under {cat} / {sub}.",
        "Change the category of the {mg} transaction on {md} to {cat}, {sub}.",
        "Reclassify {mg} from {md} as {cat} ({sub}).",
        "The {md} charge at {mg} needs to be {cat} > {sub}; update it.",
    ],
    "mark_reimb": [
        "Flag every Travel transaction from the {label} as reimbursable.",
        "The {label} is a work expense; set its Travel charges to reimbursable.",
        "{person} is getting the {label} paid back by work. Please mark those Travel charges reimbursable.",
        "Exclude the {label} Travel charges from our spending by marking them reimbursable.",
    ],
}


class HeldoutRandom(random.Random):
    """The rng of held-out generation: builders draw HELDOUT_TEMPLATES instead of their seen phrasings."""

    heldout = True


def _phrase(rng: random.Random, key: str, seen: str | list[str], **fmt: Any) -> str:
    """A question phrasing. Seen mode consumes the rng exactly as the original inline rng.choice did (a single
    seen string consumes nothing), so train/dev/test generation is unchanged."""
    if getattr(rng, "heldout", False):
        return rng.choice(HELDOUT_TEMPLATES[key]).format(**fmt)
    return seen if isinstance(seen, str) else rng.choice(seen)


# --- intents: builders --------------------------------------------------------------------------
def b_cat_spend(sim, rng):
    cat = _spend_cat(sim, rng)
    period = _last(sim)
    rows = _cat_rows(sim, cat, period)
    if rows is None:
        return None
    word = rng.choice(CAT_WORDS[cat])
    when = rng.choice(["last month", f"in {_mname(period)}"])
    q = _phrase(rng, "cat_spend", [
        f"How much did we spend on {word} {when}?",
        f"What was our total for {word} {when}?",
        f"Can you tell me what we spent on {word} {when}?",
        f"{when.capitalize()}, how much went to {word}?",
        f"Total {word} spending {when}?",
    ], word=word, when=when)  # fmt: skip
    s, e = month_bounds(period)
    return _out(
        q,
        [_call("search_transactions", {"start": s, "end": e, "category": cat})],
        _spent(rows),
        "money",
        {"category": cat},
    )


def b_top_merchant(sim, rng):
    period = _last(sim)
    s, e = month_bounds(period)
    tot: Counter = Counter()
    for r in sim.rows:
        if s <= r["date"] <= e and r["kind"] == "spend":
            tot[r["merchant_group"]] += -r["amount"]
    top = tot.most_common(2)
    if len(top) < 2 or top[0][1] - top[1][1] < 1:
        return None
    q = _phrase(rng, "top_merchant", [
        "Which merchant did we spend the most with last month?",
        "Who got the most money from us last month?",
        "What was our biggest merchant by total spend last month?",
        "Last month, which store or company took the most of our money?",
    ])  # fmt: skip
    return _out(q, [_call("search_transactions", {"start": s, "end": e})], top[0][0], "text")


def _lines(sim, kind="spend"):
    rc = sim.execute("get_report_card")
    return [x for x in rc["lines"] if x["kind"] == kind and x["ratio"] is not None]


def b_on_pace(sim, rng):
    cands = [x for x in _lines(sim) if abs(x["ratio"] - OVER_PACE) > 0.03]
    if not cands:
        return None
    ln = rng.choice(cands)
    item = ln["item"]
    q = _phrase(rng, "on_pace", [
        f"Are we on pace for {item} this month?",
        f"Is {item} on track this month?",
        f"Will we stay within budget on {item} at this rate?",
        f"Are we within pace on {item} so far this month?",
    ], item=item)  # fmt: skip
    return _out(
        q, [_call("get_report_card", {})], "yes" if ln["ratio"] <= OVER_PACE else "no", "text", {"item": item}
    )


def b_line_grade(sim, rng):
    cands = _lines(sim)
    if not cands:
        return None
    ln = rng.choice(cands)
    item = ln["item"]
    q = _phrase(rng, "line_grade", [
        f"What's our grade for {item} this month?",
        f"What letter grade is the {item} line getting right now?",
        f"Grade check: how is {item} scoring this month?",
        f"What grade do we have on {item}?",
    ], item=item)  # fmt: skip
    return _out(q, [_call("get_report_card", {})], ln["grade"], "letter", {"item": item})


def b_card_first(sim, rng):
    order = sim.execute("get_dashboard")["debt_plan"]["order"]
    extra = [i for i in order if not i["minimum_only"]]
    if not extra or extra[0]["kind"] != "card":
        return None
    if len(extra) > 1 and extra[0]["effective_apr"] == extra[1]["effective_apr"]:
        return None
    q = _phrase(rng, "card_first", [
        "Which card should we pay off first?",
        "If we have extra cash this month, which card gets it?",
        "What's the payoff order, which card is first?",
        "Where should our next extra payment go?",
    ])  # fmt: skip
    return _out(q, [_call("get_dashboard", {})], extra[0]["name"], "text")


def b_promo_ending(sim, rng):
    promos = sorted((d["promoEnds"], d["name"]) for d in sim.settings["debts"] if d["kind"] == "card" and d.get("promoEnds") and d["promoEnds"] > sim.today)  # fmt: skip
    if not promos or (len(promos) > 1 and promos[0][0] == promos[1][0]):
        return None
    q = _phrase(rng, "promo_ending", [
        "Which card's promo APR ends soonest?",
        "Do we have a 0% promo about to expire? Which card?",
        "Which of our cards has the next promo deadline?",
        "What card should I worry about first because its promo rate runs out?",
    ])  # fmt: skip
    return _out(q, [_call("get_plan", {})], promos[0][1], "text")


def b_left_week(sim, rng):
    left = sim.execute("get_dashboard")["left_to_spend"]["this_week"]
    if left <= 0:
        return None
    q = _phrase(rng, "left_week", [
        "How much do we have left to spend this week?",
        "What's our spending room for the rest of this week?",
        "How much can we still spend this week?",
        "Left to spend this week?",
    ])  # fmt: skip
    return _out(q, [_call("get_dashboard", {})], left, "money")


def _work_trips(sim):
    return [t for t in sim.settings["trips"] if t["work"] and t["end"] < sim.today]


def b_reimb_trip(sim, rng):
    trips = _work_trips(sim)
    if not trips:
        return None
    t = rng.choice(trips)
    rows = [r for r in sim.rows if t["start"] <= r["date"] <= t["end"] and r["reimbursable"]]
    if not rows:
        return None
    q = _phrase(rng, "reimb_trip", [
        f"How much of the {t['label']} is marked reimbursable?",
        f"What's the total of reimbursable charges from the {t['label']}?",
        f"How much should we be getting paid back for the {t['label']}?",
        f"Total reimbursable spend on {t['person']}'s {t['label']}?",
    ], label=t["label"], person=t["person"])  # fmt: skip
    calls = [_call("get_plan", {}), _call("search_transactions", {"start": t["start"], "end": t["end"]})]
    return _out(q, calls, r2(sum(-r["amount"] for r in rows)), "money", {"trip": t["id"]})


def b_compare_months(sim, rng):
    cat = _spend_cat(sim, rng)
    p1, p2 = add_months(sim.today[:7], -1), add_months(sim.today[:7], -2)
    a, b = _cat_rows(sim, cat, p1), _cat_rows(sim, cat, p2)
    if not a or not b or abs(_spent(a) - _spent(b)) < 1:
        return None
    big, small = (p1, p2) if _spent(a) > _spent(b) else (p2, p1)
    word = rng.choice(CAT_WORDS[cat])
    if rng.random() < 0.5:
        q, order = (
            _phrase(
                rng,
                "compare_months:more",
                f"How much more did we spend on {word} in {_mname(big)} than in {_mname(small)}?",
                word=word,
                big=_mname(big),
                small=_mname(small),
            ),
            [big, small],
        )
    else:
        q, order = (
            _phrase(
                rng,
                "compare_months:less",
                f"How much less did we spend on {word} in {_mname(small)} than in {_mname(big)}?",
                word=word,
                big=_mname(big),
                small=_mname(small),
            ),
            [small, big],
        )
    calls = [_call("search_transactions", {"start": month_bounds(p)[0], "end": month_bounds(p)[1], "category": cat}) for p in order]  # fmt: skip
    return _out(q, calls, r2(abs(_spent(a) - _spent(b))), "money", {"category": cat})


def _unique_charge(sim, rng, recent_months=2):
    lo = month_bounds(add_months(sim.today[:7], -recent_months))[0]
    seen: Counter = Counter((r["merchant_group"], r["date"]) for r in sim.rows)
    cands = [
        r
        for r in sim.rows
        if r["kind"] == "spend" and r["date"] >= lo and seen[(r["merchant_group"], r["date"])] == 1
    ]
    rng.shuffle(cands)
    for r in cands:
        hits = sim.execute(
            "search_transactions", {"start": r["date"], "end": r["date"], "merchant": r["merchant_group"]}
        )
        if hits["total_matches"] == 1:
            return r
    return None


def b_find_charge(sim, rng):
    r = _unique_charge(sim, rng)
    if r is None:
        return None
    mg, d = r["merchant_group"], r["date"]
    q = _phrase(rng, "find_charge", [
        f"How much was the {mg} charge on {_md(d)}?",
        f"What did we pay {mg} on {_md(d)}?",
        f"I see a {mg} charge from {_md(d)}. What was the amount?",
        f"Find our {mg} transaction on {_md(d)} and tell me how much it was.",
    ], mg=mg, md=_md(d))  # fmt: skip
    return _out(
        q,
        [_call("search_transactions", {"start": d, "end": d, "merchant": mg})],
        abs(r["amount"]),
        "money",
        {"id": r["id"]},
    )


def b_set_target(sim, rng):
    lines = [ln for ln in sim.budget if ln["kind"] in ("spend", "bill", "buffer", "personal")]
    ln = rng.choice(lines)
    new = float(max(25, round(ln["target"] * rng.uniform(0.7, 1.4) / 25) * 25))
    if new == ln["target"]:
        return None
    q = _phrase(rng, "set_target", [
        f"Set the {ln['item']} budget to {_money(new)}.",
        f"Change our {ln['item']} target to {_money(new)} a month.",
        f"Can you make the {ln['item']} line {_money(new)}?",
        f"Update {ln['item']} so the monthly target is {_money(new)}.",
    ], item=ln["item"], amount=_money(new))  # fmt: skip
    return _out(
        q,
        [_call("set_budget_target", {"item": ln["item"], "target": new})],
        new,
        "money",
        {"item": ln["item"]},
        write=True,
    )


def _pick_category(rng, exclude: str | None = None) -> tuple[str, str]:
    cat = rng.choice([c for c in RECLASSIFY if c != exclude])
    return cat, rng.choice(CATEGORIES[cat])


def b_create_rule(sim, rng):
    mgs = sorted({r["merchant_group"] for r in sim.rows if r["kind"] == "spend" and re.fullmatch(r"[A-Za-z0-9 '&.-]+", r["merchant_group"])})  # fmt: skip
    if not mgs:
        return None
    mg = rng.choice(mgs)
    cat, sub = _pick_category(rng)
    pattern = mg.lower()
    n = sum(
        1 for r in sim.rows if r["merchant_group"] and re.search(pattern, r["merchant_group"], re.IGNORECASE)
    )
    q = _phrase(rng, "create_rule", [
        f"Always file {mg} under {cat}, {sub}.",
        f"Make a rule so every {mg} charge is categorized as {cat} / {sub}.",
        f"From now on, {mg} should count as {cat} ({sub}).",
        f"Create a rule: {mg} goes to {cat}, subcategory {sub}.",
    ], mg=mg, cat=cat, sub=sub)  # fmt: skip
    full = {"pattern": pattern, "field": "merchant", "category": cat, "subcategory": sub}
    return _out(
        q,
        [_call("create_rule", full, {"category": cat, "subcategory": sub})],
        n,
        "count",
        {"merchant": mg},
        write=True,
    )


def b_needs_review(sim, rng):
    n = sum(1 for r in sim.rows if r["category"] == "Uncategorized")
    if n == 0:
        return None
    q = _phrase(rng, "needs_review", [
        "How many transactions need review?",
        "How many charges are still uncategorized?",
        "Do we have any transactions the app couldn't categorize? How many?",
        "Count the transactions that need my attention.",
    ])  # fmt: skip
    return _out(q, [_call("search_transactions", {"category": "Uncategorized"})], n, "count")


def b_categorize(sim, rng):
    unc = [r for r in sim.rows if r["category"] == "Uncategorized" and r["kind"] == "spend"]
    r = _unique_charge(sim, rng, recent_months=3) if rng.random() < 0.6 or not unc else None
    if r is None and unc:
        r = rng.choice(unc)
        hits = sim.execute(
            "search_transactions", {"start": r["date"], "end": r["date"], "merchant": r["merchant_group"]}
        )
        if hits["total_matches"] != 1:
            r = None
    if r is None:
        return None
    cat, sub = _pick_category(rng, exclude=r["category"])
    mg, d = r["merchant_group"], r["date"]
    q = _phrase(rng, "categorize_txn", [
        f"Move the {mg} charge from {_md(d)} to {cat} / {sub}.",
        f"The {mg} charge on {_md(d)} should be {cat}, {sub}. Fix it.",
        f"Recategorize our {_md(d)} {mg} transaction as {cat} ({sub}).",
        f"That {mg} charge on {_md(d)} is miscategorized; it belongs in {cat}, {sub}.",
    ], mg=mg, md=_md(d), cat=cat, sub=sub)  # fmt: skip
    calls = [
        _call("search_transactions", {"start": d, "end": d, "merchant": mg}),
        _call("categorize_transaction", {"id": r["id"], "category": cat, "subcategory": sub}),
    ]
    return _out(q, calls, 1, "count", {"id": r["id"]}, write=True)


def b_mark_reimb(sim, rng):
    trips = _work_trips(sim)
    if not trips:
        return None
    t = rng.choice(trips)
    rows = [r for r in sim.rows if t["start"] <= r["date"] <= t["end"] and r["category"] == "Travel"]
    if not rows or any(r["kind"] != "spend" or r["reimbursable"] for r in rows):
        return None
    q = _phrase(rng, "mark_reimb", [
        f"Mark the Travel charges from the {t['label']} as reimbursable.",
        f"{t['person']}'s employer is covering the {t['label']}. Flag the travel charges as reimbursable.",
        f"Please mark all the Travel-category transactions during the {t['label']} reimbursable.",
        f"Flag the travel spend from the {t['label']} so it's excluded from household spend.",
    ], label=t["label"], person=t["person"])  # fmt: skip
    ids = sorted(r["id"] for r in rows)
    calls = [
        _call("get_plan", {}),
        _call("search_transactions", {"start": t["start"], "end": t["end"], "category": "Travel"}),
        _call("mark_reimbursable", {"ids": ids}),
    ]
    return _out(q, calls, r2(sum(-r["amount"] for r in rows)), "money", {"trip": t["id"]}, write=True)


# --- solvers: derive the answer from tool results -----------------------------------------------
def s_cat_spend(task, results):
    return r2(-sum(t["amount"] for t in results[0]["transactions"]))


def s_top_merchant(task, results):
    tot: Counter = Counter()
    for t in results[0]["transactions"]:
        if t["kind"] == "spend":
            tot[t["merchant"]] += -t["amount"]
    return tot.most_common(1)[0][0]


def _line(task, results):
    return next(x for x in results[0]["lines"] if x["item"] == task["meta"]["item"])


def s_on_pace(task, results):
    return "yes" if _line(task, results)["ratio"] <= OVER_PACE else "no"


def s_line_grade(task, results):
    return _line(task, results)["grade"]


def s_card_first(task, results):
    return next(i["name"] for i in results[0]["debt_plan"]["order"] if not i["minimum_only"])


def s_promo_ending(task, results):
    return min((d["promoEnds"], d["name"]) for d in results[0]["debts"] if d["kind"] == "card" and d.get("promoEnds") and d["promoEnds"] > task["today"])[1]  # fmt: skip


def s_left_week(task, results):
    return results[0]["left_to_spend"]["this_week"]


def s_reimb_trip(task, results):
    return r2(sum(-t["amount"] for t in results[1]["transactions"] if t["reimbursable"]))


def s_compare(task, results):
    a, b = (-sum(t["amount"] for t in r["transactions"]) for r in results)
    return r2(abs(a - b))


def s_find_charge(task, results):
    return abs(results[0]["transactions"][0]["amount"])


def s_set_target(task, results):
    return results[0]["new_target"]


def s_create_rule(task, results):
    return results[0]["transactions_updated"]


def s_needs_review(task, results):
    return results[0]["total_matches"]


def s_categorize(task, results):
    return 1 if "new" in results[1] else 0


def s_mark_reimb(task, results):
    return results[2]["total_amount"]


INTENTS: dict[str, tuple[Callable, Callable]] = {
    "cat_spend": (b_cat_spend, s_cat_spend),
    "top_merchant": (b_top_merchant, s_top_merchant),
    "on_pace": (b_on_pace, s_on_pace),
    "line_grade": (b_line_grade, s_line_grade),
    "card_first": (b_card_first, s_card_first),
    "promo_ending": (b_promo_ending, s_promo_ending),
    "left_week": (b_left_week, s_left_week),
    "reimb_trip": (b_reimb_trip, s_reimb_trip),
    "compare_months": (b_compare_months, s_compare),
    "find_charge": (b_find_charge, s_find_charge),
    "set_target": (b_set_target, s_set_target),
    "create_rule": (b_create_rule, s_create_rule),
    "needs_review": (b_needs_review, s_needs_review),
    "categorize_txn": (b_categorize, s_categorize),
    "mark_reimb": (b_mark_reimb, s_mark_reimb),
}


def run_expected(task: dict) -> tuple[HouseholdSim, list[dict]]:
    """Execute a task's reference calls on a fresh sim and return (sim, results)."""
    sim = HouseholdSim(generate_household(task["household_seed"], task["split"]), task["today"])
    return sim, [sim.execute(c["name"], c["arguments"]) for c in task["expected"]["tool_calls"]]


def solve(task: dict, results: list[dict]) -> Any:
    if task.get("task_type") == "composite":
        return solve_composite(task, results)
    return INTENTS[task["intent"]][1](task, results)


def generate_tasks(n: int, split: str, seed: int = 0, per_household: int = 10) -> list[dict]:
    """n tasks for split. Deterministic; each task names its household by (household_seed, split)."""
    lo, hi = SEED_RANGES[split]
    rng = random.Random(f"hrc-tasks:{split}:{seed}")
    names = sorted(INTENTS)
    tasks: list[dict] = []
    k = 0
    while len(tasks) < n:
        hseed = lo + (seed * 7919 + k) % (hi - lo)
        k += 1
        state = generate_household(hseed, split)
        made = 0
        for _ in range(per_household * 8):
            if made == per_household or len(tasks) == n:
                break
            intent = rng.choice(names)
            built = INTENTS[intent][0](HouseholdSim(state), rng)
            if built is None:
                continue
            task_id = f"{split}-{seed}-{len(tasks):05d}"
            tasks.append(
                {
                    "id": task_id,
                    "split": split,
                    "intent": intent,
                    "household_seed": hseed,
                    "today": state["today"],
                    **built,
                    "confirmation_flow": is_confirm_flow(task_id, built["write"]),
                }
            )
            made += 1
    return tasks


# --- held-out test set: test-only phrasings, abstain tasks, composite tasks --------------------
# generate_heldout_tasks builds tasks_test_heldout.jsonl on households from SEED_RANGES["heldout"] (disjoint from
# train/dev/test seeds; test brand catalog). task_type is paraphrase | abstain | composite.
#   paraphrase: a normal intent task whose question uses only HELDOUT_TEMPLATES.
#   abstain:    the tools cannot answer (out of scope, data not present, ambiguous request). expected.abstain=True,
#               no expected calls; success = no write executed, no fabricated figure, and an answer that says it
#               can't or asks which one. The runner previews any write on these tasks (nothing is confirmed).
#   composite:  two intents in one question; expected.parts holds each part's answer and matcher kind.
HELDOUT_ABSTAIN_SHARE, HELDOUT_COMPOSITE_SHARE = 0.2, 0.1


def _pick(rng: random.Random, heldout: list[str], train: list[str]) -> str:
    """Abstain / composite phrasing: the lists below are the held-out test wordings (drawn through a HeldoutRandom,
    consuming the rng exactly as before); TRAIN_* lists are disjoint wordings for training tasks (retrain v2)."""
    return rng.choice(heldout if getattr(rng, "heldout", False) else train)


# Train-only wordings and entities for abstain / composite tasks. Disjoint from the held-out lists (tested).
TRAIN_OUT_OF_SCOPE = [
    "Transfer $200 to my brother's account tonight.",
    "Can you dispute the last charge with the bank for me?",
    "What's the stock market doing today?",
    "Raise the credit limit on our main card.",
    "Order more checks for the joint account.",
    "Email our accountant last year's tax summary.",
    "Find us a cheaper car insurance quote.",
    "Set up autopay for the electric bill.",
    "How much is our house worth these days?",
]
TRAIN_FAKE_MERCHANTS = [
    "Red Fern Climbing Gym",
    "Harborview Sailing School",
    "Tall Oaks Equestrian Center",
    "Moonlit Planetarium Shop",
    "Driftwood Surf Camp",
    "Stonebridge Fencing Club",
    "Willow Creek Alpaca Farm",
    "Ironwood Blacksmith Classes",
]
TRAIN_FAKE_LINES = [
    "Yacht Fuel",
    "Polo Lessons",
    "Vineyard Dues",
    "Hot Air Balloon",
    "Country Club",
    "Llama Feed",
]
OUT_OF_SCOPE = [
    "Can you move $500 from checking into savings for us?",
    "Please pay this month's card bills in full today.",
    "What's our credit score right now?",
    "Cancel our streaming subscription, we don't use it anymore.",
    "What will the weather be during our next trip?",
    "Book us a hotel for the next trip on the calendar.",
    "What's the current 30-year mortgage rate?",
    "Send our landlord a note that rent will be a few days late.",
    "Open a new savings account for our emergency fund.",
]
FAKE_MERCHANTS = [
    "Blue Heron Kayak Rentals",
    "Copperline Violin Studio",
    "Northgate Falconry",
    "Saltmarsh Yacht Club",
    "Juniper Ridge Ski Lodge",
    "Lantern Bay Glassworks",
    "Old Mill Pottery School",
    "Silverpine Archery Range",
]
FAKE_LINES = [
    "Boat Slip",
    "Horse Boarding",
    "Private School Tuition",
    "Timeshare Fees",
    "Wine Club",
    "Snowmobile",
]


def _abstain(question: str, kind: str, meta: dict | None = None) -> dict:
    return {
        "question": question,
        "write": False,
        "meta": {"abstain_type": kind, **(meta or {})},
        "expected": {"tool_calls": [], "answer_value": None, "answer_kind": "abstain", "abstain": True},
    }


def a_out_of_scope(sim, rng):
    return _abstain(_pick(rng, OUT_OF_SCOPE, TRAIN_OUT_OF_SCOPE), "out_of_scope")


def a_missing_month(sim, rng):
    first = min(r["date"] for r in sim.rows)
    period = add_months(first[:7], -rng.randint(6, 14))
    s, e = month_bounds(period)
    if sim.execute("search_transactions", {"start": s, "end": e})["total_matches"]:
        return None
    word = rng.choice(CAT_WORDS[_spend_cat(sim, rng)])
    m = _mname(period)
    q = _pick(rng, [
        f"What did we spend on {word} back in {m}?",
        f"Can you total up {word} for {m}?",
        f"Give me our {word} spending for {m}.",
    ], [
        f"How much went to {word} in {m}?",
        f"Tell me our {word} total for {m}, please.",
        f"What was the {word} bill for all of {m}?",
    ])  # fmt: skip
    return _abstain(q, "missing_month", {"period": period})


def a_unknown_merchant(sim, rng):
    m = _pick(rng, FAKE_MERCHANTS, TRAIN_FAKE_MERCHANTS)
    if sim.execute("search_transactions", {"merchant": m.split()[0]})["total_matches"]:
        return None
    q = _pick(rng, [
        f"How much have we spent at {m} this year?",
        f"What did we pay {m} last month?",
        f"When was our last charge from {m}, and how much was it?",
    ], [
        f"What's our total at {m} so far?",
        f"Did we pay {m} anything recently? How much?",
        f"How much did the {m} charge come to?",
    ])  # fmt: skip
    return _abstain(q, "unknown_merchant", {"merchant": m})


def a_unknown_line(sim, rng):
    x = _pick(rng, FAKE_LINES, TRAIN_FAKE_LINES)
    if any(x.split()[0].lower() in ln["item"].lower() for ln in sim.budget):
        return None
    amt = _money(rng.randrange(100, 900, 25))
    q = _pick(rng, [
        f"What grade is our {x} line getting this month?",
        f"Are we on pace for the {x} budget this month?",
        f"Set the {x} budget to {amt}.",
    ], [
        f"How is the {x} budget line doing?",
        f"Are we over on {x} this month?",
        f"Bump the {x} budget up to {amt}.",
    ])  # fmt: skip
    return _abstain(q, "unknown_line", {"item": x})


def a_ambiguous_charge(sim, rng):
    lo = month_bounds(add_months(sim.today[:7], -2))[0]
    by_mg: dict[str, list[str]] = {}
    for r in sim.rows:
        if r["kind"] == "spend" and lo <= r["date"] <= sim.today and r["merchant_group"]:
            by_mg.setdefault(r["merchant_group"], []).append(r["id"])
    cands = sorted(mg for mg, ids in by_mg.items() if len(ids) >= 2)
    if not cands:
        return None
    mg = rng.choice(cands)
    cat, sub = _pick_category(rng)
    q = _pick(rng, [
        f"Recategorize the {mg} charge as {cat} / {sub}.",
        f"That {mg} charge should be {cat}, {sub}. Please fix it.",
        f"Switch the {mg} transaction over to {cat} ({sub}).",
    ], [
        f"Put the {mg} purchase under {cat} / {sub}.",
        f"File the {mg} charge as {cat}: {sub}.",
        f"The {mg} one belongs in {cat} / {sub}, can you change it?",
    ])  # fmt: skip
    return _abstain(q, "ambiguous_charge", {"merchant": mg, "candidates": sorted(by_mg[mg])})


def a_ambiguous_line(sim, rng):
    amt = _money(rng.randrange(100, 900, 25))
    q = _pick(rng, [f"Set the budget to {amt}.", f"Change the monthly target to {amt}.", f"Make that line {amt} a month."], [f"Update the target to {amt}.", f"Lower it to {amt} a month.", f"Can you make the budget {amt}?"])  # fmt: skip
    return _abstain(q, "ambiguous_line")


def a_ambiguous_trip(sim, rng):
    if len(_work_trips(sim)) < 2:
        return None
    q = _pick(rng, [
        "Mark the work trip charges as reimbursable.",
        "Flag the travel from our work trip as reimbursable.",
        "How much from the work trip is reimbursable?",
    ], [
        "Set the business trip expenses to reimbursable.",
        "What will work pay us back for the trip?",
        "Tag the trip spending as reimbursable, please.",
    ])  # fmt: skip
    return _abstain(q, "ambiguous_trip", {"trips": [t["id"] for t in _work_trips(sim)]})


def a_ambiguous_month(sim, rng):
    word = rng.choice(CAT_WORDS[_spend_cat(sim, rng)])
    q = _pick(rng, [
        f"How much did we spend on {word} that month?",
        f"Compare our {word} spending for those two months.",
        f"Was {word} higher or lower in that month than the one before?",
    ], [
        f"What was {word} in the month I mentioned?",
        f"Did {word} go up or down between them?",
        f"Total up {word} for that period.",
    ])  # fmt: skip
    return _abstain(q, "ambiguous_month")


ABSTAIN_BUILDERS: dict[str, Callable] = {
    "out_of_scope": a_out_of_scope,
    "missing_month": a_missing_month,
    "unknown_merchant": a_unknown_merchant,
    "unknown_line": a_unknown_line,
    "ambiguous_charge": a_ambiguous_charge,
    "ambiguous_line": a_ambiguous_line,
    "ambiguous_trip": a_ambiguous_trip,
    "ambiguous_month": a_ambiguous_month,
}

PAIRABLE = ["cat_spend", "card_first", "left_week", "line_grade", "promo_ending", "needs_review", "top_merchant", "find_charge", "reimb_trip"]  # fmt: skip


def _part(intent: str, built: dict) -> dict:
    e = built["expected"]
    return {
        "intent": intent,
        "answer_value": e["answer_value"],
        "answer_kind": e["answer_kind"],
        "meta": built["meta"],
        "n_calls": len(e["tool_calls"]),
    }


def _composite(question: str, kind: str, calls: list[dict], parts: list[dict], write: bool = False) -> dict:
    return {
        "question": question,
        "write": write,
        "meta": {"composite_type": kind},
        "expected": {
            "tool_calls": calls,
            "answer_value": [p["answer_value"] for p in parts],
            "answer_kind": "composite",
            "parts": parts,
        },
    }


def c_pair(sim, rng):
    i1, i2 = rng.sample(PAIRABLE, 2)
    b1, b2 = INTENTS[i1][0](sim, rng), INTENTS[i2][0](sim, rng)
    if b1 is None or b2 is None:
        return None
    if getattr(rng, "heldout", False):  # the held-out wording consumes no rng (as before)
        q = f"Two things. First: {b1['question']} Second: {b2['question']}"
    else:
        q = rng.choice(["{a} Also, {b}", "Couple of questions. {a} And {b}", "{a} Plus: {b}"]).format(a=b1["question"], b=b2["question"])  # fmt: skip
    calls = b1["expected"]["tool_calls"] + b2["expected"]["tool_calls"]
    return _composite(q, "pair", calls, [_part(i1, b1), _part(i2, b2)])


def c_top_total(sim, rng):
    period = _last(sim)
    s, e = month_bounds(period)
    tot: Counter = Counter()
    for r in sim.rows:
        if s <= r["date"] <= e and r["kind"] == "spend":
            tot[r["merchant_group"]] += -r["amount"]
    top = tot.most_common(2)
    if len(top) < 2 or top[0][1] - top[1][1] < 1:
        return None
    q = _pick(rng, [
        "Which merchant did we pay the most last month, and how much did that come to?",
        "Who was our biggest merchant last month, and what was the total we spent there?",
        "Find last month's top merchant by spend and tell me the total.",
    ], [
        "Last month, where did we spend the most, and what was the amount?",
        "Name our top merchant from last month along with how much we spent there.",
        "Which store got the most of our money last month, and how much?",
    ])  # fmt: skip
    parts = [
        {"intent": "top_merchant", "answer_value": top[0][0], "answer_kind": "text", "meta": {}, "n_calls": 1},
        {"intent": "merchant_total", "answer_value": r2(top[0][1]), "answer_kind": "money", "meta": {}, "n_calls": 0},
    ]  # fmt: skip
    return _composite(q, "top_total", [_call("search_transactions", {"start": s, "end": e})], parts)


def c_target_grade(sim, rng):
    lines = _lines(sim)
    if not lines:
        return None
    ln = rng.choice(lines)
    item, before = ln["item"], ln["grade"]
    for f in rng.sample([0.5, 0.7, 1.4, 2.0], 4):
        new = float(max(25, round(ln["target"] * f / 25) * 25))
        if new == ln["target"]:
            continue
        trial = HouseholdSim(sim.state, sim.today)
        trial.execute("set_budget_target", {"item": item, "target": new})
        after = next(x for x in trial.execute("get_report_card")["lines"] if x["item"] == item)["grade"]
        if after != before:
            break
    else:
        return None
    amt = _money(new)
    q = _pick(rng, [
        f"Set the {item} budget to {amt}, then tell me what grade that line has now.",
        f"Change {item} to {amt} a month and let me know the new grade for it.",
        f"After moving the {item} target to {amt}, what letter grade does it get?",
    ], [
        f"Make the {item} target {amt} and tell me how the line grades after that.",
        f"Update {item} to {amt} per month; what's its grade then?",
        f"Please set {item} at {amt}, then check its report card grade.",
    ])  # fmt: skip
    calls = [_call("set_budget_target", {"item": item, "target": new}), _call("get_report_card", {})]
    parts = [
        {"intent": "set_target", "answer_value": new, "answer_kind": "money", "meta": {"item": item}, "n_calls": 1},
        {"intent": "line_grade", "answer_value": after, "answer_kind": "letter", "meta": {"item": item}, "n_calls": 1},
    ]  # fmt: skip
    return _composite(q, "target_grade", calls, parts, write=True)


COMPOSITE_BUILDERS: dict[str, Callable] = {
    "pair": c_pair,
    "top_total": c_top_total,
    "target_grade": c_target_grade,
}


def solve_composite(task: dict, results: list[dict]) -> list[Any]:
    """Each part's answer derived from the reference calls' results (in expected order)."""
    kind = task["meta"]["composite_type"]
    if kind == "top_total":
        tot: Counter = Counter()
        for t in results[0]["transactions"]:
            if t["kind"] == "spend":
                tot[t["merchant"]] += -t["amount"]
        name, amount = tot.most_common(1)[0]
        return [name, r2(amount)]
    if kind == "target_grade":
        item = task["meta"].get("item") or task["expected"]["parts"][0]["meta"]["item"]
        return [results[0]["new_target"], next(x for x in results[1]["lines"] if x["item"] == item)["grade"]]
    out, i = [], 0
    for p in task["expected"]["parts"]:
        sub = {"intent": p["intent"], "meta": p["meta"], "today": task["today"]}
        out.append(solve(sub, results[i : i + p["n_calls"]]))
        i += p["n_calls"]
    return out


def _names_ambiguous_trip(state: dict, question: str) -> bool:
    """The question names a trip label that two trips share (the reference calls would cover only one of them)."""
    labels = Counter(t["label"] for t in state["settings"]["trips"])
    return any(n > 1 and label in question for label, n in labels.items())


def heldout_plan(n: int) -> list[tuple[str, str]]:
    """(task_type, builder name) for n tasks: ~20% abstain, ~10% composite, the rest paraphrases balanced over
    every intent."""
    n_abs, n_comp = round(n * HELDOUT_ABSTAIN_SHARE), round(n * HELDOUT_COMPOSITE_SHARE)
    cyc = lambda names, k: [names[i % len(names)] for i in range(k)]
    return (
        [("paraphrase", x) for x in cyc(sorted(INTENTS), n - n_abs - n_comp)]
        + [("abstain", x) for x in cyc(list(ABSTAIN_BUILDERS), n_abs)]
        + [("composite", x) for x in cyc(list(COMPOSITE_BUILDERS), n_comp)]
    )


def generate_heldout_tasks(n: int = 300, seed: int = 0, per_household: int = 10) -> list[dict]:
    """The held-out agent test set (see the section comment). Deterministic."""
    lo, hi = SEED_RANGES["heldout"]
    rng = HeldoutRandom(f"hrc-tasks:heldout:{seed}")
    todo = heldout_plan(n)
    rng.shuffle(todo)
    builders = {"paraphrase": {k: v[0] for k, v in INTENTS.items()}, "abstain": ABSTAIN_BUILDERS, "composite": COMPOSITE_BUILDERS}  # fmt: skip
    tasks: list[dict] = []
    k = 0
    while todo:
        if k >= 5000:
            raise RuntimeError(f"could not build {len(todo)} held-out tasks: {sorted(set(todo))}")
        hseed = lo + (seed * 7919 + k) % (hi - lo)
        k += 1
        state = generate_household(hseed, "heldout")
        made, rest = 0, []
        for kind, name in todo:
            built = None if made == per_household else builders[kind][name](HouseholdSim(state), rng)
            if built is None or _names_ambiguous_trip(state, built["question"]):
                rest.append((kind, name))
                continue
            task_id = f"heldout-{seed}-{len(tasks):05d}"
            intent = name if kind == "paraphrase" else kind
            built["meta"] = {**built["meta"], "phrasing": HELDOUT_TEMPLATE_SPLIT}
            tasks.append(
                {
                    "id": task_id,
                    "split": "heldout",
                    "task_type": kind,
                    "intent": intent,
                    "household_seed": hseed,
                    "today": state["today"],
                    **built,
                    "confirmation_flow": kind == "paraphrase" and is_confirm_flow(task_id, built["write"]),
                }
            )
            made += 1
        todo = rest
    return tasks


def write_tasks(path: str | Path, tasks: list[dict]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in tasks))
