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


# --- intents: builders --------------------------------------------------------------------------
def b_cat_spend(sim, rng):
    cat = _spend_cat(sim, rng)
    period = _last(sim)
    rows = _cat_rows(sim, cat, period)
    if rows is None:
        return None
    word = rng.choice(CAT_WORDS[cat])
    when = rng.choice(["last month", f"in {_mname(period)}"])
    q = rng.choice([
        f"How much did we spend on {word} {when}?",
        f"What was our total for {word} {when}?",
        f"Can you tell me what we spent on {word} {when}?",
        f"{when.capitalize()}, how much went to {word}?",
        f"Total {word} spending {when}?",
    ])  # fmt: skip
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
    q = rng.choice([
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
    q = rng.choice([
        f"Are we on pace for {item} this month?",
        f"Is {item} on track this month, or are we overspending?",
        f"Will we stay within budget on {item} at this rate?",
        f"How are we doing on {item} so far this month, on pace or over?",
    ])  # fmt: skip
    return _out(
        q, [_call("get_report_card", {})], "yes" if ln["ratio"] <= OVER_PACE else "no", "text", {"item": item}
    )


def b_line_grade(sim, rng):
    cands = _lines(sim)
    if not cands:
        return None
    ln = rng.choice(cands)
    item = ln["item"]
    q = rng.choice([
        f"What's our grade for {item} this month?",
        f"What letter grade is the {item} line getting right now?",
        f"Grade check: how is {item} scoring this month?",
        f"What grade do we have on {item}?",
    ])  # fmt: skip
    return _out(q, [_call("get_report_card", {})], ln["grade"], "letter", {"item": item})


def b_card_first(sim, rng):
    order = sim.execute("get_dashboard")["debt_plan"]["order"]
    extra = [i for i in order if not i["minimum_only"]]
    if not extra or extra[0]["kind"] != "card":
        return None
    if len(extra) > 1 and extra[0]["effective_apr"] == extra[1]["effective_apr"]:
        return None
    q = rng.choice([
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
    q = rng.choice([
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
    q = rng.choice([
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
    q = rng.choice([
        f"How much of the {t['label']} is marked reimbursable?",
        f"What's the total of reimbursable charges from the {t['label']}?",
        f"How much should we be getting paid back for the {t['label']}?",
        f"Total reimbursable spend on {t['person']}'s {t['label']}?",
    ])  # fmt: skip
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
            f"How much more did we spend on {word} in {_mname(big)} than in {_mname(small)}?",
            [big, small],
        )
    else:
        q, order = (
            f"How much less did we spend on {word} in {_mname(small)} than in {_mname(big)}?",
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
    q = rng.choice([
        f"How much was the {mg} charge on {_md(d)}?",
        f"What did we pay {mg} on {_md(d)}?",
        f"I see a {mg} charge from {_md(d)}. What was the amount?",
        f"Find our {mg} transaction on {_md(d)} and tell me how much it was.",
    ])  # fmt: skip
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
    q = rng.choice([
        f"Set the {ln['item']} budget to {_money(new)}.",
        f"Change our {ln['item']} target to {_money(new)} a month.",
        f"Can you make the {ln['item']} line {_money(new)}?",
        f"Update {ln['item']} so the monthly target is {_money(new)}.",
    ])  # fmt: skip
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
    q = rng.choice([
        f"Always file {mg} under {cat}, {sub}.",
        f"Make a rule so every {mg} charge is categorized as {cat} / {sub}.",
        f"From now on, {mg} should count as {cat} ({sub}).",
        f"Create a rule: {mg} goes to {cat}, subcategory {sub}.",
    ])  # fmt: skip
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
    q = rng.choice([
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
    q = rng.choice([
        f"Move the {mg} charge from {_md(d)} to {cat} / {sub}.",
        f"The {mg} charge on {_md(d)} should be {cat}, {sub}. Fix it.",
        f"Recategorize our {_md(d)} {mg} transaction as {cat} ({sub}).",
        f"That {mg} charge on {_md(d)} is miscategorized; it belongs in {cat}, {sub}.",
    ])  # fmt: skip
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
    q = rng.choice([
        f"Mark the Travel charges from the {t['label']} as reimbursable.",
        f"{t['person']}'s employer is covering the {t['label']}. Flag the travel charges as reimbursable.",
        f"Please mark all the Travel-category transactions during the {t['label']} reimbursable.",
        f"Flag the travel spend from the {t['label']} so it's excluded from household spend.",
    ])  # fmt: skip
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


def write_tasks(path: str | Path, tasks: list[dict]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in tasks))
