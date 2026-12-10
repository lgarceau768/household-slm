"""Port of HRC's report-card maths (`apps/server/src/grading/grade.ts`) over plain dicts.

ratio = actual / prorated target; A <= 0.85, B <= 1.00 (grace to 1.02), C <= 1.15, D <= 1.40, else F.
GPA is weighted by each line's full monthly target. The relief pool (personal allowances not already committed,
the buffer and unused room in donor lines) is spread over overrun recipient lines, worst ratio first.
Bills are only graded once paid. Parity with the TypeScript original is checked by tests/test_grading.py.

Inputs
  ledger: rows with id, date, account_id, account_kind, account_name, kind, amount (signed), merchant_group,
          category, subcategory, one_off, reimbursable.
  budget: lines with position, item, target, kind, prorated, match ({categories, subcategories, merchantGroups}),
          donor, relief_recipient, expected_day, personal_funded_by, subtotal_of, active.
  ctx:    as_of (YYYY-MM-DD), prorate, net_refunds, balances (credit accounts: account_id, name, kind, start, now).
"""

from __future__ import annotations

import math
from typing import Any

GRADE_BANDS = [(0.85, "A"), (1.0, "B"), (1.15, "C"), (1.4, "D")]
GPA_POINTS = {"A": 4, "B": 3, "C": 2, "D": 1, "F": 0}
GRACE = 1.02
_MEASURED_KINDS = ("spend", "bill", "info")


def js_round(x: float) -> float:
    """JavaScript Math.round (half rounds up), not Python's banker's rounding."""
    if math.isinf(x) or math.isnan(x):
        return x
    return math.floor(x + 0.5)


def r2(n: float) -> float:
    return js_round(n * 100) / 100


def r4(n: float) -> float:
    return js_round(n * 10000) / 10000


def grade_for(ratio: float) -> str:
    if ratio <= GRACE:
        return "A" if ratio <= GRADE_BANDS[0][0] else "B"
    for cap, letter in GRADE_BANDS:
        if ratio <= cap:
            return letter
    return "F"


def letter_for_gpa(gpa: float | None) -> str | None:
    if gpa is None:
        return None
    for letter, lo in (("A", 3.5), ("B", 2.5), ("C", 1.5), ("D", 0.5)):
        if gpa >= lo:
            return letter
    return "F"


def _div(a: float, b: float) -> float:
    if b == 0:
        return math.inf if a > 0 else (-math.inf if a < 0 else math.nan)
    return a / b


def _score(line: dict, row: dict) -> int:
    m = line.get("match") or {}
    if row.get("merchant_group") in (m.get("merchantGroups") or []):
        return 3
    if row.get("subcategory") and row["subcategory"] in (m.get("subcategories") or []):
        return 2
    if row.get("category") and row["category"] in (m.get("categories") or []):
        return 1
    return 0


def _base(line: dict) -> dict:
    return {
        "item": line["item"],
        "kind": line["kind"],
        "target": line["target"],
        "graded_target": None,
        "actual": None,
        "txns": 0,
        "measured": False,
        "ratio": None,
        "grade": None,
        "delta": None,
        "one_off": 0,
        "ratio_ex_one_off": None,
        "grade_ex_one_off": None,
        "relief": 0,
        "adjusted": None,
        "grade_adjusted": None,
        "projected": None,
        "exhausted_on": None,
        "subtotal": line["kind"] == "subtotal",
        "donor": bool(line.get("donor")),
        "relief_recipient": bool(line.get("relief_recipient")),
    }


def grade(ledger: list[dict], budget: list[dict], ctx: dict) -> dict[str, Any]:
    """Compute the report card. Returns overall, lines, headline and debt_by_account."""
    prorate = ctx["prorate"]
    lines = sorted((ln for ln in budget if ln.get("active", True)), key=lambda ln: ln["position"])
    first_by_item: dict[str, dict] = {}
    for ln in lines:
        first_by_item.setdefault(ln["item"], ln)

    def is_spend(r: dict) -> bool:
        return r["kind"] == "spend" or (bool(ctx.get("net_refunds")) and r["kind"] == "refund")

    spend_all = [{**r, "out": -r["amount"]} for r in ledger if is_spend(r)]
    reimb = [r for r in spend_all if r.get("reimbursable")]
    hh = [r for r in spend_all if not r.get("reimbursable")]

    matchable = [ln for ln in lines if ln["kind"] in _MEASURED_KINDS]
    assigned: dict[str, list[dict]] = {}
    unassigned_rows: list[dict] = []
    for r in hh:
        best, best_score = None, 0
        for ln in matchable:
            s = _score(ln, r)
            if s > best_score:
                best, best_score = ln, s
        if best:
            assigned.setdefault(best["item"], []).append(r)
        else:
            unassigned_rows.append(r)

    as_of_day = int(ctx["as_of"][8:10])
    results: list[dict] = []
    for ln in lines:
        res = _base(ln)
        rows = assigned.get(ln["item"], [])
        if ln["kind"] in _MEASURED_KINDS:
            res["actual"] = r2(sum(r["out"] for r in rows))
            res["txns"] = len(rows)
            res["one_off"] = r2(sum(r["out"] for r in rows if r.get("one_off")))
            running = 0.0
            for r in sorted(rows, key=lambda x: x["date"]):
                running += r["out"]
                if ln["target"] > 0 and running > ln["target"]:
                    res["exhausted_on"] = r["date"]
                    break
            if ln["kind"] == "spend":
                res["measured"] = True
            elif ln["kind"] == "bill":
                due_later = ln.get("expected_day") is not None and as_of_day < ln["expected_day"]
                if not rows or due_later and res["actual"] < ln["target"] * 0.8:
                    pass
                else:
                    res["measured"] = True
        results.append(res)

    # debt: net reduction across credit cards
    debt_line = next((ln for ln in lines if ln["kind"] == "debt"), None)
    by_acct: dict[str, dict] = {}

    def acct(aid: str, name: str) -> dict:
        return by_acct.setdefault(
            aid,
            {
                "name": name,
                "charges": 0.0,
                "payments": 0.0,
                "credits": 0.0,
                "net_change": 0.0,
                "balance_start": None,
                "balance_now": None,
            },
        )

    for r in ledger:
        if r.get("account_kind") != "credit":
            continue
        a = acct(r["account_id"], r["account_name"])
        if r["amount"] < 0:
            a["charges"] += -r["amount"]
        elif r["kind"] == "payment":
            a["payments"] += r["amount"]
        else:
            a["credits"] += r["amount"]
    for b in ctx.get("balances") or []:
        if b.get("kind") == "credit":
            a = acct(b["account_id"], b["name"])
            a["balance_start"], a["balance_now"] = b.get("start"), b.get("now")
    for a in by_acct.values():
        a["charges"], a["payments"], a["credits"] = r2(a["charges"]), r2(a["payments"]), r2(a["credits"])
        a["net_change"] = r2(a["payments"] + a["credits"] - a["charges"])
    accts = list(by_acct.values())
    real_balances = bool(accts) and all(
        a["balance_start"] is not None and a["balance_now"] is not None for a in accts
    )
    if real_balances:
        debt_net = r2(sum(a["balance_start"] - a["balance_now"] for a in accts))
    else:
        debt_net = r2(sum(a["net_change"] for a in accts))
    payments_made = r2(sum(a["payments"] for a in accts))
    new_charges = r2(sum(a["charges"] for a in accts))
    if debt_line:
        res = next(x for x in results if x["item"] == debt_line["item"])
        tgt = r2(debt_line["target"] * (prorate if debt_line.get("prorated") else 1))
        res["actual"], res["graded_target"], res["measured"] = debt_net, tgt, True
        ratio = _div(debt_net, tgt) if debt_net > 0 else -99
        res["ratio"] = r4(ratio)
        res["grade"] = grade_for(1 / ratio if debt_net > 0 else 99)
        res["delta"] = r2(debt_net - tgt)

    # grade spend / bill lines
    for res in results:
        ln = first_by_item[res["item"]]
        if res["kind"] == "debt" or not res["measured"] or res["actual"] is None or not ln["target"]:
            continue
        tgt = ln["target"] * (prorate if ln.get("prorated") else 1)
        res["graded_target"] = r2(tgt)
        ratio = _div(res["actual"], tgt)
        res["ratio"] = r4(ratio)
        res["grade"] = grade_for(ratio)
        res["delta"] = r2(res["actual"] - tgt)
        if ln.get("prorated") and prorate > 0:
            res["projected"] = r2(res["actual"] / prorate)
        if res["one_off"]:
            ex = _div(res["actual"] - res["one_off"], tgt)
            res["ratio_ex_one_off"] = r4(ex)
            res["grade_ex_one_off"] = grade_for(ex)

    # subtotals
    for res in (x for x in results if x["subtotal"]):
        ln = first_by_item[res["item"]]
        members = [x for x in results if x["item"] in (ln.get("subtotal_of") or [])]
        res["actual"] = r2(sum((m["actual"] or 0) for m in members))
        res["txns"] = sum(m["txns"] for m in members)
        res["target"] = sum(m["target"] for m in members)
        tgt = res["target"] * (prorate if ln.get("prorated") else 1)
        if tgt > 0:
            res["measured"] = True
            res["graded_target"] = r2(tgt)
            res["ratio"] = r4(res["actual"] / tgt)
            res["grade"] = grade_for(res["actual"] / tgt)
            res["delta"] = r2(res["actual"] - tgt)
            res["projected"] = r2(res["actual"] / prorate) if ln.get("prorated") and prorate > 0 else None

    # an empty ledger would otherwise score every spend line an A
    if not ledger:
        for res in results:
            res["grade"] = res["grade_adjusted"] = res["ratio"] = None

    def gpa_of(key: str) -> float | None:
        g = [x for x in results if x[key] and not x["subtotal"]]
        w = sum(x["target"] for x in g)
        return r2(sum(GPA_POINTS[x[key]] * x["target"] for x in g) / w) if w else None

    gpa = gpa_of("grade")

    # relief pool
    personal_pool: dict[str, float] = {}
    for ln in (x for x in lines if x["kind"] == "personal"):
        person = ln.get("personal_funded_by") or ln["item"]
        committed = 0.0
        for x in results:
            y = first_by_item[x["item"]]
            if y["kind"] == "info" and y.get("personal_funded_by") == person:
                committed += x["actual"] or 0
        allowance = ln["target"] * prorate
        label = f"{person} personal{' (after committed charges)' if committed else ''}"
        personal_pool[label] = r2(max(0, allowance - committed))
    buffer_amt = r2(sum(ln["target"] * prorate for ln in lines if ln["kind"] == "buffer"))
    surplus = {
        f"Unused: {x['item']}": r2(-x["delta"])
        for x in results
        if x["donor"] and x["delta"] is not None and x["delta"] < 0
    }
    sources: dict[str, float] = {
        **personal_pool,
        **({"Buffer / misc": buffer_amt} if buffer_amt else {}),
        **surplus,
    }
    pool_total = 0.0
    for v in sources.values():
        pool_total += v
    pool = r2(pool_total)
    overrun = sorted(
        (x for x in results if x["relief_recipient"] and x["delta"] is not None and x["delta"] > 0),
        key=lambda x: -(x["ratio"] or 0),
    )
    pot = pool
    for res in overrun:
        amt = min(pot, res["delta"])
        if amt <= 0:
            continue
        res["relief"] = r2(amt)
        pot = r2(pot - amt)
    for res in results:
        if res["grade"] and res["relief"]:
            res["adjusted"] = r2(res["actual"] - res["relief"])
            res["grade_adjusted"] = grade_for(res["adjusted"] / res["graded_target"])
        else:
            res["adjusted"] = res["actual"]
            res["grade_adjusted"] = res["grade"]
    if not ledger:
        for res in results:
            res["grade_adjusted"] = None
    gpa_adj = gpa_of("grade_adjusted")

    hh_total = r2(sum(r["out"] for r in hh))
    card_total = r2(sum(r["out"] for r in hh if r.get("account_kind") == "credit"))
    need = 0.0
    for x in overrun:
        need += x["delta"]
    return {
        "overall": {
            "gpa": gpa,
            "grade": letter_for_gpa(gpa),
            "gpa_adjusted": gpa_adj,
            "grade_adjusted": letter_for_gpa(gpa_adj),
            "relief_pool": pool,
            "relief_unused": pot,
            "relief_need": r2(need),
            "relief_sources": sources,
            "relief_order": [x["item"] for x in overrun],
            "lines_graded": sum(1 for x in results if x["grade"] and not x["subtotal"]),
            "lines_ungraded": sum(1 for x in results if not x["grade"] and not x["subtotal"]),
        },
        "lines": results,
        "headline": {
            "household_spend": hh_total,
            "card_spend": card_total,
            "projected_spend": r2(hh_total / prorate) if prorate > 0 else hh_total,
            "employer_covered": r2(sum(r["out"] for r in reimb)),
            "txn_count": len(hh),
            "payments_to_cards": payments_made,
            "new_charges": new_charges,
            "debt_net": debt_net,
            "debt_source": "balances" if real_balances else "ledger",
            "unassigned_total": r2(sum(r["out"] for r in unassigned_rows)),
        },
        "debt_by_account": by_acct,
    }
