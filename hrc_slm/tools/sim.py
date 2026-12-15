"""Executes the 10 agent tools (and v3's sum_transactions) against a synthetic household state (see household.py).

HouseholdSim(state, today=None).execute(tool_name, arguments) returns a JSON-serializable dict. Errors (unknown
tool, arguments that violate the tool's JSON schema, unknown ids or categories) come back as {"error": "..."}.
Write tools mutate this sim's own deep copy of the state and report what changed. Report-card numbers come from
hrc_slm.tools.grading, the port of HRC's grade.ts.
"""

from __future__ import annotations

import calendar
import copy
import re
from datetime import date
from typing import Any

from hrc_slm.taxonomy import CATEGORIES
from hrc_slm.tools.grading import grade, r2
from hrc_slm.tools.household import month_bounds, owed
from hrc_slm.tools.schema import TOOLS_BY_NAME

PROMO_ALERT_DAYS = 60
OVER_PACE = 1.02
_LINE_KEYS = ("item", "kind", "target", "graded_target", "actual", "txns", "ratio", "grade", "delta", "relief", "adjusted", "grade_adjusted", "projected")  # fmt: skip
_TYPES = {
    "string": str,
    "integer": int,
    "number": (int, float),
    "array": list,
    "null": type(None),
    "object": dict,
}


def validate(value: Any, schema: dict, path: str = "arguments") -> str | None:
    """Minimal JSON-Schema check covering the keywords schema.py uses. Returns an error message or None."""
    t = schema.get("type")
    if t:
        names = t if isinstance(t, list) else [t]
        ok = any(
            isinstance(value, _TYPES[n]) and not (isinstance(value, bool) and n != "boolean") for n in names
        )
        if not ok:
            return f"{path} must be of type {'/'.join(names)}"
    if isinstance(value, dict):
        props = schema.get("properties", {})
        for k in schema.get("required", []):
            if k not in value:
                return f"missing required argument '{k}'"
        for k, v in value.items():
            if k not in props:
                if schema.get("additionalProperties") is False:
                    return f"unexpected argument '{k}'"
                continue
            if err := validate(v, props[k], f"'{k}'"):
                return err
    if isinstance(value, str):
        if len(value) < schema.get("minLength", 0):
            return f"{path} must not be empty"
        if "pattern" in schema and not re.search(schema["pattern"], value):
            return f"{path} must match {schema['pattern']}"
        if "enum" in schema and value not in schema["enum"]:
            return f"{path} must be one of {schema['enum']}"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            return f"{path} must be >= {schema['minimum']}"
        if "maximum" in schema and value > schema["maximum"]:
            return f"{path} must be <= {schema['maximum']}"
    if isinstance(value, list):
        if len(value) < schema.get("minItems", 0):
            return f"{path} needs at least {schema['minItems']} item(s)"
        if len(value) > schema.get("maxItems", 10**9):
            return f"{path} allows at most {schema['maxItems']} items"
        for i, v in enumerate(value):
            if "items" in schema and (err := validate(v, schema["items"], f"{path}[{i}]")):
                return err
    return None


def sum_result(lookup: dict[str, dict], ids: list[str]) -> dict:
    """The sum_transactions result for ids. lookup maps a transaction id to {id, date, merchant, amount}. Unknown ids
    go to missing_ids and are not summed; a repeated id counts once. total keeps the sign of the amounts
    (spending is negative), rounded to cents."""
    items, missing = [], []
    for i in dict.fromkeys(ids):
        row = lookup.get(i)
        if row is None:
            missing.append(i)
        else:
            items.append({"id": i, "date": row["date"], "merchant": row["merchant"], "amount": row["amount"]})
    return {
        "count": len(items),
        "total": r2(sum(x["amount"] for x in items)),
        "missing_ids": missing,
        "items": items,
    }


class HouseholdSim:
    def __init__(self, state: dict, today: str | None = None):
        self.state = copy.deepcopy(state)
        self.today = today or self.state["today"]
        self.calls: list[dict] = []  # every execute(): {name, arguments, result}

    # --- dispatch -----------------------------------------------------------------------------
    def execute(self, tool_name: str, arguments: dict | None = None) -> dict:
        args = {} if arguments is None else arguments
        tool = TOOLS_BY_NAME.get(tool_name)
        if tool is None:
            result: dict = {"error": f"unknown tool '{tool_name}'"}
        elif not isinstance(args, dict):
            result = {"error": "arguments must be an object"}
        elif err := validate(args, tool["input_schema"]):
            result = {"error": err}
        else:
            try:
                result = getattr(self, f"_{tool_name}")(**args)
            except ValueError as e:
                result = {"error": str(e)}
        self.calls.append({"name": tool_name, "arguments": args, "result": result})
        return result

    # --- helpers ------------------------------------------------------------------------------
    @property
    def rows(self) -> list[dict]:
        return self.state["transactions"]

    @property
    def settings(self) -> dict:
        return self.state["settings"]

    @property
    def budget(self) -> list[dict]:
        return self.state["budget"]

    def _report(self, period: str | None) -> dict:
        today = date.fromisoformat(self.today)
        cur = self.today[:7]
        period = period or cur
        start, end = month_bounds(period)
        if period == cur:
            as_of, prorate = self.today, today.day / calendar.monthrange(today.year, today.month)[1]
        else:
            as_of, prorate = end, 1.0
        ledger = [r for r in self.rows if start <= r["date"] <= min(end, self.today)]
        balances = [
            {
                "account_id": a["id"],
                "name": a["name"],
                "kind": "credit",
                "start": owed(self.state, a["id"], _prev_day(start)),
                "now": owed(self.state, a["id"], min(as_of, self.today)),
            }
            for a in self.state["accounts"]
            if a["kind"] == "credit"
        ]
        ctx = {
            "as_of": as_of,
            "prorate": prorate,
            "net_refunds": self.settings["netRefunds"],
            "balances": balances,
        }
        res = grade(ledger, self.budget, ctx)
        res["period"], res["as_of"] = period, as_of
        return res

    def debt_balance(self, d: dict) -> float:
        if d["kind"] == "card":
            acct = next((a for a in self.state["accounts"] if a["last4"] == d["last4"]), None)
            if acct:
                return owed(self.state, acct["id"], self.today)
        return float(d.get("balance") or 0)

    def effective_apr(self, d: dict) -> float:
        if d.get("promoApr") is not None and d.get("promoEnds") and d["promoEnds"] > self.today:
            return float(d["promoApr"])
        return float(d["apr"] or 0)

    def debt_plan(self) -> dict:
        items = []
        for d in self.settings["debts"]:
            items.append(
                {
                    "name": d["name"],
                    "kind": d["kind"],
                    "balance": self.debt_balance(d),
                    "apr": d["apr"],
                    "effective_apr": self.effective_apr(d),
                    "promo_apr": d.get("promoApr"),
                    "promo_ends": d.get("promoEnds"),
                    "minimum_only": bool(d.get("minimumOnly")),
                    "monthly_payment": d.get("monthlyPayment"),
                }
            )
        extra = sorted(
            (i for i in items if not i["minimum_only"]), key=lambda i: (-i["effective_apr"], i["balance"])
        )
        minimum = [i for i in items if i["minimum_only"]]
        order = [{"rank": n + 1, **i} for n, i in enumerate(extra + minimum)]
        debt_line = next((ln for ln in self.budget if ln["kind"] == "debt"), None)
        return {
            "order": order,
            "total_card_balance": r2(sum(i["balance"] for i in items if i["kind"] == "card")),
            "planned_pace": debt_line["target"] if debt_line else None,
            "note": "Pay the minimum everywhere; extra dollars go to the first entry that is not minimum-only.",
        }

    def left_to_spend(self, rc: dict | None = None) -> dict:
        rc = rc or self._report(None)
        today = date.fromisoformat(self.today)
        dim = calendar.monthrange(today.year, today.month)[1]
        days_left = dim - today.day + 1
        room = r2(
            sum(max(0.0, x["target"] - (x["actual"] or 0)) for x in rc["lines"] if x["kind"] == "spend")
        )
        return {
            "month": room,
            "this_week": r2(room * min(7, days_left) / days_left),
            "days_left_in_month": days_left,
            "basis": "unspent target on spend lines, spread evenly over the days left",
        }

    # --- read tools ---------------------------------------------------------------------------
    def _get_report_card(self, period: str | None = None) -> dict:
        rc = self._report(period)
        return {
            "period": rc["period"],
            "as_of": rc["as_of"],
            "overall": rc["overall"],
            "lines": [{k: x[k] for k in _LINE_KEYS} for x in rc["lines"]],
            "headline": rc["headline"],
        }

    def _get_dashboard(self) -> dict:
        rc = self._report(None)
        alerts = []
        for x in rc["lines"]:
            if x["kind"] == "spend" and x["ratio"] is not None and x["ratio"] > OVER_PACE:
                alerts.append({"level": "warn", "title": f"{x['item']}: {x['delta']:.2f} over plan so far"})
        today = date.fromisoformat(self.today)
        for d in self.settings["debts"]:
            ends = d.get("promoEnds")
            if ends and 0 <= (date.fromisoformat(ends) - today).days <= PROMO_ALERT_DAYS:
                alerts.append({"level": "urgent", "title": f"{d['name']}: promo APR ends {ends}"})
        n_unc = sum(1 for r in self.rows if r["category"] == "Uncategorized")
        if n_unc:
            alerts.append({"level": "info", "title": f"{n_unc} transactions need review"})
        return {
            "today": self.today,
            "period": rc["period"],
            "alerts": alerts,
            "left_to_spend": self.left_to_spend(rc),
            "debt_plan": self.debt_plan(),
        }

    def _search_transactions(self, start=None, end=None, merchant=None, category=None, min_amount=None, max_amount=None, limit=500) -> dict:  # fmt: skip
        needle = merchant.lower() if merchant else None
        out = []
        for r in self.rows:
            if (start and r["date"] < start) or (end and r["date"] > end) or r["date"] > self.today:
                continue
            if category is not None and r["category"] != category:
                continue
            if needle and needle not in f"{r['description']} {r['merchant_group']}".lower():
                continue
            a = abs(r["amount"])
            if (min_amount is not None and a < min_amount) or (max_amount is not None and a > max_amount):
                continue
            out.append(r)
        out.sort(key=lambda r: (r["date"], r["id"]), reverse=True)
        shown = out[:limit]
        return {
            "count": len(shown),
            "total_matches": len(out),
            "transactions": [
                {
                    "id": r["id"],
                    "date": r["date"],
                    "description": r["description"],
                    "merchant": r["merchant_group"],
                    "amount": r["amount"],
                    "category": r["category"],
                    "subcategory": r["subcategory"],
                    "kind": r["kind"],
                    "account": r["account_name"],
                    "reimbursable": r["reimbursable"],
                }
                for r in shown
            ],
        }

    def _sum_transactions(self, ids: list[str]) -> dict:
        lookup = {
            r["id"]: {
                "id": r["id"],
                "date": r["date"],
                "merchant": r["merchant_group"],
                "amount": r["amount"],
            }
            for r in self.rows
            if r["date"] <= self.today  # search never shows future rows, so neither does the sum
        }
        return sum_result(lookup, ids)

    def _get_budget(self) -> dict:
        keys = ("item", "kind", "target", "prorated", "match", "expected_day", "donor", "relief_recipient", "personal_funded_by", "subtotal_of")  # fmt: skip
        return {"lines": [{k: ln[k] for k in keys} for ln in self.budget]}

    def _get_plan(self) -> dict:
        s = self.settings
        return {
            "today": self.today,
            "decisions": s["decisions"],
            "debts": [{**d, "balance": self.debt_balance(d)} for d in s["debts"]],
            "trips": s["trips"],
            "goals": s["goals"],
            "personal_allowances": s["personalAllowances"],
            "card_owners": s["cardOwners"],
        }

    def _list_categories(self) -> dict:
        return {"categories": [{"name": c, "subcategories": list(s)} for c, s in CATEGORIES.items()]}

    # --- write tools --------------------------------------------------------------------------
    def _overall(self) -> dict:
        o = self._report(None)["overall"]
        return {
            "gpa": o["gpa"],
            "grade": o["grade"],
            "gpa_adjusted": o["gpa_adjusted"],
            "grade_adjusted": o["grade_adjusted"],
        }

    @staticmethod
    def _check_category(category: str, subcategory: str | None) -> None:
        if category not in CATEGORIES:
            raise ValueError(f"unknown category '{category}'; call list_categories for valid names")
        if subcategory is not None and subcategory not in CATEGORIES[category]:
            raise ValueError(f"unknown subcategory '{subcategory}' for category '{category}'")

    def _set_budget_target(self, item: str, target: float) -> dict:
        line = next((ln for ln in self.budget if ln["item"] == item), None)
        if line is None:
            raise ValueError(f"no budget line named '{item}'; call get_budget for exact names")
        if line["kind"] == "subtotal":
            raise ValueError(f"'{item}' is a subtotal; its target is the sum of its members")
        before = self._overall()
        old = line["target"]
        line["target"] = float(target)
        return {"item": item, "old_target": old, "new_target": float(target), "overall_before": before, "overall_after": self._overall()}  # fmt: skip

    def _categorize_transaction(self, id: str, category: str, subcategory: str | None = None) -> dict:
        row = next((r for r in self.rows if r["id"] == id), None)
        if row is None:
            raise ValueError(f"no transaction with id '{id}'")
        self._check_category(category, subcategory)
        old = {"category": row["category"], "subcategory": row["subcategory"]}
        row["category"], row["subcategory"] = category, subcategory
        return {
            "id": id,
            "description": row["description"],
            "old": old,
            "new": {"category": category, "subcategory": subcategory},
        }

    def _create_rule(
        self, pattern: str, category: str, field: str = "description", subcategory: str | None = None
    ) -> dict:
        try:
            rx = re.compile(pattern, re.IGNORECASE)
        except re.error as e:
            raise ValueError(f"invalid regex: {e}") from e
        self._check_category(category, subcategory)
        key = {"description": "description", "merchant": "merchant_group", "counterparty": "counterparty", "issuer_category": "issuer_category"}[field]  # fmt: skip
        hit = [r for r in self.rows if r.get(key) and rx.search(r[key])]
        for r in hit:
            r["category"], r["subcategory"] = category, subcategory
        rule = {"id": f"R{len(self.state['rules']) + 1}", "pattern": pattern, "field": field, "category": category, "subcategory": subcategory}  # fmt: skip
        self.state["rules"].append(rule)
        return {"rule": rule, "transactions_updated": len(hit), "updated_ids": [r["id"] for r in hit[:50]]}

    def _mark_reimbursable(self, ids: list[str]) -> dict:
        by_id = {r["id"]: r for r in self.rows}
        found = [by_id[i] for i in dict.fromkeys(ids) if i in by_id]
        if not found:
            raise ValueError("none of the given ids match a transaction")
        for r in found:
            r["reimbursable"] = True
        return {
            "marked": [r["id"] for r in found],
            "not_found": [i for i in dict.fromkeys(ids) if i not in by_id],
            "total_amount": r2(sum(abs(r["amount"]) for r in found)),
        }


def _prev_day(iso: str) -> str:
    return date.fromordinal(date.fromisoformat(iso).toordinal() - 1).isoformat()
