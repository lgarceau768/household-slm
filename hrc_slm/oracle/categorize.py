"""Rule/map/builtin categorizer, ported from HRC pipeline/categorize.ts.

The TS class reads rules, the category map and overrides from SQLite; here they are constructor arguments.
Rule rows are dicts with the rules-table columns, map rows have merchant_clean/merchant_group/category/subcategory,
overrides are dicts keyed by txn_id. A transaction is a dict with id, description, counterparty, issuer_category,
amount and account_kind.
"""

import re
from typing import Any

from hrc_slm.oracle.normalize import ISSUER_FALLBACK, clean_merchant, detect_kind


def _compile(pattern: str) -> re.Pattern[str] | None:
    # The TS version skips rules whose pattern is not a valid RegExp.
    try:
        return re.compile(pattern, re.IGNORECASE)
    except re.error:
        return None


def _first(*values: Any) -> Any:
    """JS "a ?? b ?? ...": the first value that is not None."""
    for v in values:
        if v is not None:
            return v
    return None


class Categorizer:
    def __init__(
        self,
        rules: list[dict[str, Any]] | None = None,
        category_map: list[dict[str, Any]] | None = None,
        overrides: list[dict[str, Any]] | None = None,
    ) -> None:
        # Only enabled rules, ordered by priority then id (the SQL does this in the TS version).
        enabled = [r for r in (rules or []) if r.get("enabled", 1)]
        ordered = sorted(enabled, key=lambda r: (r["priority"], r["id"]))
        self.rules: list[tuple[dict[str, Any], re.Pattern[str]]] = []
        for r in ordered:
            rx = _compile(r["pattern"])
            if rx is not None:
                self.rules.append((r, rx))
        self.map: dict[str, dict[str, Any]] = {}
        for m in category_map or []:
            self.map[m["merchant_clean"]] = m
        self.keys_by_length = sorted(self.map, key=len, reverse=True)
        self.overrides = {o["txn_id"]: o for o in (overrides or [])}

    def lookup_map(self, mc: str) -> dict[str, Any] | None:
        exact = self.map.get(mc)
        if exact:
            return exact
        # Fuzzy: a stable prefix ("HARRIS TEETER" covers "HARRIS TEETER 0123 CHARLOTTE"), longest key first.
        for k in self.keys_by_length:
            if len(k) >= 5 and mc.startswith(k + " "):
                return self.map[k]
        for k in self.keys_by_length:
            if len(mc) >= 6 and k.startswith(mc + " "):
                return self.map[k]
        return None

    def _rule_for(self, t: dict[str, Any], merchant_clean: str) -> dict[str, Any] | None:
        direction = "out" if t["amount"] < 0 else "in"
        for r, rx in self.rules:
            ak = r.get("account_kind")
            if ak and ak != t["account_kind"] and not (ak == "depository" and t["account_kind"] != "credit"):
                continue
            if r.get("direction") and r["direction"] != direction:
                continue
            field = r["field"]
            if field == "merchant":
                subject = merchant_clean
            elif field == "issuer_category":
                subject = t.get("issuer_category") or ""
            elif field == "counterparty":
                subject = t.get("counterparty") or ""
            else:
                subject = t["description"]
            if rx.search(subject):
                return r
        return None

    @staticmethod
    def _merchant_clean(t: dict[str, Any]) -> str:
        use_cp = bool(t.get("counterparty")) and t["account_kind"] != "credit"
        return clean_merchant(t["counterparty"] if use_cp else t["description"])

    def first_rule_id(self, t: dict[str, Any]) -> int | None:
        rule = self._rule_for(t, self._merchant_clean(t))
        return rule["id"] if rule else None

    def categorize(self, t: dict[str, Any]) -> dict[str, Any]:
        mc = self._merchant_clean(t)
        res: dict[str, Any] = {
            "merchant_clean": mc,
            "kind": "spend",
            "category": None,
            "subcategory": None,
            "merchant_group": None,
            "category_source": "none",
        }
        rule = self._rule_for(t, mc)
        builtin = detect_kind(t["description"], t["amount"], t["account_kind"], t.get("issuer_category"))
        res["kind"] = _first(rule.get("kind") if rule else None, builtin["kind"])

        if rule and rule.get("category"):
            res.update(
                category=rule["category"],
                subcategory=rule.get("subcategory"),
                merchant_group=_first(rule.get("merchant_group"), mc),
                category_source=f"rule:{rule['id']}",
            )
        elif builtin.get("category") and res["kind"] == builtin["kind"]:
            res.update(
                category=builtin["category"],
                subcategory=builtin.get("subcategory"),
                merchant_group=_first(builtin.get("group"), mc),
                category_source="builtin",
            )
        elif res["kind"] in ("payment", "transfer"):
            res.update(
                category="Transfers & Payments",
                subcategory="Card payment" if res["kind"] == "payment" else "Internal transfer",
                merchant_group="Transfer",
                category_source="builtin",
            )
        if not res["category"] and res["kind"] != "income":
            m = self.lookup_map(mc)
            if m:
                res.update(
                    category=m["category"],
                    subcategory=m.get("subcategory"),
                    merchant_group=_first(m.get("merchant_group"), mc),
                    category_source="map",
                )
        if not res["category"] and t.get("issuer_category"):
            hit = None
            for p in t["issuer_category"].lower().split("|"):
                hit = ISSUER_FALLBACK.get(p.strip())
                if hit:
                    break
            if hit:
                res.update(category=hit[0], subcategory=hit[1], merchant_group=mc, category_source="issuer")
        if not res["category"] and res["kind"] == "income":
            res.update(category="Income & Credits", merchant_group=mc, category_source="builtin")
        # CAT-01: vape/tobacco shops are Personal Care, whatever older map rows say.
        if res["subcategory"] == "Vape & tobacco":
            res["category"] = "Personal Care"

        o = self.overrides.get(t["id"])
        if o:
            if o.get("kind"):
                res["kind"] = o["kind"]
            if o.get("category"):
                res["category"] = o["category"]
                res["subcategory"] = o.get("subcategory")
                res["category_source"] = "override"
            if o.get("merchant_group"):
                res["merchant_group"] = o["merchant_group"]
        if not res["merchant_group"]:
            res["merchant_group"] = mc
        return res
