"""Synthetic household generator: the state a simulated HRC instance holds.

Seed ranges (disjoint by construction, enforced by generate_household):
  train 0..99_999, dev 100_000..199_999, test 200_000..299_999.
Brands come from workstream 2's catalog, restricted to the split's own brands (sha256 bucket), and non-merchant
templates from the split's own template set, so no brand or template of a test household was seen in training.

State shape (JSON-serializable, camelCase where it mirrors HRC settings/budget):
  seed, split, today, settings{personalAllowances, cardOwners, cardAliases, decisions, debts, trips, goals,
  weeklyEnvelopes, netRefunds}, budget[lines], accounts[], transactions[rows], rules[].
A transaction row is already categorized, as the app would leave it after classification.
"""

from __future__ import annotations

import calendar
import functools
import math
import random
from datetime import date, timedelta
from typing import Any

from hrc_slm.synth.build import split_of, template_splits
from hrc_slm.synth.catalog import Brand, load_catalog
from hrc_slm.synth.nonmerchant import TEMPLATES, NMTemplate
from hrc_slm.synth.render import render_merchant, render_nonmerchant
from hrc_slm.tools.grading import grade, r2

SEED_RANGES = {
    "train": (0, 100_000),
    "dev": (100_000, 200_000),
    "test": (200_000, 300_000),
    "heldout": (300_000, 400_000),  # agent held-out test households: new seeds, test-split brands
}
# Brand/template catalog each split draws from. The held-out agent split has its own household seeds but reuses the
# test brand catalog, so no heldout merchant was seen in training either.
CATALOG_SPLIT = {"heldout": "test"}

PEOPLE = [
    "Alex",
    "Sam",
    "Jordan",
    "Taylor",
    "Morgan",
    "Casey",
    "Riley",
    "Jamie",
    "Avery",
    "Quinn",
    "Drew",
    "Reese",
]
CARD_FORMATS = {"capitalone-card": "Capital One", "chase-card": "Chase", "simplefin-credit": "Citi"}
DEP_FORMATS = {"truist-checking": "Truist", "sofi": "SoFi", "simplefin-depository": "Fifth Third"}
LANDLORD_WORDS = [
    "Maple Court", "Harbor View", "Oak Ridge", "Willow Creek", "Sunset Terrace", "Cedar Lane", "Birch Hollow",
    "Lakeside", "Stonebridge", "Park Place", "Ashford", "Brookside", "Fox Run", "Highland", "Ivy Row",
    "Magnolia", "Pinewood", "Riverside", "Summit Ridge", "Heron Point", "Elmwood", "Copper Hill",
]  # fmt: skip
LANDLORD_SUFFIX = ["Apartments", "Residences", "Property Mgmt", "Communities", "Lofts"]
CITIES = [
    "Denver",
    "Austin",
    "Chicago",
    "Seattle",
    "Atlanta",
    "Boston",
    "Phoenix",
    "Portland",
    "Nashville",
    "Dallas",
]
P2P_NAMES = ["MARIA GONZALEZ", "DEV PATEL", "CHRIS OKAFOR", "LENA HOFFMAN", "TOMAS RIVERA", "AIKO TANAKA"]
DECISIONS = [
    ("Debt", "Pay the highest-APR card first; every other card gets the minimum."),
    ("Debt", "The car loan gets the minimum payment only; the cards come first."),
    ("Spending", "Dining out stays under the monthly target; one nice dinner a month is fine."),
    ("Spending", "No new subscriptions without dropping an old one."),
    ("Travel", "Work trips go on the traveler's own card and are claimed back within two weeks."),
    ("Savings", "Move a fixed amount to savings right after the first paycheck of the month."),
    ("Housing", "Renew the lease only if rent rises less than 5%."),
    ("Groceries", "Warehouse club trips are monthly; weekly shops stay at the supermarket."),
    ("Insurance", "Shop auto insurance around every renewal."),
    ("Gifts", "Set a holiday gift budget in October and keep to it."),
]
LINE_POOL: list[tuple[str, str, dict]] = [
    ("Utilities", "bill", {"subcategories": ["Electric utility", "Water & sewer"]}),
    ("Internet & phone", "bill", {"subcategories": ["Internet", "Phone"]}),
    ("Transportation", "spend", {"categories": ["Transportation"]}),
    ("Health & fitness", "spend", {"categories": ["Health & Fitness"]}),
    ("Subscriptions", "bill", {"categories": ["Subscriptions & Software"]}),
    ("Insurance", "bill", {"categories": ["Insurance"]}),
    ("Shopping", "spend", {"categories": ["Shopping"]}),
    ("Entertainment", "spend", {"categories": ["Entertainment & Recreation"]}),
    ("Travel", "spend", {"categories": ["Travel"]}),
    ("Personal care", "spend", {"categories": ["Personal Care"]}),
    ("Pets", "spend", {"categories": ["Pets"]}),
    ("Gifts & giving", "spend", {"categories": ["Gifts"]}),
    ("Home & household", "spend", {"subcategories": ["Home goods", "Home improvement"]}),
]  # fmt: skip
RELIEF_LINES = {"Groceries", "Dining & bars", "Shopping", "Entertainment", "Travel"}


@functools.cache
def _brands(split: str) -> dict[tuple[str, str], list[Brand]]:
    idx: dict[tuple[str, str], list[Brand]] = {}
    for b in load_catalog().brands:
        if split_of(b.key) == split:
            idx.setdefault((b.category, b.subcategory), []).append(b)
    return idx


@functools.cache
def _templates(split: str) -> dict[str, list[NMTemplate]]:
    splits = template_splits()
    out: dict[str, list[NMTemplate]] = {}
    for t in TEMPLATES:
        if splits[t.id] == split:
            out.setdefault(t.id.split(":")[0], []).append(t)
    return out


def split_for_seed(seed: int) -> str:
    for s, (lo, hi) in SEED_RANGES.items():
        if lo <= seed < hi:
            return s
    raise ValueError(f"seed {seed} is outside every split range")


def month_bounds(period: str) -> tuple[str, str]:
    y, m = int(period[:4]), int(period[5:7])
    return f"{period}-01", f"{period}-{calendar.monthrange(y, m)[1]:02d}"


def add_months(period: str, k: int) -> str:
    y, m = int(period[:4]), int(period[5:7])
    i = y * 12 + (m - 1) + k
    return f"{i // 12:04d}-{i % 12 + 1:02d}"


def owed(state: dict, account_id: str, upto: str | None) -> float:
    """Credit-card balance owed after every row dated <= upto (None: all rows)."""
    acct = next(a for a in state["accounts"] if a["id"] == account_id)
    bal = acct["opening_balance"]
    for r in state["transactions"]:
        if r["account_id"] == account_id and (upto is None or r["date"] <= upto):
            bal -= r["amount"]
    return r2(bal)


class _Gen:
    def __init__(self, seed: int, split: str):
        self.seed, self.split = seed, CATALOG_SPLIT.get(split, split)
        self.rng = random.Random(f"hrc-household:{seed}")
        self.idx = _brands(self.split)
        self.tpl = _templates(self.split)
        self.rows: list[dict] = []

    # --- primitives ---------------------------------------------------------------------------
    def pick(self, category: str, subcats: list[str] | None = None) -> Brand | None:
        cands = [
            b
            for (c, s), bs in self.idx.items()
            if c == category and (subcats is None or s in subcats)
            for b in bs
        ]
        return self.rng.choice(cands) if cands else None

    def emit(self, acct: dict, d: date, **f: Any) -> dict:
        row = {
            "id": "",
            "date": d.isoformat(),
            "account_id": acct["id"],
            "account_name": acct["name"],
            "account_kind": acct["kind"],
            "description": f["description"],
            "counterparty": f.get("counterparty"),
            "issuer_category": f.get("issuer_category"),
            "merchant_group": f["merchant_group"],
            "brand": f.get(
                "brand"
            ),  # catalog brand name (ground truth for split audits; never shown by the sim)
            "amount": round(f["amount"], 2),
            "category": f["category"],
            "subcategory": f.get("subcategory"),
            "kind": f["kind"],
            "one_off": bool(f.get("one_off", False)),
            "reimbursable": bool(f.get("reimbursable", False)),
        }
        self.rows.append(row)
        return row

    def charge(
        self, acct: dict, brand: Brand, d: date, amount: float | None = None, refund: bool = False, **flags
    ):
        inp = render_merchant(brand, acct["issuer_format"], self.rng, refund)
        amt = inp["amount"] if amount is None else math.copysign(abs(amount), inp["amount"])
        one_off = flags.pop("one_off", abs(amt) > 250 and self.rng.random() < 0.5)
        return self.emit(
            acct,
            d,
            description=inp["description"],
            counterparty=inp["counterparty"],
            issuer_category=inp["issuer_category"],
            amount=amt,
            merchant_group=brand.merchant_group,
            brand=brand.brand,
            category=brand.category,
            subcategory=brand.subcategory,
            kind="refund" if refund else "spend",
            one_off=one_off,
            **flags,
        )

    def nonmerchant(self, acct: dict, family: str, d: date, amount: float, sign: int | None = None):
        kind = acct["kind"]
        cands = [
            t for t in self.tpl.get(family, []) if t.account_kind == kind and (sign is None or t.sign == sign)
        ]
        if not cands:
            return None
        tpl = self.rng.choice(cands)
        inp = render_nonmerchant(tpl, acct["issuer_format"], self.rng)
        return self.emit(
            acct,
            d,
            description=inp["description"],
            counterparty=inp["counterparty"],
            issuer_category=inp["issuer_category"],
            amount=math.copysign(abs(amount), inp["amount"]),
            merchant_group=tpl.group,
            category=tpl.category,
            subcategory=tpl.subcategory,
            kind=tpl.kind,
        )

    def landlord(self) -> str:
        while True:
            name = f"{self.rng.choice(LANDLORD_WORDS)} {self.rng.choice(LANDLORD_SUFFIX)}"
            if split_of(name) == self.split:
                return name

    # --- structure ----------------------------------------------------------------------------
    def make_accounts(self, people: list[str]) -> list[dict]:
        rng = self.rng
        kinds = ["checking"] * rng.choice([1, 1, 2]) + (["savings"] if rng.random() < 0.5 else [])
        kinds += ["credit"] * rng.choice([2, 2, 3])
        used: set[str] = set()
        accounts = []
        for i, sub in enumerate(kinds):
            last4 = f"{rng.randrange(10000):04d}"
            while last4 in used:
                last4 = f"{rng.randrange(10000):04d}"
            used.add(last4)
            fmts = CARD_FORMATS if sub == "credit" else DEP_FORMATS
            fmt = rng.choice(sorted(fmts))
            accounts.append(
                {
                    "id": f"acct{self.seed}-{i}",
                    "name": f"{fmts[fmt]} {'card' if sub == 'credit' else sub} ••{last4}",
                    "kind": "credit" if sub == "credit" else "depository",
                    "subtype": sub,
                    "last4": last4,
                    "owner": people[i % 2] if sub == "credit" else people[0],
                    "issuer_format": fmt,
                    "opening_balance": float(rng.randrange(800, 9000, 25)) if sub == "credit" else 0.0,
                }
            )
        return accounts


def _months(today: date, n: int) -> list[str]:
    cur = today.strftime("%Y-%m")
    return [add_months(cur, -k) for k in range(n - 1, -1, -1)]


def _gen_transactions(
    g: _Gen, accounts: list[dict], people: list[str], today: date, months: list[str]
) -> dict:
    rng = g.rng
    checking = [a for a in accounts if a["subtype"] == "checking"]
    savings = [a for a in accounts if a["subtype"] == "savings"]
    cards = [a for a in accounts if a["kind"] == "credit"]
    primary = checking[0]
    spend_accts = cards * 3 + checking
    cur = today.strftime("%Y-%m")
    info: dict[str, Any] = {}

    def day_in(period: str, lo: int, hi: int) -> date | None:
        y, m = int(period[:4]), int(period[5:7])
        hi = min(hi, calendar.monthrange(y, m)[1])
        d = date(y, m, min(rng.randint(lo, max(lo, hi)), hi))
        return d if d <= today else None

    def frac(period: str) -> float:
        return today.day / calendar.monthrange(today.year, today.month)[1] if period == cur else 1.0

    def count(lo: int, hi: int, period: str) -> int:
        return round(rng.randint(lo, hi) * frac(period))

    # fixed recurring items
    rent = round(rng.randrange(900, 2600, 25), 2)
    rent_day = rng.randint(1, 5)
    landlord = g.landlord()
    info["rent_day"], info["rent"] = rent_day, rent
    bills = []
    for subcats, cat, acct in [
        (["Electric utility"], "Housing", primary),
        (["Internet"], "Housing", primary),
        (["Phone"], "Housing", primary),
        (["Water & sewer"], "Housing", primary),
        (None, "Insurance", primary),
        (["Gym membership"], "Health & Fitness", rng.choice(cards)),
    ]:
        if rng.random() < 0.8:
            b = g.pick(cat, subcats)
            if b:
                bills.append((b, acct, rng.randint(3, 27), rng.uniform(*b.amount)))
    for _ in range(rng.randint(2, 5)):
        b = g.pick("Subscriptions & Software")
        if b:
            bills.append((b, rng.choice(cards), rng.randint(1, 28), rng.uniform(*b.amount)))
    pets = rng.random() < 0.4
    lifestyle = rng.uniform(0.7, 1.4)

    # paychecks, biweekly from each person's anchor
    for p in people:
        pay = round(rng.randrange(1800, 3600, 10) + rng.random() * 90, 2)
        d = date.fromisoformat(f"{months[0]}-01") + timedelta(days=rng.randint(0, 13))
        while d <= today:
            g.nonmerchant(primary, "payroll", d, pay * rng.uniform(0.99, 1.01), sign=1)
            d += timedelta(days=14)

    for period in months:
        y, m = int(period[:4]), int(period[5:7])
        d = date(y, m, rent_day)
        if d <= today:
            style = rng.choice(["{L} RENT PAYMENT", "ACH DEBIT {L} RENT", "{L} RESIDENT PMT"])
            g.emit(
                primary,
                d,
                description=style.format(L=landlord.upper()),
                counterparty=landlord if primary["issuer_format"] != "sofi" else None,
                amount=-rent,
                merchant_group=landlord,
                category="Housing",
                subcategory="Rent",
                kind="spend",
            )
        for b, acct, day, base in bills:
            d = date(y, m, min(day, calendar.monthrange(y, m)[1]))
            if d <= today:
                g.charge(acct, b, d, amount=base * rng.uniform(0.94, 1.06))
        for _ in range(count(4, 8, period)):
            if b := g.pick("Groceries"):
                g.charge(rng.choice(spend_accts), b, day_in(period, 1, 31) or today)
        for _ in range(count(6, 16, period)):
            if b := g.pick("Dining & Bars"):
                g.charge(rng.choice(spend_accts), b, day_in(period, 1, 31) or today)
        for cat, lo, hi in [
            ("Transportation", 2, 6), ("Shopping", 2, 6), ("Entertainment & Recreation", 1, 4),
            ("Personal Care", 0, 2), ("Health & Fitness", 0, 2), ("Gifts", 0, 1), ("Travel", 0, 1),
            ("Pets", 1 if pets else 0, 3 if pets else 0), ("Medicinal plants", 0, 1), ("Loans", 0, 0),
        ]:  # fmt: skip
            for _ in range(count(lo, hi, period) if hi else 0):
                if b := g.pick(cat):
                    g.charge(rng.choice(spend_accts), b, day_in(period, 1, 31) or today)
        for _ in range(rng.randint(0, 1) if period != cur else 0):
            if b := g.pick(rng.choice(["Shopping", "Dining & Bars", "Subscriptions & Software"])):
                g.charge(rng.choice(cards), b, day_in(period, 5, 28) or today, refund=True)
        # savings
        for s in savings:
            d = day_in(period, 10, 28)
            if d:
                amt = rng.randrange(100, 800, 25)
                g.nonmerchant(primary, "transfer", d, amt, sign=-1)
                g.nonmerchant(s, "transfer", d, amt, sign=1)
            if d := day_in(period, 1, 28):
                g.nonmerchant(s, "interest_earned", d, rng.uniform(0.5, 9), sign=1)
    # a few rows the app could not classify (person-to-person payments)
    for _ in range(rng.choice([0, 0, 1, 2, 3, 5])):
        d = date.fromisoformat(f"{rng.choice(months[-3:])}-{rng.randint(1, 28):02d}")
        if d > today:
            continue
        name = rng.choice(P2P_NAMES)
        g.emit(
            primary,
            d,
            description=f"{rng.choice(['ZELLE PAYMENT TO', 'VENMO PAYMENT'])} {name}",
            amount=-round(rng.uniform(15, 220), 2),
            merchant_group="Person-to-person",
            category="Uncategorized",
            kind="spend",
        )
    # trips: charges on the traveler's own card
    trips = []
    n_trips = rng.choice([0, 1, 1, 2])
    for i in range(n_trips):
        person = rng.choice(people)
        card = next((a for a in cards if a["owner"] == person), cards[0])
        start = today - timedelta(days=rng.randint(10, 30 * (len(months) - 1) + 10))
        if start < date.fromisoformat(f"{months[0]}-01"):
            start = date.fromisoformat(f"{months[0]}-01") + timedelta(days=2)
        end = start + timedelta(days=rng.randint(2, 4))
        work = rng.random() < 0.85
        city = rng.choice(CITIES)
        trips.append(
            {
                "id": f"T{i + 1}",
                "person": person,
                "start": start.isoformat(),
                "end": end.isoformat(),
                "label": f"{city} {'work trip' if work else 'getaway'}",
                "work": work,
            }
        )
        paid_back = work and rng.random() < 0.5
        for cat, sub in [("Travel", ["Airfare"]), ("Travel", ["Lodging"]), ("Travel", ["Rental car"]),
                         ("Travel", ["Airport dining"]), ("Dining & Bars", None), ("Dining & Bars", None)]:  # fmt: skip
            if rng.random() < 0.8 and (b := g.pick(cat, sub)):
                g.charge(
                    card,
                    b,
                    start + timedelta(days=rng.randint(0, (end - start).days)),
                    reimbursable=paid_back,
                )
    if rng.random() < 0.25:
        s0 = today + timedelta(days=rng.randint(10, 80))
        trips.append(
            {
                "id": f"T{len(trips) + 1}",
                "person": rng.choice(people),
                "start": s0.isoformat(),
                "end": (s0 + timedelta(days=3)).isoformat(),
                "label": f"{rng.choice(CITIES)} work trip",
                "work": True,
            }
        )
    # card payments from checking, sized from the month's charges
    for period in months:
        for c in cards:
            charged = sum(
                -r["amount"]
                for r in g.rows
                if r["account_id"] == c["id"] and r["date"][:7] == period and r["amount"] < 0
            )
            d = day_in(period, 18, 28)
            if not d or charged < 30:
                continue
            amt = round(charged * rng.uniform(0.8, 1.3) + rng.choice([0, 0, 100, 250]), 2)
            g.nonmerchant(c, "card_payment", d, amt, sign=1)
            g.nonmerchant(primary, "pay_card", d, amt, sign=-1)
    info["trips"], info["pets"] = trips, pets
    info["lifestyle"] = lifestyle
    return info


def _round_to(x: float, step: float, floor: float) -> float:
    return float(max(floor, round(x / step) * step))


def _build_budget(g: _Gen, state: dict, info: dict, people: list[str], months: list[str]) -> list[dict]:
    rng = g.rng
    rows = state["transactions"]

    def active(match: dict) -> bool:
        cats, subs = match.get("categories", []), match.get("subcategories", [])
        return any(r["kind"] == "spend" and (r["category"] in cats or r["subcategory"] in subs) for r in rows)

    lines: list[dict] = [
        {"item": "Rent", "kind": "bill", "prorated": False, "match": {"subcategories": ["Rent"]}, "expected_day": info["rent_day"]},
        {"item": "Groceries", "kind": "spend", "match": {"categories": ["Groceries"]}},
        {"item": "Dining & bars", "kind": "spend", "match": {"categories": ["Dining & Bars"]}},
    ]  # fmt: skip
    n_total = rng.randint(12, 20)
    pool = [e for e in LINE_POOL if active(e[2])]
    rng.shuffle(pool)
    rest = [e for e in LINE_POOL if e not in pool]
    rng.shuffle(rest)
    k = n_total - 7  # 7 fixed lines: rent, groceries, dining, buffer, 2 personal, debt
    for item, kind, match in (pool + rest)[: max(0, k)]:
        lines.append({"item": item, "kind": kind, "match": match, "prorated": kind == "spend"})
    bills = [ln["item"] for ln in lines if ln["kind"] == "bill"]
    if len(bills) >= 2 and n_total < 20 and rng.random() < 0.6:
        lines.append(
            {"item": "Fixed bills", "kind": "subtotal", "subtotal_of": bills, "prorated": False, "match": {}}
        )
    lines.append(
        {"item": "Buffer / misc", "kind": "buffer", "match": {}, "target": float(rng.randrange(100, 300, 50))}
    )
    for p in people:
        allowance = next(a["amount"] for a in state["settings"]["personalAllowances"] if a["person"] == p)
        lines.append(
            {
                "item": f"{p} — personal",
                "kind": "personal",
                "match": {},
                "personal_funded_by": p,
                "target": float(allowance),
            }
        )
    lines.append({"item": "Debt payoff (net)", "kind": "debt", "match": {}, "prorated": False})
    for i, ln in enumerate(lines):
        ln.setdefault("target", 1.0)
        ln.update(
            position=i,
            active=True,
            donor=ln["kind"] == "spend" and ln["item"] in RELIEF_LINES,
            relief_recipient=ln["kind"] == "spend" and ln["item"] in RELIEF_LINES,
        )
        ln.setdefault("prorated", ln["kind"] == "spend")
        ln.setdefault("expected_day", None)
        ln.setdefault("personal_funded_by", None)
        ln.setdefault("subtotal_of", None)
    # targets from the average of the full past months
    full = months[:-1]
    totals: dict[str, list[float]] = {ln["item"]: [] for ln in lines}
    nets = []
    for p in full:
        _, end = month_bounds(p)
        res = grade(
            [r for r in rows if r["date"][:7] == p],
            lines,
            {"as_of": end, "prorate": 1.0, "net_refunds": False},
        )
        for x in res["lines"]:
            totals[x["item"]].append(x["actual"] or 0.0)
        nets.append(res["headline"]["debt_net"])
    for ln in lines:
        avg = sum(totals[ln["item"]]) / len(full)
        if ln["kind"] == "spend":
            ln["target"] = _round_to(avg * rng.uniform(0.92, 1.25), 5, 25)
        elif ln["kind"] == "bill":
            ln["target"] = _round_to(avg, 5, 10)
        elif ln["kind"] == "debt":
            ln["target"] = _round_to(max(0.0, sum(nets) / len(nets)) * 0.8, 50, 100)
        elif ln["kind"] == "subtotal":
            ln["target"] = 0.0
    return lines


def generate_household(seed: int, split: str) -> dict[str, Any]:
    """Build the full synthetic household for (seed, split). Deterministic."""
    lo, hi = SEED_RANGES[split]
    if not lo <= seed < hi:
        raise ValueError(f"seed {seed} is not in the {split} range [{lo}, {hi})")
    g = _Gen(seed, split)
    rng = g.rng
    people = rng.sample(PEOPLE, 2)
    today = date(2026, rng.randint(4, 11), rng.randint(6, 27))
    months = _months(today, rng.randint(3, 6))
    accounts = g.make_accounts(people)
    allowances = [{"person": p, "amount": float(rng.randrange(150, 550, 25))} for p in people]
    info = _gen_transactions(g, accounts, people, today, months)
    rows = sorted(g.rows, key=lambda r: (r["date"], r["account_id"], r["description"]))
    for i, r in enumerate(rows):
        r["id"] = f"t{seed}-{i:04d}"
    cards = [a for a in accounts if a["kind"] == "credit"]
    state: dict[str, Any] = {
        "seed": seed,
        "split": split,
        "today": today.isoformat(),
        "accounts": accounts,
        "transactions": rows,
        "rules": [],
    }
    debts: list[dict] = []
    for c in cards:
        d: dict[str, Any] = {
            "name": c["name"], "kind": "card", "last4": c["last4"], "owner": c["owner"],
            "apr": round(rng.uniform(17.99, 29.99), 2), "promoApr": None, "promoEnds": None, "minimumOnly": False,
            "monthlyPayment": None, "endsOn": None, "balance": owed(state, c["id"], None), "balanceAsOf": today.isoformat(),
        }  # fmt: skip
        if rng.random() < 0.45:
            d["promoApr"] = 0.0
            d["promoEnds"] = (today + timedelta(days=rng.randint(10, 300))).isoformat()
        debts.append(d)
    for name in rng.sample(["Car loan", "Student loan", "Personal loan"], rng.choice([0, 1, 2])):
        debts.append(
            {
                "name": name, "kind": "loan", "last4": None, "owner": rng.choice(people),
                "apr": round(rng.uniform(3.5, 9.5), 2), "promoApr": None, "promoEnds": None, "minimumOnly": rng.random() < 0.6,
                "monthlyPayment": float(rng.randrange(150, 650, 5)), "endsOn": add_months(today.strftime("%Y-%m"), rng.randint(8, 48)),
                "balance": float(rng.randrange(3000, 25000, 50)), "balanceAsOf": today.isoformat(),
            }
        )  # fmt: skip
    decisions = [
        {
            "id": f"D-{i + 1}",
            "topic": t,
            "text": x,
            "date": (today - timedelta(days=rng.randint(10, 300))).isoformat(),
        }
        for i, (t, x) in enumerate(rng.sample(DECISIONS, rng.randint(3, 8)))
    ]
    state["settings"] = {
        "personalAllowances": allowances,
        "cardOwners": {c["last4"]: c["owner"] for c in cards},
        "cardAliases": {},
        "decisions": decisions,
        "debts": debts,
        "trips": info["trips"],
        "goals": {
            "cardsClearBy": add_months(today.strftime("%Y-%m"), rng.randint(6, 18)) + "-01",
            "note": "Before the promos end.",
        },
        "weeklyEnvelopes": ["Dining & bars"],
        "netRefunds": False,
    }
    state["budget"] = _build_budget(g, state, info, people, months)
    state["months"] = months
    return state
