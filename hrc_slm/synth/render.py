"""Render a brand (or a non-merchant template) into the transaction input an HRC provider would produce.

Mirrors apps/server/src/providers/csv.ts and simplefin.ts:
- capitalone-card: credit, description only, issuer_category = Capital One's category, amount = credit - debit.
- chase-card: credit, issuer_category = "Category|Type" (Type "Payment" alone for payments).
- truist-checking: depository, bank wrapper in the description, counterparty = merchant name, issuer "Cat|Sub".
- sofi: depository, description only, issuer_category = SoFi's Type.
- simplefin-depository / simplefin-credit: no issuer_category; counterparty (payee) set; description is the bank memo.
Amount sign: negative = money out, so card purchases are negative and card payments positive.
account_kind is credit | checking | savings.
"""

from __future__ import annotations

import random
import re
from datetime import date, timedelta
from typing import Any

from hrc_slm.synth.catalog import Brand
from hrc_slm.synth.nonmerchant import NMTemplate

FORMATS: dict[str, str] = {
    "capitalone-card": "credit",
    "chase-card": "credit",
    "truist-checking": "depository",
    "sofi": "depository",
    "simplefin-depository": "depository",
    "simplefin-credit": "credit",
}
FORMAT_WEIGHTS: dict[str, float] = {
    "capitalone-card": 25,
    "chase-card": 20,
    "truist-checking": 15,
    "sofi": 10,
    "simplefin-depository": 15,
    "simplefin-credit": 15,
}
# v2 (retrain-v2): the real household is ~97% credit-card rows with an issuer category on ~89% of them and a
# counterparty on ~11% (aggregate shape statistics only; no real strings). simplefin-credit is the counterparty
# carrier, so its weight sets that share.
FORMAT_WEIGHTS_V2: dict[str, float] = {
    "capitalone-card": 42,
    "chase-card": 35,
    "truist-checking": 3,
    "sofi": 3,
    "simplefin-depository": 2,
    "simplefin-credit": 15,
}
MAX_DESCRIPTION_LEN = 90
DATE_START = date(2025, 1, 1)
DATE_SPAN_DAYS = 699  # through 2026-11-30

NC_CITIES = [
    "CHARLOTTE", "CHARLOTTE", "CHARLOTTE", "HUNTERSVILLE", "CORNELIUS", "DAVIDSON", "MATTHEWS", "MINT HILL",
    "CONCORD", "GASTONIA", "RALEIGH", "DURHAM", "GREENSBORO", "ASHEVILLE", "WILMINGTON", "PINEVILLE",
    "MOORESVILLE", "INDIAN TRAIL", "WAXHAW", "FORT MILL",
]  # fmt: skip
OTHER_CITIES = [
    ("ATLANTA", "GA"), ("NASHVILLE", "TN"), ("ORLANDO", "FL"), ("MIAMI", "FL"), ("DENVER", "CO"),
    ("AUSTIN", "TX"), ("CHICAGO", "IL"), ("NEW YORK", "NY"), ("SEATTLE", "WA"), ("BOSTON", "MA"),
    ("LAS VEGAS", "NV"), ("SAN DIEGO", "CA"), ("CHARLESTON", "SC"), ("GREENVILLE", "SC"), ("RICHMOND", "VA"),
    ("WASHINGTON", "DC"), ("PHOENIX", "AZ"), ("PORTLAND", "OR"), ("SAVANNAH", "GA"), ("MYRTLE BEACH", "SC"),
]  # fmt: skip
TRAVEL_CATEGORIES = {"Travel"}

PREFIXES = {"square": "SQ *", "toast": "TST* ", "paypal": "PAYPAL *", "clover": "PY *", "stripe": "SP "}
PREFIX_PROB = {"square": 0.5, "toast": 0.6, "paypal": 0.6, "clover": 0.5, "stripe": 0.2}
_HAS_PREFIX = re.compile(
    r"^(SQ\s*\*|TST\*|SP\s|PY\s*\*|PAYPAL\s*\*|TOAST\*|GOOGLE\s*\*|APPLE\.COM)", re.IGNORECASE
)

_HAS_STATE = re.compile(r"\s[A-Z]{2}$")
TRUIST_WRAPPERS = [
    "DEBIT CARD PURCHASE - ",
    "POS PURCHASE - ",
    "POS DEBIT ",
    "CHECKCARD {mmdd} ",
    "PURCHASE AUTHORIZED ON {md} ",
]
TRUIST_PARENT = {
    "Dining & Bars": "Food & Dining",
    "Groceries": "Food & Dining",
    "Transportation": "Auto & Transport",
    "Travel": "Travel",
    "Health & Fitness": "Health",
    "Insurance": "Insurance",
    "Housing": "Home",
    "Entertainment & Recreation": "Entertainment",
    "Subscriptions & Software": "Entertainment",
}


def _w(rng: random.Random, weights: dict[str, float], keys: list[str]) -> str:
    return rng.choices(keys, [weights[k] for k in keys])[0]


def pick_format(rng: random.Random, account_kind: str | None = None, style: str = "v1") -> str:
    keys = [k for k, v in FORMATS.items() if account_kind in (None, v)]
    return _w(rng, FORMAT_WEIGHTS_V2 if style == "v2" else FORMAT_WEIGHTS, keys)


def _date(rng: random.Random) -> date:
    return DATE_START + timedelta(days=rng.randrange(DATE_SPAN_DAYS))


def _place(rng: random.Random, category: str) -> tuple[str, str]:
    other = 0.6 if category in TRAVEL_CATEGORIES else 0.1
    if rng.random() < other:
        city, st = rng.choice(OTHER_CITIES)
    else:
        city, st = rng.choice(NC_CITIES), "NC"
    return city[:13], st


def _store(rng: random.Random) -> str:
    return f"{rng.randrange(1, 9999):04d}" if rng.random() < 0.6 else f"{rng.randrange(1, 99999):05d}"


def _amount(rng: random.Random, lo: float, hi: float) -> float:
    if lo == hi:
        return round(lo, 2)
    v = lo + (hi - lo) * rng.random() ** 1.6
    if rng.random() < 0.25 and v >= lo + 1:
        v = int(v) + 0.99
    return round(min(max(v, lo), hi), 2)


def _noise(rng: random.Random, s: str) -> str:
    """Occasional dropped character or adjacent swap, never touching the first four characters."""
    if len(s) > 8 and rng.random() < 0.03:
        i = rng.randrange(4, len(s) - 1)
        if s[i].isalpha():
            s = s[:i] + s[i + 1 :]
    if len(s) > 8 and rng.random() < 0.01:
        i = rng.randrange(4, len(s) - 2)
        if s[i].isalpha() and s[i + 1].isalpha():
            s = s[:i] + s[i + 1] + s[i] + s[i + 2 :]
    return s


# v2 processor-prefix rates: real dining rows carry TST* far more often than v1 rendered it.
PREFIX_PROB_V2 = {"square": 0.6, "toast": 0.85, "paypal": 0.6, "clover": 0.5, "stripe": 0.3}
_PREFIX_TIGHT = {"SQ *": "SQ*", "TST* ": "TST*", "PAYPAL *": "PAYPAL*", "PY *": "PY*"}
_TRAILING_STORE = re.compile(r"\s*#?\s*\d{3,5}$")


def _v2_shape(core: str, rng: random.Random) -> str:
    """Card-network descriptor shapes seen in real exports but missing from v1 (from character-class masks only).

    Fixed-width padding before a store number or a starred suffix, '#' glued to the name, dash-joined store ids,
    title/camel case, a trailing period, a colon after the first word, and ' - ' separators.
    """
    r = rng.random()
    words = core.split()
    if r < 0.09:  # NAME<pad>1234  /  NAME<pad>*SUFFIX
        name = _TRAILING_STORE.sub("", core)[:16]
        tail = (
            _store(rng)
            if rng.random() < 0.6
            else "*" + rng.choice(["ONLINE", "STORE", "WEB", "APP", "POS", "CLT"])
        )
        return name.ljust(rng.randint(len(name) + 2, 23)) + tail
    if r < 0.13:
        return _TRAILING_STORE.sub("", core) + f"#{_store(rng)}"
    if r < 0.16:
        return f"{_TRAILING_STORE.sub('', core)} {rng.randrange(1, 99):02d}-{rng.choice(NC_CITIES)[:9]} {rng.randrange(1, 99)}"
    if r < 0.18:
        return f"{rng.randrange(1, 9999):04d}-{_TRAILING_STORE.sub('', core)} {rng.randrange(1, 99)}"
    if r < 0.26:
        return core.title()
    if r < 0.28 and len(words) > 1:
        return "".join(w.capitalize() for w in words[:2]) + (f" {_store(rng)}" if rng.random() < 0.5 else "")
    if r < 0.30:
        return core.title() + "."
    if r < 0.32 and len(words) > 1:
        return f"{words[0]}: {' '.join(words[1:])}"
    if r < 0.35 and len(words) > 1:
        return f"{' '.join(words[:-1])} - {words[-1]}"
    return core


def merchant_core(brand: Brand, category: str, rng: random.Random, style: str = "v1") -> str:
    """The network descriptor: template + processor prefix + store/location, maybe truncated to 22-25 chars."""
    if style == "v2":
        return _merchant_core_v2(brand, category, rng)
    template = rng.choice(brand.descriptors)
    city, st = _place(rng, category)
    core = template.format(city=city, state=st, store=_store(rng)).strip()
    prefix = PREFIXES.get(brand.processor)
    if prefix and not _HAS_PREFIX.match(core) and rng.random() < PREFIX_PROB[brand.processor]:
        core = prefix + core
    if "{store}" not in template and rng.random() < 0.12:
        core += f" #{_store(rng)}"
    core = _noise(rng, core)
    if len(core) > 25 and rng.random() < 0.4:
        core = core[: rng.randint(22, 25)].rstrip()
    return core


def _merchant_core_v2(brand: Brand, category: str, rng: random.Random) -> str:
    """v2 descriptor: rarely a state suffix, short (real descriptors are mostly 10-25 characters), real shapes."""
    template = rng.choice(brand.descriptors)
    if "{state}" in template and rng.random() < 0.85:
        template = template.replace(" {state}", "").replace("{state}", "")
    city, st = _place(rng, category)
    core = template.format(city=city, state=st, store=_store(rng)).strip()
    prefix = PREFIXES.get(brand.processor)
    if prefix and not _HAS_PREFIX.match(core) and rng.random() < PREFIX_PROB_V2[brand.processor]:
        if rng.random() < 0.5:
            prefix = _PREFIX_TIGHT.get(prefix, prefix)
        core = prefix + core
    if "{store}" not in template and rng.random() < 0.08:
        core += f" #{_store(rng)}"
    core = _noise(rng, core)
    if len(core) > 25 and rng.random() < 0.85:
        core = core[: rng.randint(20, 25)].rstrip()
    return _v2_shape(core, rng)


def _wrapper(rng: random.Random, d: date) -> str:
    return rng.choice(TRUIST_WRAPPERS).format(mmdd=d.strftime("%m%d"), md=d.strftime("%m/%d"))


def _finish(
    description: str,
    counterparty: str | None,
    issuer: str | None,
    amount: float,
    account_kind: str,
    d: date,
) -> dict[str, Any]:
    return {
        "description": description[:MAX_DESCRIPTION_LEN].strip(),
        "counterparty": counterparty,
        "issuer_category": issuer,
        "amount": round(amount, 2),
        "account_kind": account_kind,
        "date": d.isoformat(),
    }


def render_merchant(
    brand: Brand, fmt: str, rng: random.Random, refund: bool = False, style: str = "v1"
) -> dict[str, Any]:
    """Render one purchase (or, for credit formats only, a refund) of `brand` in issuer format `fmt`."""
    kind = FORMATS[fmt]
    if refund and kind != "credit":
        raise ValueError("refunds are only rendered on credit cards (depository positives are income)")
    d = _date(rng)
    amt = _amount(rng, *brand.amount) * (1 if refund else -1)
    core = merchant_core(brand, brand.category, rng, style)
    if fmt == "capitalone-card":
        return _finish(core, None, brand.issuer["capitalone"], amt, "credit", d)
    if fmt == "chase-card":
        issuer = f"{brand.issuer['chase']}|{'Return' if refund else 'Sale'}"
        return _finish(core, None, issuer, amt, "credit", d)
    if fmt == "simplefin-credit":
        payee = brand.merchant_group if rng.random() < 0.65 else None
        return _finish(core, payee, None, amt, "credit", d)
    if fmt == "truist-checking":
        desc = _wrapper(rng, d) + core
        if not _HAS_STATE.search(core) and rng.random() < 0.4:
            city, st = _place(rng, brand.category)
            desc += f" {city} {st}"
        parent = TRUIST_PARENT.get(brand.category, "Shopping")
        counterparty = brand.merchant_group if rng.random() < 0.85 else None
        return _finish(desc, counterparty, f"{parent}|{brand.issuer['truist']}", amt, "checking", d)
    if fmt == "sofi":
        desc = (_wrapper(rng, d) if rng.random() < 0.25 else "") + core
        return _finish(desc, None, "Card", amt, "checking", d)
    # simplefin-depository: the bank memo is noisier than a card network descriptor
    desc = _wrapper(rng, d) + core
    if not _HAS_STATE.search(core):
        city, st = _place(rng, brand.category)
        desc += f" {city} {st}"
    if rng.random() < 0.3:
        desc += f" {d.strftime('%m/%d')}"
    payee = brand.merchant_group if rng.random() < 0.65 else brand.brand
    return _finish(desc, payee, None, amt, "checking", d)


def render_nonmerchant(tpl: NMTemplate, fmt: str, rng: random.Random) -> dict[str, Any]:
    """Render a non-merchant template; `fmt` must match the template's account kind."""
    if FORMATS[fmt] != tpl.account_kind:
        raise ValueError(f"template {tpl.id} ({tpl.account_kind}) cannot render as {fmt}")
    d = _date(rng)
    desc = tpl.description.format(n=f"{rng.randrange(10**6):06d}", n10=f"{rng.randrange(10**10):010d}")
    amt = round(_amount(rng, *tpl.amount) * tpl.sign, 2)
    if tpl.account_kind == "credit":
        if fmt == "capitalone-card":
            return _finish(desc, None, tpl.issuer.get("capitalone"), amt, "credit", d)
        if fmt == "chase-card":
            return _finish(desc, None, tpl.issuer.get("chase"), amt, "credit", d)
        return _finish(desc, None, None, amt, "credit", d)
    acct = "savings" if tpl.savings_ok and rng.random() < 0.4 else "checking"
    if fmt == "truist-checking":
        return _finish(desc, None, tpl.issuer.get("truist"), amt, acct, d)
    if fmt == "sofi":
        return _finish(desc, None, tpl.issuer.get("sofi"), amt, acct, d)
    return _finish(desc, tpl.payee, None, amt, acct, d)
