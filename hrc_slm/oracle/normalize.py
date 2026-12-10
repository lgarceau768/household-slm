r"""Merchant cleaning and transaction-kind detection, ported from HRC pipeline/normalize.ts.

JS regex notes: "$" is "\Z" (JS "$" has no trailing-newline allowance), "\d"/"\w" are spelled out as ASCII
classes, and String.prototype.replace without /g replaces only the first match (count=1 here).
"""

import re

_D = "[0-9]"
_W = "[A-Za-z0-9_]"

NOISE_PREFIX = re.compile(
    r"^(SQ\s*\*|TST\*\s*|SP\s+|PY\s*\*|PAYPAL\s*\*|TOAST\*\s*|CLOVER\s*\*|"
    r"DD\s*\*|WWW\.|WWW\s|IN\s*\*|EIG\*|GOOGLE\s*\*|APPLE\.COM/|MSFT\s*\*)",
    re.IGNORECASE,
)
# Bank-side wrappers around a debit-card merchant (Truist, SoFi, SimpleFIN depository descriptions).
DEBIT_WRAPPER = re.compile(
    r"^(DEBIT CARD PURCHASE|POS PURCHASE|POS DEBIT|CHECKCARD\s+" + _D + r"{4}|"
    r"PURCHASE AUTHORIZED ON\s+" + _D + r"{2}/" + _D + r"{2}|DEBIT PURCHASE)\s*-?\s*",
    re.IGNORECASE,
)

_AMZN_MKTP_US = re.compile(r"^AMZN\s*MKTP\s*US\*?" + _W + "*")
_AMAZON_COM = re.compile(r"^AMAZON\.COM\*?" + _W + "*")
_AMAZON_MKTPL = re.compile(r"^AMAZON\s+MKTPL?\*?" + _W + "*")
_AMZN_DIGITAL = re.compile(r"^AMZN\s+DIGITAL\*?" + _W + "*")
_AMAZON_RETA = re.compile(r"^AMAZON\s+RETA\*?\s*" + _W + "*")
_STORE_NUM_LONG = re.compile(r"\s+#?" + _D + r"{3,}\Z")
_STORE_NUM_HASH = re.compile(r"\s+#" + _D + r"{1,2}\Z")
_STORE_NUM_SHORT = re.compile(r"(?<=[A-Z])\s+" + _D + r"{1,2}\Z")
_PHONE = re.compile(r"\s+" + _D + r"{3}-" + _D + r"{3}-?" + _D + r"{0,4}\Z")
_STATE = re.compile(r"\s+[A-Z]{2}\Z")
_ZIP = re.compile(r"\s+" + _D + r"{5}(-" + _D + r"{4})?\Z")
_JUNK = re.compile(r"[^A-Z0-9&' /.-]+")
_SPACES = re.compile(r"\s{2,}")
_EDGE = re.compile(r"^[ \-.*]+|[ \-.*]+\Z")


def clean_merchant(raw: str) -> str:
    original = raw.upper().strip()
    m = DEBIT_WRAPPER.sub("", original, count=1).strip()
    m = NOISE_PREFIX.sub("", m, count=1).strip()
    m = _AMZN_MKTP_US.sub(lambda _: "AMAZON MARKETPLACE", m, count=1)
    m = _AMAZON_COM.sub(lambda _: "AMAZON", m, count=1)
    m = _AMAZON_MKTPL.sub(lambda _: "AMAZON MARKETPLACE", m, count=1)
    m = _AMZN_DIGITAL.sub(lambda _: "AMAZON DIGITAL", m, count=1)
    m = _AMAZON_RETA.sub(lambda _: "AMAZON RETAIL", m, count=1)
    m = _STORE_NUM_LONG.sub("", m, count=1)
    m = _STORE_NUM_HASH.sub("", m, count=1)
    m = _STORE_NUM_SHORT.sub("", m, count=1)
    m = _PHONE.sub("", m, count=1)
    m = _STATE.sub("", m, count=1)
    m = _ZIP.sub("", m, count=1)
    m = _JUNK.sub(" ", m)
    m = _EDGE.sub("", _SPACES.sub(" ", m))
    return m or original


PAYMENT_PAT = re.compile(
    r"(CAPITAL ONE MOBILE PYMT|CAPITAL ONE ONLINE PYMT|ONLINE PAYMENT|PAYMENT THANK YOU|AUTOPAY|CARDMEMBER SERV|"
    r"PYMT|BALANCE TRANSFER|CREDIT CARD PAYMENT|MOBILE PAYMENT|AUTOMATIC PAYMENT)",
    re.IGNORECASE,
)
INTEREST_PAT = re.compile(r"(INTEREST CHARGE|INTEREST CHARGED|PURCHASE INTEREST)", re.IGNORECASE)
FEE_PAT = re.compile(
    r"(ANNUAL MEMBERSHIP|LATE FEE|FOREIGN TRANSACTION FEE|CASH ADVANCE FEE|RETURNED PAYMENT|OVERLIMIT)",
    re.IGNORECASE,
)
CASHBACK_PAT = re.compile(r"(CASH ?BACK REWARD|REWARDS? REDEMPTION|STATEMENT CREDIT)", re.IGNORECASE)
# Depository outflows that pay a credit card or move money between the household's own accounts.
DEPOSITORY_TRANSFER_PAT = re.compile(
    r"(CAPITAL ONE( MOBILE| ONLINE)? (PMT|PYMT|PAYMENT)|^CAPITAL ONE\Z|CHASE CREDIT CRD|PAYMENT TO CHASE CARD|"
    r"CARDMEMBER|AMEX EPAYMENT|DISCOVER E-?PAYMENT|CITI CARD|WITHDRAWAL TO .*(SAVINGS|CHECKING)|"
    r"DEPOSIT FROM .*(SAVINGS|CHECKING)|TRANSFER (TO|FROM) (SAVINGS|CHECKING|SHARE))",
    re.IGNORECASE,
)
_LATE = re.compile(r"LATE", re.IGNORECASE)
_PAYMENT_CREDIT = re.compile(r"Payment/Credit", re.IGNORECASE)
_PIPE_PAYMENT = re.compile(r"\|Payment\Z", re.IGNORECASE)
_IS_PAYMENT = re.compile(r"^Payment\Z", re.IGNORECASE)


def detect_kind(
    description: str, amount: float, account_kind: str, issuer_category: str | None = None
) -> dict[str, str]:
    """Built-in kind detection; household rules run first and can override it.

    Returns {"kind": ..., and optionally "category", "subcategory", "group"} like the TS version.
    """
    d = description
    if account_kind == "credit":
        if INTEREST_PAT.search(d):
            return {
                "kind": "spend",
                "category": "Fees & Interest",
                "subcategory": "Interest",
                "group": "Interest",
            }
        if FEE_PAT.search(d):
            return {
                "kind": "spend",
                "category": "Fees & Interest",
                "subcategory": "Late fee" if _LATE.search(d) else "Bank fee",
                "group": "Card fee",
            }
        issuer = issuer_category or ""
        if (
            PAYMENT_PAT.search(d)
            or (_PAYMENT_CREDIT.search(issuer) and amount > 0 and PAYMENT_PAT.search(d))
            or _PIPE_PAYMENT.search(issuer)
            or _IS_PAYMENT.search(issuer)
        ):
            return {
                "kind": "payment",
                "category": "Transfers & Payments",
                "subcategory": "Card payment",
                "group": "Card payment",
            }
        if CASHBACK_PAT.search(d):
            return {
                "kind": "credit",
                "category": "Income & Credits",
                "subcategory": "Cash back reward",
                "group": "Cash back",
            }
        return {"kind": "refund" if amount > 0 else "spend"}
    if DEPOSITORY_TRANSFER_PAT.search(d):
        return {
            "kind": "transfer",
            "category": "Transfers & Payments",
            "subcategory": "Internal transfer",
            "group": "Transfer",
        }
    if amount > 0:
        return {"kind": "income", "category": "Income & Credits"}
    return {"kind": "spend"}


# Issuer/aggregator categories that are trustworthy enough to use as a last resort.
# Capital One's own categories are deliberately absent ("Merchandise" is a dumping ground).
ISSUER_FALLBACK: dict[str, tuple[str, str]] = {
    # Truist sub-categories
    "supermarket grocery & convenience stores": ("Groceries", "Supermarket"),
    "restaurants": ("Dining & Bars", "Restaurant"),
    "parking & tolls": ("Transportation", "Parking"),
    "digital entertainment": ("Subscriptions & Software", "App Store & iCloud"),
    "gas stations": ("Transportation", "Gas"),
    # Aggregator details.category names
    "accommodation": ("Travel", "Lodging"),
    "bar": ("Dining & Bars", "Bar"),
    "dining": ("Dining & Bars", "Restaurant"),
    "groceries": ("Groceries", "Supermarket"),
    "fuel": ("Transportation", "Gas"),
    "transport": ("Transportation", "Rideshare"),
    "transportation": ("Transportation", "Rideshare"),
    "clothing": ("Shopping", "Clothing"),
    "electronics": ("Shopping", "Electronics"),
    "entertainment": ("Entertainment & Recreation", "Events"),
    "health": ("Health & Fitness", "Medical"),
    "insurance": ("Insurance", "Auto insurance"),
    "software": ("Subscriptions & Software", "Cloud services"),
    "utilities": ("Housing", "Electric utility"),
    "phone": ("Housing", "Phone"),
    "charity": ("Gifts", "Donation"),
    "sport": ("Entertainment & Recreation", "Events"),
    "shopping": ("Shopping", "General merchandise"),
    # Chase categories that are reasonably specific
    "food & drink": ("Dining & Bars", "Restaurant"),
    "gas": ("Transportation", "Gas"),
}
