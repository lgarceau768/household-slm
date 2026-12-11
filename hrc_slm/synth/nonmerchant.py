"""Non-merchant templates: card payments, interest, fees, cash back, internal transfers, payroll.

Every template is a single description pattern with a fixed target. Whether the HRC oracle (built-in
rules only) agrees with each target is asserted at build time and in tests. Person-to-person payments
(Zelle/Venmo) are deliberately absent: the oracle only calls own-account moves "transfer", and a P2P
row has no honest taxonomy label other than Uncategorized, which is not an allowed target.
"""

from __future__ import annotations

from dataclasses import dataclass, field

CARD_PAYMENT = ("Card payment", "Transfers & Payments", "Card payment", "payment")
TRANSFER = ("Transfer", "Transfers & Payments", "Internal transfer", "transfer")


@dataclass(frozen=True)
class NMTemplate:
    id: str
    account_kind: str  # "credit" | "depository"
    description: str  # may contain {n} (6 digits) and {n10} (10 digits)
    amount: tuple[float, float]
    sign: int  # +1 money in, -1 money out
    group: str  # target merchant_group
    category: str
    subcategory: str
    kind: str
    group_builtin: bool = True  # the oracle supplies this merchant_group (False: it echoes the cleaned name)
    issuer: dict[str, str] = field(default_factory=dict)  # capitalone / chase / truist / sofi hints
    payee: str | None = None  # SimpleFIN counterparty, depository only
    savings_ok: bool = False

    @property
    def target(self) -> dict[str, str]:
        return {
            "merchant_group": self.group,
            "category": self.category,
            "subcategory": self.subcategory,
            "kind": self.kind,
        }


def _slug(s: str) -> str:
    return "".join(c.lower() if c.isalnum() else "_" for c in s).strip("_")


def _build() -> list[NMTemplate]:
    out: list[NMTemplate] = []

    # --- credit card side -------------------------------------------------------------------
    for d in [
        "CAPITAL ONE MOBILE PYMT.",
        "CAPITAL ONE ONLINE PYMT",
        "AUTOPAY PAYMENT - THANK YOU",
        "ONLINE PAYMENT, THANK YOU",
        "PAYMENT THANK YOU",
        "AUTOMATIC PAYMENT - THANK YOU",
        "MOBILE PAYMENT - THANK YOU",
        "CREDIT CARD PAYMENT",
        "AUTOPAY {n10}AUTOPAYAUTO-PMT",
        "CARDMEMBER SERV ONLINE PMT",
        "Payment Thank You - Web",
        "Payment Thank You-Mobile",
    ]:
        g, c, s, k = CARD_PAYMENT
        out.append(
            NMTemplate(
                f"card_payment:{_slug(d)}", "credit", d, (25, 2500), 1, g, c, s, k,
                issuer={"capitalone": "Payment/Credit", "chase": "Payment"},
            )
        )  # fmt: skip
    for d in [
        "PURCHASE INTEREST CHARGE",
        "INTEREST CHARGED ON PURCHASES",
        "INTEREST CHARGE ON PURCHASES",
        "INTEREST CHARGE:PURCHASES",
        "PURCHASE INTEREST CHARGE - STANDARD APR",
    ]:
        out.append(
            NMTemplate(
                f"interest:{_slug(d)}", "credit", d, (3, 90), -1, "Interest", "Fees & Interest", "Interest", "spend",
                issuer={"capitalone": "Fee/Interest Charge", "chase": "Fees & Adjustments|Fee"},
            )
        )  # fmt: skip
    fees = [
        ("ANNUAL MEMBERSHIP FEE", (39, 695), "Bank fee"),
        ("LATE FEE", (25, 40), "Late fee"),
        ("LATE FEE - PAYMENT NOT RECEIVED", (25, 40), "Late fee"),
        ("FOREIGN TRANSACTION FEE", (1, 30), "Bank fee"),
        ("FOREIGN TRANSACTION FEE - {n}", (1, 30), "Bank fee"),
        ("CASH ADVANCE FEE", (5, 30), "Bank fee"),
        ("RETURNED PAYMENT FEE", (25, 40), "Bank fee"),
        ("OVERLIMIT FEE", (25, 35), "Bank fee"),
    ]
    for d, amt, sub in fees:
        out.append(
            NMTemplate(
                f"fee:{_slug(d)}", "credit", d, amt, -1, "Card fee", "Fees & Interest", sub, "spend",
                issuer={"capitalone": "Fee/Interest Charge", "chase": "Fees & Adjustments|Fee"},
            )
        )  # fmt: skip
    for d in [
        "CASH BACK REWARD",
        "CASH BACK REWARD REDEMPTION",
        "REWARDS REDEMPTION",
        "REWARD REDEMPTION - STATEMENT",
        "STATEMENT CREDIT",
        "STATEMENT CREDIT - ANNUAL TRAVEL",
    ]:
        out.append(
            NMTemplate(
                f"cashback:{_slug(d)}", "credit", d, (1, 250), 1, "Cash back", "Income & Credits",
                "Cash back reward", "credit",
                issuer={"capitalone": "Payment/Credit", "chase": "Rewards|Adjustment"},
            )
        )  # fmt: skip

    # --- depository side --------------------------------------------------------------------
    g, c, s, k = TRANSFER
    for d, payee in [
        ("CAPITAL ONE MOBILE PMT", "Capital One"),
        ("CAPITAL ONE ONLINE PMT", "Capital One"),
        ("CAPITAL ONE ONLINE PYMT", "Capital One"),
        ("CAPITAL ONE PAYMENT", "Capital One"),
        ("CAPITAL ONE MOBILE PMT {n}", "Capital One"),
        ("CHASE CREDIT CRD AUTOPAY", "Chase"),
        ("CHASE CREDIT CRD AUTOPAY PPD ID: {n10}", "Chase"),
        ("PAYMENT TO CHASE CARD", "Chase"),
        ("AMEX EPAYMENT", "American Express"),
        ("AMEX EPAYMENT ACH PMT {n}", "American Express"),
        ("DISCOVER E-PAYMENT", "Discover"),
        ("DISCOVER EPAYMENT {n}", "Discover"),
        ("CITI CARD ONLINE PMT", "Citi"),
        ("CARDMEMBER SERV WEB PMT", None),
    ]:
        out.append(
            NMTemplate(
                f"pay_card:{_slug(d)}", "depository", d, (50, 3000), -1, g, c, s, k,
                issuer={"truist": "Credit Card Payments", "sofi": "Transfer"}, payee=payee,
            )
        )  # fmt: skip
    for d, sign in [
        ("TRANSFER TO SAVINGS", -1),
        ("TRANSFER FROM SAVINGS", 1),
        ("TRANSFER TO CHECKING", -1),
        ("TRANSFER FROM CHECKING", 1),
        ("WITHDRAWAL TO SOFI SAVINGS", -1),
        ("WITHDRAWAL TO SAVINGS ...{n}", -1),
        ("DEPOSIT FROM CHECKING", 1),
        ("DEPOSIT FROM SAVINGS", 1),
        ("DEPOSIT FROM SOFI CHECKING", 1),
        ("ONLINE TRANSFER TO SAVINGS {n}", -1),
    ]:
        out.append(
            NMTemplate(
                f"transfer:{_slug(d)}", "depository", d, (50, 5000), sign, g, c, s, k,
                issuer={"truist": "Transfers", "sofi": "Transfer"}, savings_ok=True,
            )
        )  # fmt: skip

    employers = [
        "Piedmont Analytics", "Queen City Dental Group", "Blue Ridge Logistics", "Carolina Freight Systems",
        "Lakeshore Software", "Mecklenburg Staffing", "Southend Design Studio", "Catawba Health Partners",
        "Uptown Legal Services", "Dilworth Consulting", "Trillium Biotech", "Ironwood Manufacturing",
        "Harbor Point Financial", "Granite Peak Engineering", "Oakhurst Education Group", "Sugar Creek Media",
        "Redstone Energy Services", "Elm Street Pediatrics", "Birkdale Retail Group", "Pinecrest Realty",
        "Northline Aerospace", "Cedar Valley Foods", "Summit Cloud Labs", "Foxglove Marketing",
        "Brightwater Utilities Co", "Westfield Insurance Agency", "Maple Run Veterinary", "Atlas Courier Co",
        "Riverbend Credit Union", "Copperline Robotics",
    ]  # fmt: skip
    forms = [
        "{e} DIRECT DEP",
        "{e} PAYROLL",
        "{e} PAYROLL PPD ID: {{n10}}",
        "DIRECT DEPOSIT {e}",
        "ACH CREDIT {e} PAYROLL",
    ]
    for i, e in enumerate(employers):
        d = forms[i % len(forms)].format(e=e.upper())
        out.append(
            NMTemplate(
                f"payroll:{_slug(e)}", "depository", d, (800, 5200), 1, e, "Income & Credits", "Paycheck",
                "income", group_builtin=False, issuer={"truist": "Paychecks/Salary", "sofi": "Direct Deposit"},
                payee=e,
            )
        )  # fmt: skip
    for d in ["INTEREST PAYMENT", "INTEREST EARNED", "APY EARNED INTEREST", "INTEREST PAID"]:
        out.append(
            NMTemplate(
                f"interest_earned:{_slug(d)}", "depository", d, (0.2, 80), 1, "Interest earned",
                "Income & Credits", "Interest earned", "income", group_builtin=False,
                issuer={"truist": "Interest Income", "sofi": "Interest"}, savings_ok=True,
            )
        )  # fmt: skip
    return out


TEMPLATES: list[NMTemplate] = _build()
if len({t.id for t in TEMPLATES}) != len(TEMPLATES):
    raise RuntimeError("duplicate non-merchant template ids")


def _build_v2_extra() -> list[NMTemplate]:
    """Retrain-v2 additions (docs/plans/retrain-v2.md). Train-only: build.template_splits_v2 pins them to train.

    - Employers whose names contain category words (utilities, insurance, grocery, ...): the v1 tuned model
      called every row of the one test employer named "... Utilities Co" Housing. The payroll cue (PAYROLL /
      DIRECT DEP on a depository credit) must beat the category word in the name.
    - More interest-earned wordings (v1 had four, one of them only in test): the sign and account kind, not the
      word "interest", decide Income vs Fees. No v2 wording contains the v1 test wording.
    - More card-side interest and late-fee wordings, the contrast class for the above.
    Labels follow the HRC oracle's built-in rules exactly (asserted at build time, as for v1).
    """
    out: list[NMTemplate] = []
    employers = [
        "Lakeside Electric Utilities", "Harborview Water Authority", "Northgate Utility Services",
        "Pinnacle Grocery Holdings", "Crescent Auto Group", "Evergreen Pharmacy Services", "Ridgeline Fitness Clubs",
        "Magnolia Restaurant Group", "Tidewater Insurance Partners", "Bluebird Airline Services",
        "Meadowbrook Pet Hospital", "Granite Telecom Systems", "Coastal Hotel Management", "Old Mill Brewing Co",
        "Peak Coffee Roasters", "Union Gas and Power", "Silver Lake Cable Internet", "Mapleton Rent Management",
        "Keystone Parking Systems", "Starlight Cinemas Inc", "Sunbelt Dental Partners", "Hilltop Grocery Co",
    ]  # fmt: skip
    forms = [
        "{e} DIRECT DEP",
        "{e} PAYROLL",
        "{e} PAYROLL PPD ID: {{n10}}",
        "DIRECT DEPOSIT {e}",
        "ACH CREDIT {e} PAYROLL",
        "{e} DIR DEP {{n}}",
    ]
    for i, e in enumerate(employers):
        d = forms[i % len(forms)].format(e=e.upper())
        out.append(
            NMTemplate(
                f"payroll_v2:{_slug(e)}", "depository", d, (800, 5200), 1, e, "Income & Credits", "Paycheck",
                "income", group_builtin=False, issuer={"truist": "Paychecks/Salary", "sofi": "Direct Deposit"},
                payee=e,
            )
        )  # fmt: skip
    for d in [
        "INTEREST CREDIT",
        "INTEREST CREDITED",
        "MONTHLY INTEREST",
        "INTEREST DEPOSIT",
        "SAVINGS INTEREST",
        "HIGH YIELD SAVINGS INTEREST",
        "INT EARNED",
        "DIVIDEND/INTEREST",
        "CREDIT INTEREST",
        "INTEREST ON DEPOSIT",
        "Interest Earned",
        "Monthly Interest Paid",
    ]:
        out.append(
            NMTemplate(
                f"interest_earned_v2:{_slug(d)}", "depository", d, (0.05, 120), 1, "Interest earned",
                "Income & Credits", "Interest earned", "income", group_builtin=False,
                issuer={"truist": "Interest Income", "sofi": "Interest"}, savings_ok=True,
            )
        )  # fmt: skip
    for d in [
        "INTEREST CHARGE ON CASH ADVANCES",
        "INTEREST CHARGED - PURCHASES",
        "PURCHASE INTEREST",
        "Interest Charge on Purchases",
    ]:
        out.append(
            NMTemplate(
                f"interest_v2:{_slug(d)}", "credit", d, (2, 120), -1, "Interest", "Fees & Interest", "Interest", "spend",
                issuer={"capitalone": "Fee/Interest Charge", "chase": "Fees & Adjustments|Fee"},
            )
        )  # fmt: skip
    for d in ["LATE FEE - PAST DUE", "LATE FEE ASSESSED", "Late Fee"]:
        out.append(
            NMTemplate(
                f"fee_v2:{_slug(d)}", "credit", d, (25, 41), -1, "Card fee", "Fees & Interest", "Late fee", "spend",
                issuer={"capitalone": "Fee/Interest Charge", "chase": "Fees & Adjustments|Fee"},
            )
        )  # fmt: skip
    return out


V2_EXTRA: list[NMTemplate] = _build_v2_extra()
TEMPLATES_V2: list[NMTemplate] = TEMPLATES + V2_EXTRA
if len({t.id for t in TEMPLATES_V2}) != len(TEMPLATES_V2):
    raise RuntimeError("duplicate v2 non-merchant template ids")
