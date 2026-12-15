"""Export the demo's SYNTHETIC household as an HRC demo fixture (no real data, ever).

    uv run python -m demo.hrc_fixture --out $HRC_REPO/seed/demo/synthetic-household.json

The HRC side (apps/server/src/seed/demo.ts on branch feature/llm-provider-sagemaker) loads it into an empty database:
accounts, transactions, settings, budget, and a category map built from the generator's labels, so the app shows a
graded household. The merchants of the demo's categorization step (demo.side_by_side.demo_transactions) are held
back (no label and no issuer category, which HRC's categorizer would otherwise use as a fallback), so a Refresh in HRC sends exactly those merchants to the model live. The loader shifts every date
by whole months so the household's "today" lands in the real current month.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from demo.side_by_side import DEMO_SEED, LABEL_KEYS, demo_transactions
from hrc_slm.tools.household import generate_household

FORMAT = "hrc-demo-household"
SETTINGS_KEYS = ("personalAllowances", "cardOwners", "cardAliases", "decisions", "debts", "trips", "goals", "weeklyEnvelopes", "netRefunds")  # fmt: skip
BUDGET_KEYS = ("item", "target", "kind", "prorated", "match", "donor", "relief_recipient", "expected_day", "personal_funded_by", "subtotal_of", "active")  # fmt: skip


def build_fixture(seed: int = DEMO_SEED, hold_back: int = 5) -> dict:
    state = generate_household(seed, "test")
    held = {r["merchant_group"] for r in demo_transactions(state, hold_back)}
    accounts = [
        {
            "id": a["id"],
            "name": a["name"],
            "kind": "credit" if a["kind"] == "credit" else a["subtype"],
            "last4": a["last4"],
            "owner": a["owner"],
        }
        for a in state["accounts"]
    ]
    credit = {a["id"]: a["last4"] for a in state["accounts"] if a["kind"] == "credit"}
    txns = [
        {
            "id": r["id"],
            "account_id": r["account_id"],
            "date": r["date"],
            "description": r["description"],
            "counterparty": r["counterparty"],
            "issuer_category": None if r["merchant_group"] in held else r["issuer_category"],
            "card_last4": credit.get(r["account_id"]),
            "amount": r["amount"],
            "one_off": r["one_off"],
            "reimbursable": r["reimbursable"],
            "label": None if r["merchant_group"] in held else {k: r[k] for k in LABEL_KEYS},
        }
        for r in state["transactions"]
    ]
    return {
        "format": FORMAT,
        "version": 1,
        "synthetic": True,
        "source": {"generator": "hrc_slm.tools.household.generate_household", "seed": seed, "split": "test"},
        "today": state["today"],
        "heldBack": sorted(held),
        "accounts": accounts,
        "transactions": txns,
        "settings": {k: state["settings"][k] for k in SETTINGS_KEYS},
        "budget": [{k: ln[k] for k in BUDGET_KEYS if k in ln} for ln in state["budget"]],
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="demo.hrc_fixture", description=__doc__)
    p.add_argument("--seed", type=int, default=DEMO_SEED)
    p.add_argument("--hold-back", type=int, default=5, help="merchants left uncategorized for the live step")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    fx = build_fixture(a.seed, a.hold_back)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(fx, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({"out": str(out), "transactions": len(fx["transactions"]), "held_back": fx["heldBack"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
