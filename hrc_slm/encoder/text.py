"""Pure helpers shared by training and the arm: input text, joint labels, prompt parsing. No heavy imports."""

from __future__ import annotations

import json

from hrc_slm.oracle.normalize import clean_merchant

SEP = " | "
PROMPT_KEYS = ("description", "counterparty", "issuer_category", "amount", "account_kind", "date")


def to_text(inp: dict) -> str:
    """The fields the LLM prompt gets (hrc_slm.prompts.render_categorize_user), minus the date, as one line.

    The amount keeps its sign as words ("out"/"in") because the sign separates spend from refunds and income."""
    parts = [str(inp.get("description") or "").strip()]
    if inp.get("counterparty"):
        parts.append(f"counterparty: {inp['counterparty']}")
    if inp.get("issuer_category"):
        parts.append(f"issuer: {inp['issuer_category']}")
    amount = inp.get("amount")
    money = ""
    if isinstance(amount, int | float):
        money = f" money {'out' if amount < 0 else 'in'} {abs(amount):.2f}"
    parts.append(f"{inp.get('account_kind') or 'account'}{money}")
    return SEP.join(parts)


def label_of(target: dict) -> str:
    """Joint closed-set label: category, subcategory and kind in one class (152 classes on v2 train)."""
    return "\t".join((target["category"], target["subcategory"], target["kind"]))


def split_label(label: str) -> dict:
    category, subcategory, kind = label.split("\t")
    return {"category": category, "subcategory": subcategory, "kind": kind}


def merchant_group(inp: dict) -> str:
    """The encoder predicts no free text: the counterparty if the bank gives one, else HRC's merchant cleaner."""
    return str(inp.get("counterparty") or "").strip() or clean_merchant(str(inp.get("description") or ""))


def parse_user(user: str) -> dict:
    """Inverse of prompts.render_categorize_user: the harness hands arms the rendered prompt."""
    inp: dict = {}
    for line in user.splitlines():
        key, sep, value = line.partition(": ")
        if not sep and line.endswith(":"):
            key, value = line[:-1], ""
        if key in PROMPT_KEYS:
            inp[key] = value.strip() or None
    try:
        inp["amount"] = float(inp.get("amount"))
    except (TypeError, ValueError):
        inp["amount"] = None
    return inp


def reply(inp: dict, label: str, confidence: float) -> str:
    """The categorize reply JSON every arm returns, plus the softmax confidence (ignored by the parser)."""
    return json.dumps(
        {"merchant_group": merchant_group(inp), **split_label(label), "confidence": round(confidence, 4)}
    )
