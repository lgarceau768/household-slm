"""Single source of truth for prompts shared by teacher, training and serving."""

from __future__ import annotations

import json

# Qwen3 is a hybrid thinking model. Training (hrc_slm/train/train.py), every serving client and the HRC provider
# pass these chat-template kwargs, so the rendered prompt ends with the empty `<think>\n\n</think>\n\n` block
# in training and at inference alike.
CHAT_TEMPLATE_KWARGS: dict = {"enable_thinking": False}

KINDS = ("spend", "refund", "payment", "transfer", "income", "credit")


def _taxonomy() -> dict[str, list[str]]:
    from hrc_slm.taxonomy import CATEGORIES  # lazy: written by another workstream

    return CATEGORIES


def categorize_system(categories: dict[str, list[str]] | None = None) -> str:
    cats = _taxonomy() if categories is None else categories
    return "\n".join(
        [
            "You categorize one credit-card or bank transaction for a two-person household budget in Charlotte, NC.",
            "Use only the given categories. Subcategory is a short label; prefer the suggested subcategories when one fits.",
            'merchant_group is the clean human brand name (e.g. "Harris Teeter"). Vape and tobacco shops are Personal Care / Vape & tobacco.',
            "kind is one of: "
            + ", ".join(KINDS)
            + ". Card payments and transfers between own accounts are not spending.",
            "If you cannot tell what the merchant is, still give your best guess; use Uncategorized only when nothing fits.",
            "",
            "Categories and suggested subcategories:",
            json.dumps(cats, ensure_ascii=False),
            "",
            "Reply with exactly one JSON object and nothing else: "
            + '{"merchant_group": str, "category": str, "subcategory": str, "kind": str}',
        ]
    )


def categorize_json_schema(categories: dict[str, list[str]] | None = None) -> dict:
    """JSON schema for the categorize reply, for providers with constrained decoding (Claude structured outputs).

    Used only by the optional enforced-JSON baseline; the tuned model and the default baselines get the prompt alone.
    """
    cats = _taxonomy() if categories is None else categories
    return {
        "type": "object",
        "properties": {
            "merchant_group": {"type": "string"},
            "category": {"type": "string", "enum": sorted(cats)},
            "subcategory": {"type": "string"},
            "kind": {"type": "string", "enum": list(KINDS)},
        },
        "required": ["merchant_group", "category", "subcategory", "kind"],
        "additionalProperties": False,
    }


def __getattr__(name: str):
    if name == "CATEGORIZE_SYSTEM":
        return categorize_system()
    raise AttributeError(name)


def render_categorize_user(inp: dict) -> str:
    lines = [
        f"description: {inp.get('description', '')}",
        f"counterparty: {inp.get('counterparty') or ''}",
        f"issuer_category: {inp.get('issuer_category') or ''}",
        f"amount: {inp.get('amount')}",
        f"account_kind: {inp.get('account_kind') or ''}",
        f"date: {inp.get('date') or ''}",
    ]
    return "Categorize this transaction (negative amount = money out):\n" + "\n".join(lines)


def _strip_fence(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else ""
        if t.rstrip().endswith("```"):
            t = t.rstrip()[:-3]
    return t.strip()


def parse_categorize_output(text: str, categories: dict[str, list[str]] | None = None) -> dict | None:
    """Strict JSON (code fence tolerated). None if malformed or category/kind unknown."""
    try:
        obj = json.loads(_strip_fence(text))
    except (ValueError, TypeError):
        return None
    if not isinstance(obj, dict):
        return None
    out = {}
    for k in ("merchant_group", "category", "subcategory", "kind"):
        v = obj.get(k)
        if not isinstance(v, str):
            return None
        out[k] = v
    cats = _taxonomy() if categories is None else categories
    if out["category"] not in cats or out["kind"] not in KINDS:
        return None
    return out


AGENT_SYSTEM = "\n".join(  # noqa: FLY002
    [
        "You are the household finance assistant for a two-person household. Decisions the household already made are settled rulings: apply them and do not reopen them unless asked.",
        "Use your tools to look things up. Every dollar figure, balance, target, grade and date you write must come from a tool result in this conversation. Call the tools you need (several if useful) and never guess what a tool would return. If a tool says a value is null or unknown, say so.",
        "Sum or compare the amounts that tool results return carefully, and state only figures derived from them. Only the tools you are given exist; never invent a tool.",
        "Write for two busy people reading on a phone: lead with the answer in one or two sentences, then at most a few short bullets with the figures. Plain words, no jargon, no headings.",
        "Sign convention in transaction lists: negative = money out. Card payments and transfers are not spending.",
        "Format: Markdown. Short paragraphs, bullet lists and small tables are fine; no headings, no raw HTML, no images.",
        "Changes need the user's confirmation. If the user's message already confirms the change, call the write tool. Otherwise the write tool returns a preview with needs_confirmation (nothing has changed yet): describe the change in plain words, ask the user to confirm, and stop. Do not call the write tool again until they say yes.",
        "Grading: ratio = actual / prorated target; A <= 0.85, B <= 1.00 (grace 1.02), C <= 1.15, D <= 1.40, else F.",
    ]
)
