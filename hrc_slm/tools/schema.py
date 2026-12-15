"""JSON Schemas for the 10 agent tools, mirroring HRC's `apps/server/src/api.ts` routes."""

from __future__ import annotations

import copy
from typing import Any

_DATE = {"type": "string", "pattern": r"^\d{4}-\d{2}-\d{2}$"}


def _tool(
    name: str, description: str, properties: dict[str, Any], required: list[str], route: str, write: bool
) -> dict:
    return {
        "name": name,
        "description": description,
        "route": route,
        "write": write,
        "input_schema": {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        },
    }


TOOLS: list[dict] = [
    _tool(
        "get_report_card",
        "Get the household's monthly report card: a letter grade and ratio (actual spend vs prorated target) for each "
        "budget line, the overall GPA, and how the relief pool was applied. Use for questions like 'how are we doing "
        "this month?' or 'which line is over budget?'. Defaults to the current month.",
        {
            "period": {
                "type": "string",
                "pattern": r"^\d{4}-\d{2}$",
                "description": "Month as YYYY-MM. Omit for the current month.",
            }
        },
        [],
        "GET /report",
        False,
    ),
    _tool(
        "get_dashboard",
        "Get the dashboard summary: active alerts, how much is left to spend this month, and the debt payoff plan. "
        "Use for 'what should I know right now?' or 'how much can we still spend?'.",
        {},
        [],
        "GET /dashboard",
        False,
    ),
    _tool(
        "search_transactions",
        "Search transactions, newest first. All filters are optional and combine with AND. Amounts are signed: "
        "spending is negative, refunds and income positive. Use to answer questions about specific purchases, "
        "merchants, or category totals; sum the returned amounts yourself.",
        {
            "start": {**_DATE, "description": "Earliest date, inclusive (YYYY-MM-DD)."},
            "end": {**_DATE, "description": "Latest date, inclusive (YYYY-MM-DD)."},
            "merchant": {
                "type": "string",
                "description": "Case-insensitive substring matched against description and merchant name.",
            },
            "category": {
                "type": "string",
                "description": "Exact category name, e.g. 'Dining'. Use list_categories for valid names.",
            },
            "min_amount": {"type": "number", "description": "Minimum absolute amount in dollars."},
            "max_amount": {"type": "number", "description": "Maximum absolute amount in dollars."},
            "limit": {
                "type": "integer",
                "minimum": 1,
                "maximum": 500,
                "description": "Max rows to return. Default 500.",
            },
        },
        [],
        "GET /transactions",
        False,
    ),
    _tool(
        "get_budget",
        "Get the budget lines: item name, monthly target, kind (spend, bill, info, buffer, personal, debt, subtotal), "
        "and which categories or merchants map to each line. Use before changing a target.",
        {},
        [],
        "GET /budget",
        False,
    ),
    _tool(
        "get_plan",
        "Get the household plan: decisions, debts with APR and promo terms, trips, goals, and personal allowances. "
        "Use for questions about debt payoff, upcoming trips, or who has what allowance.",
        {},
        [],
        "GET /settings",
        False,
    ),
    _tool(
        "list_categories",
        "List every category with its subcategories. Call this before categorizing a transaction or creating a rule "
        "so you use exact names.",
        {},
        [],
        "GET /categories",
        False,
    ),
    _tool(
        "set_budget_target",
        "Change the monthly target for one budget line. This modifies the household's budget and re-grades the month, "
        "so confirm the new amount with the user first.",
        {
            "item": {
                "type": "string",
                "minLength": 1,
                "description": "Exact budget line name as returned by get_budget.",
            },
            "target": {
                "type": "number",
                "minimum": 0,
                "maximum": 1000000,
                "description": "New full-month target in dollars.",
            },
        },
        ["item", "target"],
        "PATCH /budget/:item",
        True,
    ),
    _tool(
        "categorize_transaction",
        "Set the category and subcategory of one transaction. This overrides the automatic classification and "
        "re-grades the month, so confirm with the user first.",
        {
            "id": {
                "type": "string",
                "minLength": 1,
                "description": "Transaction id from search_transactions.",
            },
            "category": {
                "type": "string",
                "minLength": 1,
                "description": "Category name from list_categories.",
            },
            "subcategory": {"type": ["string", "null"], "description": "Subcategory name, or null for none."},
        },
        ["id", "category"],
        "PATCH /transactions/:id",
        True,
    ),
    _tool(
        "create_rule",
        "Create a classification rule so every matching transaction, past and future, gets the given category. "
        "The pattern is a case-insensitive regular expression tested against the chosen field. Confirm with the user first.",
        {
            "pattern": {
                "type": "string",
                "minLength": 1,
                "description": "Case-insensitive regex, e.g. 'trader joe'.",
            },
            "field": {
                "type": "string",
                "enum": ["description", "merchant", "counterparty", "issuer_category"],
                "description": (
                    "Which transaction field the pattern is matched against. Default description (the raw "
                    "bank text, often truncated or prefixed, e.g. 'TST* QUEEN CITY C'). To catch every "
                    "charge from a merchant, use 'merchant' (the clean name shown in search results)."
                ),
            },
            "category": {"type": "string", "minLength": 1, "description": "Category to assign."},
            "subcategory": {"type": ["string", "null"], "description": "Subcategory to assign, or null."},
        },
        ["pattern", "category"],
        "POST /rules",
        True,
    ),
    _tool(
        "mark_reimbursable",
        "Mark transactions as reimbursable (e.g. paid back by an employer) so they are excluded from household "
        "spend. Confirm with the user first.",
        {
            "ids": {
                "type": "array",
                "items": {"type": "string", "minLength": 1},
                "minItems": 1,
                "maxItems": 500,
                "description": "Transaction ids from search_transactions.",
            },
        },
        ["ids"],
        "POST /transactions/reimbursable",
        True,
    ),
]

# Offered only by pipeline v3 (tools_for("v3")); never part of TOOLS, so what pipeline v2 sends is unchanged. The
# route is a pseudo-route: the sum runs in the simulator / the app's own code, not on an HRC endpoint.
SUM_TOOL: dict = _tool(
    "sum_transactions",
    "Add up transactions by id and return the exact total. Use it whenever an answer needs a total over two or more "
    "charges (a trip, a merchant, a date range, a month's category) instead of adding amounts yourself, and quote its "
    "total.",
    {
        "ids": {
            "type": "array",
            "items": {"type": "string", "minLength": 1},
            "minItems": 1,
            "maxItems": 200,
            "description": "Transaction ids from search_transactions.",
        },
    },
    ["ids"],
    "LOCAL sum",
    False,
)
V3_EXTRA_TOOLS: list[dict] = [SUM_TOOL]
V3_ONLY_TOOLS: frozenset[str] = frozenset(t["name"] for t in V3_EXTRA_TOOLS)

TOOLS_BY_NAME: dict[str, dict] = {t["name"]: t for t in [*TOOLS, *V3_EXTRA_TOOLS]}
READ_TOOLS: frozenset[str] = frozenset(n for n, t in TOOLS_BY_NAME.items() if not t["write"])
WRITE_TOOLS: frozenset[str] = frozenset(n for n, t in TOOLS_BY_NAME.items() if t["write"])


def tools_for(pipeline: str = "v2") -> list[dict]:
    """The tool list a pipeline offers. "v2" is TOOLS as recorded; "v3" corrects descriptions, drops the tools in
    hrc_slm.tools.pipeline.REMOVED_TOOLS (mark_reimbursable) and appends V3_EXTRA_TOOLS (sum_transactions). The
    argument schemas of the ten recorded tools never change."""
    if pipeline == "v2":
        return TOOLS
    from hrc_slm.tools import pipeline as p

    out = [t for t in copy.deepcopy(TOOLS) if t["name"] not in p.REMOVED_TOOLS]
    for t in out:
        t["description"] = p.TOOL_DESCRIPTIONS.get(t["name"], t["description"])
        for (tool, arg), text in p.PARAM_DESCRIPTIONS.items():
            if tool == t["name"]:
                t["input_schema"]["properties"][arg]["description"] = text
    return out + copy.deepcopy(V3_EXTRA_TOOLS)


def to_anthropic_tools(pipeline: str = "v2") -> list[dict]:
    """Anthropic Messages API tool format."""
    return [
        {"name": t["name"], "description": t["description"], "input_schema": copy.deepcopy(t["input_schema"])}
        for t in tools_for(pipeline)
    ]


def to_openai_tools(pipeline: str = "v2") -> list[dict]:
    """OpenAI / Qwen chat-template tool format."""
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": copy.deepcopy(t["input_schema"]),
            },
        }
        for t in tools_for(pipeline)
    ]
