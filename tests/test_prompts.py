import json

import pytest

from hrc_slm import prompts
from tests.fakes import CATS

GOOD = {
    "merchant_group": "Harris Teeter",
    "category": "Groceries",
    "subcategory": "Supermarket",
    "kind": "spend",
}


def test_system_lists_taxonomy():
    s = prompts.categorize_system(CATS)
    assert "Groceries" in s and "kind is one of" in s


def test_render_user():
    u = prompts.render_categorize_user({"description": "HT 123", "amount": -5})
    assert "HT 123" in u and "-5" in u


def test_parse_ok_and_fence():
    assert prompts.parse_categorize_output(json.dumps(GOOD), CATS) == GOOD
    assert prompts.parse_categorize_output("```json\n" + json.dumps(GOOD) + "\n```", CATS) == GOOD


@pytest.mark.parametrize(
    "text",
    [
        "nope",
        "[]",
        json.dumps({**GOOD, "category": "Bogus"}),
        json.dumps({**GOOD, "kind": "x"}),
        json.dumps({"category": "Groceries"}),
        json.dumps({**GOOD, "subcategory": 3}),
    ],
)
def test_parse_rejects(text):
    assert prompts.parse_categorize_output(text, CATS) is None


def test_agent_system_mentions_tools():
    assert "tools" in prompts.AGENT_SYSTEM and "never invent a tool" in prompts.AGENT_SYSTEM
