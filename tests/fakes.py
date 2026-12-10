"""Small fakes for offline tests."""

from __future__ import annotations

from types import SimpleNamespace

CATS = {"Groceries": ["Supermarket"], "Dining & Bars": ["Coffee"], "Uncategorized": []}


def make_row(
    i: int, merchant="Harris Teeter", category="Groceries", sub="Supermarket", split="test", seen=True
):
    return {
        "id": f"r{i}",
        "split": split,
        "input": {
            "description": f"{merchant} #{i}",
            "counterparty": merchant,
            "issuer_category": None,
            "amount": -12.5,
            "account_kind": "credit",
            "date": "2026-01-02",
        },
        "target": {"merchant_group": merchant, "category": category, "subcategory": sub, "kind": "spend"},
        "meta": {"seen_brand": seen},
    }


class FakeAnthropicClient:
    """Mimics client.messages.create."""

    def __init__(self, text: str):
        self.text = text
        self.calls: list[dict] = []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kw):
        self.calls.append(kw)
        usage = SimpleNamespace(
            input_tokens=1000, output_tokens=100, cache_read_input_tokens=0, cache_creation_input_tokens=0
        )
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=self.text)], usage=usage)
