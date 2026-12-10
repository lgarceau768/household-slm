"""Sampling settings for the two jobs. Used by the client, the arm and the docs.

Categorize: temperature 0 (greedy), max_tokens 128. The answer is one small JSON object
(merchant_group, category, subcategory, kind), so there is nothing to gain from diversity and
a lot to lose: the same descriptor must always map to the same category (reproducible evals,
stable ledger). 128 tokens fits the JSON with room to spare; a longer reply means the model is
rambling and should be cut off and counted as a parse failure.

Agent: temperature 0.2, top_p 0.9, max_tokens 1024. Tool-call arguments must stay precise
(low temperature), but the final natural-language answer should not read like a template, and
a little nucleus sampling avoids greedy repetition loops over multi-step tool use. 1024 tokens
holds a tool call plus a short explanatory answer.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Sampling:
    temperature: float
    max_tokens: int
    top_p: float | None = None


CATEGORIZE = Sampling(temperature=0.0, max_tokens=128)
AGENT = Sampling(temperature=0.2, top_p=0.9, max_tokens=1024)
