"""Sampling settings per lane: the one config used by the eval arms, the serve CLI (invoke, smoke) and the demo.

HRC (TypeScript, separate repo) mirrors these values by hand; see docs/tech/inference-pipeline.md.

Categorize: greedy (temperature 0), max_tokens 128. The answer is one small JSON object
(merchant_group, category, subcategory, kind), so diversity has no value and determinism does: the same
descriptor must always map to the same category (reproducible evals, stable ledger). 128 tokens fits the
JSON with room to spare; a longer reply means the model is rambling, so it is cut off and counted as a
parse failure (that bound is also what makes greedy safe: a repetition loop costs at most 128 tokens).

Agent: temperature 0.2, top_p 0.9, max_tokens 1024. Tool names and arguments (dates, budget item names,
amounts) must be exact, which argues for greedy. But a multi-step tool loop is where greedy decoding
degenerates (the Qwen3 card warns that greedy decoding can cause endless repetition), and the tuned model
was trained on teacher trajectories with varied wording. A low temperature with a 0.9 nucleus keeps the
argument tokens effectively deterministic (their top token carries almost all the mass) while breaking
ties that would otherwise loop. Qwen's card suggests temperature 0.7, top_p 0.8, top_k 20 for
non-thinking chat; that targets open-ended chat, not exact tool arguments, so we stay lower. 1024 tokens
holds a tool call plus a short explanatory answer.

These are the values every v1 eval ran with (unchanged since 2026-12-10), so v1 and v2 results compare
like for like. Changing them invalidates that comparison: re-run every self-hosted arm if you do.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Sampling:
    temperature: float
    max_tokens: int
    top_p: float | None = None

    def kwargs(self) -> dict:
        """Keyword arguments for SageMakerChatClient.chat."""
        return {"temperature": self.temperature, "top_p": self.top_p, "max_tokens": self.max_tokens}

    def request_fields(self) -> dict:
        """The OpenAI chat-completions body fields for this setting (top_p omitted when unset)."""
        out: dict = {"temperature": self.temperature, "max_tokens": self.max_tokens}
        if self.top_p is not None:
            out["top_p"] = self.top_p
        return out


CATEGORIZE = Sampling(temperature=0.0, max_tokens=128)
AGENT = Sampling(temperature=0.2, top_p=0.9, max_tokens=1024)
LANES: dict[str, Sampling] = {"categorize": CATEGORIZE, "agent": AGENT}


def lane_of(p: Sampling) -> str:
    """The lane whose temperature and top_p p uses (for request logs; max_tokens may be raised), else "custom"."""
    return next(
        (name for name, s in LANES.items() if (s.temperature, s.top_p) == (p.temperature, p.top_p)), "custom"
    )


# Endpoint context window (vLLM max_model_len). Training used max_seq_length 8192, but agent conversations grow with
# tool results; one prompt of 8,293 tokens hit the old 8192 limit and the LMI rolling batch never recovered (every
# later request failed). 16384 fits Qwen3-8B fp16 on one A10G (about 2.4 GB of KV cache per full-length sequence).
MAX_CONTEXT_TOKENS = 16384
# Conservative characters-per-token for the client-side length guard (JSON-heavy tool results tokenize densely).
GUARD_CHARS_PER_TOKEN = 2.8


class ContextTooLong(Exception):
    """The request would exceed the endpoint's context window. Raised before sending: an over-long prompt makes LMI
    reject it and can leave the rolling batch broken for every later request."""
