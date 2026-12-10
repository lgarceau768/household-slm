"""List prices as of 2026-12-10. GPU prices: verify before quoting."""

from __future__ import annotations

# (input, output) USD per 1M tokens
CLAUDE_PRICES: dict[str, tuple[float, float]] = {
    "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
}
CACHE_READ_MULT = 0.1
CACHE_WRITE_MULT = 1.25

# SageMaker on-demand us-east-1 USD/hour. VERIFY BEFORE QUOTING.
GPU_HOURLY: dict[str, float] = {
    "ml.g5.xlarge": 1.408,
    "ml.g5.2xlarge": 1.515,
    "ml.g6.xlarge": 1.222,
    "ml.g6e.xlarge": 2.699,
}


def cost_claude(model: str, usage: dict) -> float:
    """usage keys: input_tokens, output_tokens, cache_read_input_tokens, cache_creation_input_tokens."""
    if model not in CLAUDE_PRICES:
        raise KeyError(f"unknown model {model!r}")
    pin, pout = CLAUDE_PRICES[model]
    total = (
        usage.get("input_tokens", 0) * pin
        + usage.get("output_tokens", 0) * pout
        + usage.get("cache_read_input_tokens", 0) * pin * CACHE_READ_MULT
        + usage.get("cache_creation_input_tokens", 0) * pin * CACHE_WRITE_MULT
    )
    return total / 1e6


def cost_gpu(instance: str, seconds: float) -> float:
    if instance not in GPU_HOURLY:
        raise KeyError(f"unknown instance {instance!r}")
    return GPU_HOURLY[instance] * seconds / 3600.0
