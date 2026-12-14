"""List prices as of 2026-12-10. Sources and confidence for every figure: docs/aws-facts.md."""

from __future__ import annotations

# (input, output) USD per 1M tokens. Bedrock on-demand, global endpoint (checked 2026-12-10).
# Opus/Sonnet match Anthropic's first-party page https://platform.claude.com/docs/en/about-claude/pricing (also
# https://www.economize.cloud/blog/aws-bedrock-pricing/); Haiku is third-party only
# (https://www.logeshwaran.org/2026/10/claude-opus-5-5-on-amazon-bedrock.html), confidence medium.
# Regional (geo) endpoints cost about 10% more: Opus 4.40/22.00, Sonnet 2.20/11.00, Haiku 0.11/0.55. Haiku above
# 100K tokens per request is 0.50/2.50 (not modelled: our calls are far below that).
# The AWS page https://aws.amazon.com/bedrock/pricing/ did not expose its price tables to the check.
CLAUDE_PRICES: dict[str, tuple[float, float]] = {
    "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
}
CACHE_READ_MULT = 0.1
CACHE_WRITE_MULT = 1.25

# SageMaker on-demand USD/hour.
# Verified 2026-12-11 with the AWS Price List API (us-west-2, where training and serving run): ml.g5.2xlarge
# 1.515 for both hosting and training (kept at 1.52 so recorded costs stay reproducible; 0.3% high),
# ml.g6e.xlarge 2.61 training / 2.6054 hosting, ml.p5.4xlarge 7.91 hosting.
# ml.g5.xlarge and ml.g6.xlarge are UNVERIFIED figures carried over from before 2026-12-10: the official page lists no price
# for them. EC2 on-demand reference only (instances.vantage.sh, not SageMaker prices; SageMaker ml.* typically
# carries a markup, about 25% for g5.2xlarge): g5.xlarge 1.006, g5.2xlarge 1.212, g6.xlarge 0.805,
# g6e.xlarge 1.861. Check the AWS pricing page or the Billing console before quoting them.
GPU_HOURLY: dict[str, float] = {
    "ml.g5.xlarge": 1.408,
    "ml.g5.2xlarge": 1.52,
    "ml.g6.2xlarge": 1.222,  # hosting, Price List API 2026-12-14 (us-west-2)
    "ml.g5.4xlarge": 2.03,  # hosting, Price List API 2026-12-14 (us-west-2)
    "ml.g6.xlarge": 1.222,
    "ml.g6e.xlarge": 2.61,
    "ml.g6e.2xlarge": 2.8026,  # training, Price List API 2026-12-11
    "ml.p5.4xlarge": 7.91,
    "ml.g6e.12xlarge": 13.1158,  # hosting, us-west-2, Price List API 2026-12-12 (Qwen4 fallback)
    # ESTIMATE, not from the Price List API: EC2 g6e.24xlarge 15.066 (instances.vantage.sh, 2026-12-14) x 1.25, the
    # same markup ml.g6e.12xlarge shows over its EC2 price (10.4926 -> 13.1158). Verify before quoting.
    "ml.g6e.24xlarge": 18.8325,
}
GPU_HOURLY_UNVERIFIED = frozenset({"ml.g5.xlarge", "ml.g6.xlarge", "ml.g6e.24xlarge"})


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
