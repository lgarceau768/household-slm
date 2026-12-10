import pytest

from hrc_slm.pricing import cost_claude, cost_gpu


def test_claude_cost():
    assert cost_claude(
        "claude-opus-5-5", {"input_tokens": 1_000_000, "output_tokens": 1_000_000}
    ) == pytest.approx(24)
    c = cost_claude(
        "claude-haiku-5-5", {"cache_read_input_tokens": 1_000_000, "cache_creation_input_tokens": 1_000_000}
    )
    assert c == pytest.approx(0.01 + 0.125)


def test_gpu_cost():
    assert cost_gpu("ml.g5.xlarge", 3600) == pytest.approx(1.408)
    with pytest.raises(KeyError):
        cost_gpu("nope", 1)
    with pytest.raises(KeyError):
        cost_claude("nope", {})
