"""scripts/cost_curve.py: per-lane break-even from tiny fake result files (offline)."""

import importlib.util
import json
from pathlib import Path

import pytest

from hrc_slm.pricing import cost_claude

_spec = importlib.util.spec_from_file_location(
    "cost_curve", Path(__file__).parents[1] / "scripts" / "cost_curve.py"
)
cc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cc)

CFG = """
calls_per_household_month: {categorize: 100, ask: 10}
households: [1, 10]
max_households: 1000
reference_households: 100
training: {instance: ml.g5.2xlarge, usd_per_hour: null, gpu_hours: 12, amortize_months: 12}
endpoint: {instance: ml.g5.2xlarge, usd_per_hour: 1.0, hours_per_month: 730, min_instances: 1,
           target_utilization: 0.5, active_hours_fraction: 0.1}
capacity_seconds_per_call: {categorize: 0.5, ask: 8.0}
"""


def _result(task, arm, lat, in_tok, out_tok, runid="r1", concurrency=None):
    preds = [
        {"latency_s": lat, "usage": {"input_tokens": in_tok, "output_tokens": out_tok}} for _ in range(4)
    ]
    body = {"task": task, "arm": arm, "runid": runid, "predictions": preds, "metrics": {"overall": {}}}
    if concurrency:
        body["concurrency"] = concurrency
    return body


@pytest.fixture
def setup(tmp_path):
    d = tmp_path / "results"
    d.mkdir()
    files = {
        "c_haiku": _result("categorize", "bedrock:claude-haiku-5-5", 0.5, 1000, 50),
        "c_haiku_json": _result("categorize", "bedrock:claude-haiku-5-5+json", 0.5, 9000, 50),
        "c_sonnet": _result("categorize", "bedrock:claude-sonnet-5-5", 0.5, 1000, 50),
        "c_tuned": _result("categorize", "sagemaker:hrc-slm-tuned", 0.8, 600, 20, concurrency=8),
        "a_haiku": _result("agent", "bedrock:claude-haiku-5-5", 3.0, 9000, 400),
        "a_tuned": _result("agent", "sagemaker:hrc-slm-tuned", 8.0, 6000, 100),
    }
    for k, b in files.items():
        (d / f"{k}.json").write_text(json.dumps(b))
    cfg = tmp_path / "cost.yaml"
    cfg.write_text(CFG)
    return d, cfg


def test_lane_inputs_use_plain_claude_arms_and_throughput(setup):
    d, cfg = setup
    r = cc.build(d, cfg)
    cat = r["lanes"]["categorize"]["inputs"]
    assert set(cat["claude"]) == {"haiku", "sonnet"}  # +json arm not on the curve
    assert cat["claude"]["haiku"]["usd_per_call"] == pytest.approx(
        cost_claude("claude-haiku-5-5", {"input_tokens": 1000, "output_tokens": 50})
    )
    assert cat["selfhosted"]["service_s"] == pytest.approx(0.8 / 8)  # latency under concurrency 8
    assert cat["selfhosted"]["latency_mean_s"] == pytest.approx(0.8)
    assert r["lanes"]["agent"]["inputs"]["selfhosted"]["service_s"] == pytest.approx(8.0)


def test_extra_candidate_gets_its_own_service_time_and_break_even(setup):
    d, cfg = setup
    (d / "c_q35.json").write_text(
        json.dumps(_result("categorize", "sagemaker:hrc-slm-tuned-qwen35", 1.6, 600, 20, concurrency=8))
    )
    r = cc.build(d, cfg)
    cat = r["lanes"]["categorize"]
    assert cat["inputs"]["selfhosted"]["arm"] == "sagemaker:hrc-slm-tuned"  # primary excludes the extra
    assert cat["inputs"]["extra"]["qwen35"]["service_s"] == pytest.approx(1.6 / 8)
    assert "sagemaker_always_on_qwen35" in cat["curves"]
    assert "sagemaker_always_on_qwen35_vs_haiku" in cat["break_even"]
    assert r["lanes"]["agent"]["inputs"]["extra"] == {}  # no agent run for the candidate: no line


def test_always_on_is_flat_until_capacity_then_steps(setup):
    _, cfg = setup
    c = cc.cost.load_config(cfg)
    train = cc.cost.training_monthly(c)
    one = 730 * 1.0
    assert cc.sagemaker_monthly(c, 10, 1.0, "always_on", 100) == pytest.approx(one + train)
    cap = 730 * 3600 * 0.5  # calls one instance carries at 1 s/call, 50% utilization
    assert cc.sagemaker_monthly(c, cap + 1, 1.0, "always_on", 100) == pytest.approx(2 * one + train)


def test_scale_to_zero_one_household_pays_its_active_fraction(setup):
    _, cfg = setup
    c = cc.cost.load_config(cfg)
    got = cc.sagemaker_monthly(c, 100, 0.1, "scale_to_zero", 100)  # exactly one household
    assert got == pytest.approx(0.1 * 730 * 1.0 + cc.cost.training_monthly(c))


def test_break_even_is_stable_from_the_crossing_up():
    vols = [1, 10, 100, 1000]
    assert cc.break_even(lambda v: 50.0, lambda v: v * 0.1, vols) == 1000
    assert cc.break_even(lambda v: 50.0 + v, lambda v: v * 0.1, vols) is None
    # a crossing that reverses at the top does not count
    assert cc.break_even(lambda v: 50.0 if v < 1000 else 1e9, lambda v: v, vols) is None


def test_outputs_written_with_household_marker(setup, tmp_path):
    d, cfg = setup
    r = cc.build(d, cfg)
    paths = cc.write(r, tmp_path / "out" / "cost_curve")
    assert [p.suffix for p in paths] == [".json", ".csv", ".md"]
    body = json.loads(paths[0].read_text())
    lane = body["lanes"]["categorize"]
    assert lane["household_volume"] == cc.ASSUME["household_volume"]["categorize"]
    assert "sagemaker_always_on_vs_haiku" in lane["break_even"]
    assert lane["monthly_at_household"]["local_gguf_estimate"] < lane["monthly_at_household"]["claude_haiku"]
    assert "Local GGUF" not in paths[2].read_text() or "estimate" in paths[2].read_text()
    rows = paths[1].read_text().splitlines()
    assert rows[0] == "lane,volume_per_month,option,usd_per_month" and len(rows) > 100
