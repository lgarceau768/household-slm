import json
import math

import pytest

from hrc_slm import cost
from hrc_slm.pricing import GPU_HOURLY, cost_claude

CFG = {
    "calls_per_household_month": {"categorize": 100, "ask": 10},
    "households": [1, 10, 100, 1000],
    "max_households": 10000,
    "reference_households": 1000,
    "training": {"instance": "ml.g5.2xlarge", "usd_per_hour": None, "gpu_hours": 12, "amortize_months": 12},
    "endpoint": {
        "instance": "ml.g5.2xlarge", "usd_per_hour": None, "hours_per_month": 730,
        "min_instances": 1, "target_utilization": 0.5, "active_hours_fraction": 0.1,
    },
    "capacity_seconds_per_call": {"categorize": 0.5, "ask": 8.0},
}  # fmt: skip


def result(task, arm, n=4, in_tok=1000, out_tok=50, lat=0.5, quality=0.9, wall=None, runid="r1"):
    preds = [
        {"id": str(i), "latency_s": lat, "usage": {"input_tokens": in_tok, "output_tokens": out_tok}}
        for i in range(n)
    ]
    body = {"task": task, "arm": arm, "runid": runid, "predictions": preds}
    body["metrics"] = {"overall": {"category_acc" if task == "categorize" else "answer_numeric_acc": quality}}
    if wall is not None:
        body["wall_seconds"] = wall
    return body


@pytest.fixture
def results_dir(tmp_path):
    d = tmp_path / "results"
    d.mkdir()
    specs = {"haiku": 0.80, "sonnet": 0.90, "opus": 0.95}
    for fam, q in specs.items():
        arm = f"claude:claude-{fam}-5-5"
        for task in ("categorize", "agent"):
            toks = (1000, 50) if task == "categorize" else (6000, 400)
            body = result(task, arm, in_tok=toks[0], out_tok=toks[1], quality=q)
            (d / f"{task}_{fam}_r1.json").write_text(json.dumps(body))
    (d / "categorize_tuned_r1.json").write_text(
        json.dumps(result("categorize", "openai-compat:sm-tuned", quality=0.88, wall=2.0))  # 0.5 s/call
    )
    (d / "agent_tuned_r1.json").write_text(
        json.dumps(result("agent", "openai-compat:sm-tuned", quality=0.7, wall=24.0))  # 6 s/call
    )
    (d / "junk.json").write_text("not json")
    return d


def test_load_results_keeps_latest_run_and_skips_junk(results_dir):
    (results_dir / "categorize_haiku_r2.json").write_text(
        json.dumps(result("categorize", "claude:claude-haiku-5-5", quality=0.5, runid="r2"))
    )
    stats = cost.load_results(results_dir)
    h = [s for s in stats if s.family == "haiku" and s.task == "categorize"]
    assert len(h) == 1 and h[0].runid == "r2" and h[0].quality == 0.5
    assert len(stats) == 8


def test_bedrock_arm_names_map_to_family():
    assert cost.claude_family("claude:anthropic.claude-opus-5-5") == "opus"
    assert cost.claude_family("openai-compat:http://x/haiku") is None


def test_frontier_cost_uses_measured_tokens(results_dir):
    m = cost.build_model(CFG, cost.load_results(results_dir))
    per_cat = cost_claude("claude-sonnet-5-5", {"input_tokens": 1000, "output_tokens": 50})
    per_ask = cost_claude("claude-sonnet-5-5", {"input_tokens": 6000, "output_tokens": 400})
    assert m.frontier_cost["sonnet"]["categorize"] == pytest.approx(per_cat)
    assert cost.frontier_monthly(m, "sonnet", 10) == pytest.approx(10 * (100 * per_cat + 10 * per_ask))


def test_service_seconds_measured_then_assumed(results_dir):
    m = cost.build_model(CFG, cost.load_results(results_dir))
    assert m.service_s == {"categorize": 0.5, "ask": 6.0}
    assert m.selfhosted_arm == "openai-compat:sm-tuned"
    (results_dir / "agent_tuned_r1.json").unlink()
    m = cost.build_model(CFG, cost.load_results(results_dir))
    assert m.service_s["ask"] == 8.0
    assert any("assumed" in w for w in m.warnings)


def test_missing_task_excludes_frontier_arm(results_dir):
    (results_dir / "agent_opus_r1.json").unlink()
    m = cost.build_model(CFG, cost.load_results(results_dir))
    assert "opus" not in m.frontier_cost
    assert any("opus" in w for w in m.warnings)


def test_sagemaker_always_on_floor_and_scaling(results_dir):
    m = cost.build_model(CFG, cost.load_results(results_dir))
    rate = GPU_HOURLY["ml.g5.2xlarge"]
    train = 12 * rate / 12
    assert cost.sagemaker_monthly(m, 1, "always_on") == pytest.approx(730 * rate + train)
    n = 100_000  # busy = n*(100*0.5 + 10*6) = 110 s each -> needs several instances
    busy = n * 110
    need = math.ceil(busy / (730 * 3600 * 0.5))
    assert need > 1
    assert cost.sagemaker_monthly(m, n, "always_on") == pytest.approx(need * 730 * rate + train)


def test_scale_to_zero_cheaper_for_one_household_and_converges(results_dir):
    m = cost.build_model(CFG, cost.load_results(results_dir))
    assert cost.active_fraction(m, 1, "scale_to_zero") == pytest.approx(0.1)
    assert cost.sagemaker_monthly(m, 1, "scale_to_zero") < cost.sagemaker_monthly(m, 1, "always_on")
    assert cost.active_fraction(m, 1000, "scale_to_zero") == pytest.approx(1.0)
    assert cost.sagemaker_monthly(m, 1000, "scale_to_zero") == pytest.approx(
        cost.sagemaker_monthly(m, 1000, "always_on")
    )


def test_break_even_is_stable_crossing(results_dir):
    m = cost.build_model(CFG, cost.load_results(results_dir))
    for fam in ("haiku", "sonnet", "opus"):
        n = cost.break_even(m, fam, "always_on")
        if n is None:
            continue
        assert cost.sagemaker_monthly(m, n, "always_on") <= cost.frontier_monthly(m, fam, n)
        if n > 1:
            assert cost.sagemaker_monthly(m, n - 1, "always_on") > cost.frontier_monthly(m, fam, n - 1)
    # pricier models break even sooner (or at all)
    assert cost.break_even(m, "opus", "always_on") <= cost.break_even(m, "sonnet", "always_on")
    # one household never beats Haiku with a 24/7 GPU
    assert (cost.break_even(m, "haiku", "always_on") or 10**9) > 1


def test_break_even_none_when_never(results_dir):
    cfg = {**CFG, "max_households": 5}
    m = cost.build_model(cfg, cost.load_results(results_dir))
    assert cost.break_even(m, "haiku", "always_on") is None


def test_run_writes_csv_and_vega_without_matplotlib(results_dir, tmp_path, monkeypatch):
    import builtins

    import yaml

    real_import = builtins.__import__

    def no_mpl(name, *a, **k):
        if name.startswith("matplotlib"):
            raise ImportError(name)
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_mpl)
    cfg_path = tmp_path / "cost.yaml"
    cfg_path.write_text(yaml.safe_dump(CFG))
    out = tmp_path / "out"
    r = cost.run(results_dir, cfg_path, out)
    for name in ("monthly_cost.csv", "break_even.csv", "arms.csv", "report.md"):
        assert (out / name).exists()
    assert (out / "monthly_vs_households.vl.json").exists()
    spec = json.loads((out / "quality_vs_cost.vl.json").read_text())
    assert {v["arm"] for v in spec["data"]["values"]} >= {"claude:claude-haiku-5-5", "openai-compat:sm-tuned"}
    assert "Break-even" in r["report"]
    header = (out / "monthly_cost.csv").read_text().splitlines()[0]
    assert "bedrock_opus" in header and "sagemaker_scale_to_zero" in header


def test_run_writes_png_when_matplotlib_available(results_dir, tmp_path):
    pytest.importorskip("matplotlib")
    import yaml

    cfg_path = tmp_path / "cost.yaml"
    cfg_path.write_text(yaml.safe_dump(CFG))
    cost.run(results_dir, cfg_path, tmp_path / "out")
    assert (tmp_path / "out" / "monthly_vs_households.png").stat().st_size > 0
    assert (tmp_path / "out" / "quality_vs_cost.png").stat().st_size > 0


def test_no_frontier_results_is_an_error(tmp_path):
    import yaml

    cfg_path = tmp_path / "cost.yaml"
    cfg_path.write_text(yaml.safe_dump(CFG))
    (tmp_path / "r").mkdir()
    with pytest.raises(SystemExit):
        cost.run(tmp_path / "r", cfg_path, tmp_path / "o")
