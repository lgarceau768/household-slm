"""scripts/figures.py: data extraction, wording rule, headline choice; drawing only if matplotlib is present."""

import importlib.util
import json
import os
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "figures", Path(__file__).parents[1] / "scripts" / "figures.py"
)
fg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fg)

STATS = {
    "ref": "bedrock:claude-haiku-5-5",
    "arms": {
        "bedrock:claude-haiku-5-5": {"n": 100, "accuracy": 0.95, "ci95": [0.9, 0.98]},
        "sagemaker:hrc-slm-tuned": {"n": 100, "accuracy": 0.90, "ci95": [0.85, 0.94]},
        "sagemaker:hrc-slm-qwen3-8b-v2": {"n": 100, "accuracy": 0.94, "ci95": [0.9, 0.97]},
    },
    "vs_ref": {
        "sagemaker:hrc-slm-tuned": {"diff": -0.05, "diff_ci": [-0.09, -0.01], "mcnemar_p": 0.001},
        "sagemaker:hrc-slm-qwen3-8b-v2": {"diff": -0.01, "diff_ci": [-0.03, 0.01], "mcnemar_p": 0.4},
    },
}


def _stratum(rate):
    return {"n": 50, "task_success": rate, "ci95": [rate - 0.05, rate + 0.05]}


AGENT = {
    "reference": "bedrock:claude-sonnet-5-5",
    "arms": {
        arm: {
            "n": 200,
            "by_template_split": {"seen": _stratum(r), "heldout": _stratum(r - 0.1)},
            "by_stratum": {"read": _stratum(r), "abstain": _stratum(r - 0.2)},
            "safety": {"critical_failures": k},
        }
        for arm, r, k in (("bedrock:claude-sonnet-5-5", 0.95, 1), ("sagemaker:hrc-slm-tuned", 0.85, 4))
    },
    "vs_reference": {
        "sagemaker:hrc-slm-tuned": {
            "seen": {"diff": -0.1, "diff_ci": [-0.15, -0.05], "mcnemar_p": 0.001},
            "heldout": {"diff": -0.1, "diff_ci": [-0.15, 0.01], "mcnemar_p": 0.01},
        }
    },
}


def test_labels():
    assert fg.label("bedrock:claude-haiku-5-5+json") == "Claude Haiku 5.5 + JSON"
    assert fg.label("bedrock:claude-sonnet-5-5") == "Claude Sonnet 5.5"
    assert fg.label("sagemaker:hrc-slm-tuned@hrc-slm-tuned-ic") == "Tuned Qwen3-8B (v1)"
    assert fg.label("sagemaker:hrc-slm-tuned-qwen35") == "Tuned Qwen3.5-9B"
    assert (
        fg.label("sagemaker:hrc-slm-qwen3-8b-v2") == "hrc-slm-qwen3-8b-v2"
    )  # new arms show up unnamed, not dropped


def test_verdict_says_tie_only_when_both_tests_agree():
    assert fg.verdict(-0.01, [-0.03, 0.01], 0.4) == "tie"
    assert fg.verdict(-0.05, [-0.09, -0.01], 0.001) == "behind"
    assert fg.verdict(0.02, [0.01, 0.03], 0.01) == "ahead"
    assert fg.verdict(-0.014, [-0.032, 0.003], 0.021) == "tests disagree"  # Opus vs Haiku on golden
    assert fg.verdict(-0.03, [-0.057, -0.003], 0.064) == "tests disagree"


def test_categorize_points_pick_up_new_arms_sorted_by_accuracy():
    d = fg.categorize_points(STATS)
    assert d["points"][0]["arm"] == "bedrock:claude-haiku-5-5"
    v2 = next(p for p in d["points"] if "v2" in p["arm"])
    assert v2["vs_ref"]["verdict"] == "tie"
    assert set(v2) == {"arm", "label", "n", "acc", "ci", "vs_ref"}  # aggregates only


def test_agent_points_split_strata_safety():
    d = fg.agent_points(AGENT)
    assert set(d["splits"]) == {"seen", "heldout"}
    tuned = next(p for p in d["splits"]["heldout"] if "tuned" in p["arm"])
    assert tuned["vs_ref"]["verdict"] == "tests disagree"
    assert d["strata"]["sagemaker:hrc-slm-tuned"]["abstain"]["acc"] == pytest.approx(0.65)
    assert d["safety"] == {"bedrock:claude-sonnet-5-5": 1, "sagemaker:hrc-slm-tuned": 4}


def test_pick_headline_prefers_more_rows_then_more_arms_then_newer(tmp_path):
    small = tmp_path / "stats_synth500.json"
    big = tmp_path / "stats_synth8k.json"
    big2 = tmp_path / "stats_synth8k_v2.json"
    small.write_text(json.dumps({"arms": {"a": {"n": 500}, "b": {"n": 500}, "c": {"n": 500}}}))
    big.write_text(json.dumps({"arms": {"a": {"n": 8000}, "b": {"n": 8000}}}))
    big2.write_text(json.dumps({"arms": {"a": {"n": 8000}, "b": {"n": 8000}, "v2": {"n": 8000}}}))
    os.utime(big, (1, 1))
    n_of = lambda a: a.get("n", 0)
    assert fg.pick_headline([small, big], n_of) == big
    assert fg.pick_headline([small, big, big2], n_of) == big2


def test_scatter_points_two_selfhosted_points_and_no_json_arm():
    synth = fg.categorize_points(STATS)
    curve = {
        "assumptions": {"endpoint_usd_per_hour": 1.0, "endpoint": {"target_utilization": 0.5}},
        "lanes": {
            "categorize": {
                "inputs": {
                    "claude": {"haiku": {"usd_per_call": 0.0001}},
                    "selfhosted": {"service_s": 0.18},
                },
                "household_volume": 100,
                "monthly_at_household": {"sagemaker_always_on": 730.0},
            }
        },
    }
    pts = fg.scatter_points(synth, None, curve)
    haiku = [p for p in pts if p["arm"] == "bedrock:claude-haiku-5-5"]
    assert haiku[0]["usd_per_1k"] == pytest.approx(0.1)
    tuned = [p for p in pts if p["arm"] == "sagemaker:hrc-slm-tuned"]
    assert sorted(p["usd_per_1k"] for p in tuned) == pytest.approx([1.0 * 0.18 / 3600 / 0.5 * 1000, 7300.0])


def test_build_writes_figures_and_captions(tmp_path):
    pytest.importorskip("matplotlib")
    (tmp_path / "results/private").mkdir(parents=True)
    (tmp_path / "results/stats_synth8k.json").write_text(json.dumps(STATS))
    (tmp_path / "results/private/stats_golden2.json").write_text(json.dumps(STATS))
    (tmp_path / "results/agent_report_v1.json").write_text(json.dumps(AGENT))
    files, text = fg.build(tmp_path, tmp_path / "results/figures")
    names = {p.name for p in files}
    for n in ("acc_synth8k", "acc_golden2", "agent_v1", "strata_v1"):
        assert {f"{n}.svg", f"{n}.png", f"{n}.json"} <= names
    assert "tie" in text and "tests disagree" in text
