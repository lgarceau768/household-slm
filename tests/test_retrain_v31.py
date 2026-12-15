"""Retrain v3.1 data (docs/plans/retrain-v31.md): the create_rule fix. Offline; no model or AWS call."""

import importlib.util
import json
import re
from collections import Counter
from pathlib import Path

import pytest

from hrc_slm.eval import agent_runner
from hrc_slm.tools.household import SEED_RANGES, generate_household
from hrc_slm.tools.sim import HouseholdSim

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mk31 = _load("make_create_rule_v31")
b3 = _load("build_sft_v3")


@pytest.fixture(scope="module")
def built():
    return mk31.build(40)


def _call(name, args, result):
    return {"name": name, "arguments": args, "result": result}


EXECUTED = {"rule": {"id": "R1"}, "transactions_updated": 1, "updated_ids": ["t1-0001"]}
PREVIEW = {"needs_confirmation": True, "preview": {"rule": {"id": "R1"}, "transactions_updated": 1}}


def test_the_failure_comes_from_the_default_field():
    """The v3 models omit field, so the pattern meets the raw bank text: 0 charges updated, then a second write."""
    sim = HouseholdSim(generate_household(0, "train"))
    for r in sim.rows:
        r["merchant_group"], r["description"] = "Other", "OTHER 1"
    sim.rows[0]["merchant_group"], sim.rows[0]["description"] = (
        "Marco's Pizza",
        "PURCHASE MARCOS PIZZA #71668",
    )
    args = {"pattern": "marco's pizza", "category": "Pets", "subcategory": "Pet supplies"}
    assert HouseholdSim(sim.state).execute("create_rule", args)["transactions_updated"] == 0
    got = HouseholdSim(sim.state).execute("create_rule", {**args, "field": "merchant"})
    assert got["transactions_updated"] == 1


def test_create_rule_problem_flags_the_shapes_v31_removes():
    ok = [
        _call("list_categories", {}, {}),
        _call("create_rule", {"pattern": "x", "field": "merchant"}, EXECUTED),
    ]
    assert mk31.create_rule_problem({"tool_calls": ok}) is None
    assert mk31.create_rule_problem({"tool_calls": [_call("get_dashboard", {}, {})]}) is None
    no_field = [_call("create_rule", {"pattern": "x"}, EXECUTED)]
    assert mk31.create_rule_problem({"tool_calls": no_field}) == "v31:create_rule_field_not_merchant"
    on_description = [_call("create_rule", {"pattern": "x", "field": "description"}, EXECUTED)]
    assert mk31.create_rule_problem({"tool_calls": on_description}) == "v31:create_rule_field_not_merchant"
    rule = _call("create_rule", {"pattern": "x", "field": "merchant"}, EXECUTED)
    for extra in (
        _call("search_transactions", {"merchant": "x"}, {"count": 1}),
        _call("categorize_transaction", {"id": "t1-0001", "category": "Pets"}, {"new": {}}),
        _call("create_rule", {"pattern": "y", "field": "merchant"}, EXECUTED),
    ):
        assert mk31.create_rule_problem({"tool_calls": [rule, extra]}) == "v31:call_after_create_rule"
    # a preview is not an executed rule: nothing follows it inside one trajectory, and a repeat after it is the
    # confirmation the user gave
    preview = _call("create_rule", {"pattern": "x", "field": "merchant"}, PREVIEW)
    assert mk31.create_rule_problem({"tool_calls": [preview, rule]}) is None
    error = _call("create_rule", {"pattern": "x", "field": "merchant"}, {"error": "unknown category"})
    assert mk31.create_rule_problem({"tool_calls": [error, rule]}) is None


def test_v31_filter_counts_what_it_drops():
    good = {"tool_calls": [_call("create_rule", {"pattern": "x", "field": "merchant"}, EXECUTED)]}
    bad = {"tool_calls": [_call("create_rule", {"pattern": "x"}, EXECUTED)]}
    other = {"tool_calls": [_call("get_dashboard", {}, {})]}
    dropped = Counter()
    assert b3.v31_filter([good, bad, other, bad], dropped) == [good, other]
    assert dropped == {"v31:create_rule_field_not_merchant": 2}


def test_trajectories_make_one_rule_on_the_merchant_field_and_answer(built):
    trajs, tasks, why = built
    assert len(trajs) == 40 and not why
    for traj, task in zip(trajs, tasks, strict=True):
        assert [c["name"] for c in traj["tool_calls"]] == ["list_categories", "create_rule"]
        call = traj["tool_calls"][1]
        assert call["arguments"]["field"] == "merchant" and "error" not in call["result"]
        assert call["arguments"]["pattern"] == task["meta"]["merchant"].lower()
        assert traj["messages"][-1]["role"] == "assistant" and not traj["messages"][-1].get("tool_calls")
        assert mk31.keep_reason(traj, task) is None
        assert traj["pipeline"] == "v3" and traj["stop_reason"] == "end_turn"
        res = call["result"]
        n = (res["preview"] if task["confirmation_flow"] else res)["transactions_updated"]
        assert task["expected"]["answer_value"] == n
        if not task["confirmation_flow"]:  # a preview answer is graded on asking for the confirmation
            assert float(n) in agent_runner.metrics.extract_numbers(traj["final_answer"])
        assert "$" not in traj["final_answer"]


def test_shapes_cover_executed_preview_and_absent_merchants(built):
    trajs, tasks, _ = built
    preview = [t for t in tasks if t["confirmation_flow"]]
    absent = [t for t in tasks if t["meta"].get("absent")]
    executed = [t for t in tasks if not t["confirmation_flow"] and not t["meta"].get("absent")]
    assert preview and absent and executed
    by_id = {t["id"]: tr for t, tr in zip(tasks, trajs, strict=True)}
    for t in preview:
        tr = by_id[t["id"]]
        assert tr["tool_calls"][1]["result"]["needs_confirmation"]
        assert agent_runner.asks_for_confirmation(tr["final_answer"])
        assert agent_runner.CONFIRM_SUFFIX not in tr["messages"][1]["content"]
    for t in absent:
        tr = by_id[t["id"]]
        assert tr["tool_calls"][1]["result"].get("transactions_updated", 0) == 0 or t["confirmation_flow"]
        assert t["expected"]["answer_value"] == 0
    for t in executed:
        assert by_id[t["id"]]["messages"][1]["content"].endswith(agent_runner.CONFIRM_SUFFIX)


def test_tasks_are_new_train_households_and_deterministic(built):
    _, tasks, _ = built
    lo, hi = SEED_RANGES["train"]
    assert all(lo <= t["household_seed"] < hi and t["split"] == "train" for t in tasks)
    assert min(t["household_seed"] for t in tasks) >= mk31.SEED_OFFSET
    assert all(t["v3_kind"] == "create_rule_v31" and t["intent"] == "create_rule" for t in tasks)
    assert len({t["question"] for t in tasks}) > 30
    assert [t["id"] for t in mk31.generate(10)] == [t["id"] for t in tasks[:10]]
    assert [t["question"] for t in mk31.generate(10)] == [t["question"] for t in tasks[:10]]


def test_questions_use_only_the_seen_phrasings(built):
    _, tasks, _ = built
    from hrc_slm.tools import questions as q

    held = [re.escape(x).replace(r"\{mg\}", ".+").replace(r"\{cat\}", ".+").replace(r"\{sub\}", ".+") for x in q.HELDOUT_TEMPLATES["create_rule"]]  # fmt: skip
    assert not any(re.fullmatch(h, t["question"]) for h in held for t in tasks)


def test_no_eval_merchant_or_question_is_used(built):
    _, tasks, _ = built
    excl = mk31.eval_exclusions()
    if not excl["merchants"]:
        pytest.skip("data/agent evaluation task files are not in this checkout")
    assert len(excl["merchants"]) > 20
    big = mk31.generate(200)
    assert not {mk31._norm(t["meta"]["merchant"]) for t in big} & excl["merchants"]
    assert not {t["question"] for t in big} & excl["questions"]
    assert not {t["question"] for t in tasks} & excl["questions"]


def test_exclusions_are_applied_to_a_given_merchant_list():
    base = mk31.generate(12)
    banned = {mk31._norm(t["meta"]["merchant"]) for t in base}
    again = mk31.generate(12, exclude={"questions": set(), "merchants": banned}, absent=[])
    assert not {mk31._norm(t["meta"]["merchant"]) for t in again} & banned


def test_check_v31_accepts_template_records_and_rejects_a_legacy_shape(built, monkeypatch):
    trajs, _, _ = built
    monkeypatch.setattr(b3, "MIN_V31_TRAIN", 5)
    monkeypatch.setattr(b3, "MIN_SUM_TRAIN", 0)
    records, skipped = b3._agent_records(trajs[:8], with_sum=True)
    assert not skipped and all(r["id"].startswith("train-v31-") for r in records)
    report, problems = b3.check_v31(records, [])
    assert problems == [] and report["v31_create_rule_records"]["train"] == 8
    assert report["v31_create_rule_records"]["shapes"]["executed"] >= 1
    # the same conversation with a verification search and a second write after the rule: removed shape
    rec = json.loads(json.dumps(records[0]))
    rec["id"] = "legacy-1"
    rec["messages"] = [m for m in rec["messages"]]
    rule = next(
        c
        for m in rec["messages"]
        for c in m.get("tool_calls") or []
        if c["function"]["name"] == "create_rule"
    )
    rule["function"]["arguments"].pop("field")
    _, problems = b3.check_v31([rec], [])
    assert any("removed create_rule shape" in p for p in problems)


def test_check_v31_rejects_an_eval_merchant(built, monkeypatch):
    trajs, _, _ = built
    records, _ = b3._agent_records(trajs[:6])
    pattern = next(
        c["function"]["arguments"]["pattern"]
        for m in records[0]["messages"]
        for c in m.get("tool_calls") or []
        if c["function"]["name"] == "create_rule"
    )
    monkeypatch.setattr(b3, "MIN_V31_TRAIN", 1)
    real = b3.mk31.eval_exclusions  # build_sft_v3 holds its own copy of the module
    monkeypatch.setattr(b3.mk31, "eval_exclusions", lambda: {**real(), "merchants": {mk31._norm(pattern)}})
    _, problems = b3.check_v31(records, [])
    assert any("test, held-out or probe merchant" in p for p in problems)


@pytest.mark.skipif(
    not (ROOT / "data/agent/traj_dev_v3_haiku.jsonl").exists(), reason="local agent data missing"
)
def test_dev_split_build_drops_legacy_shapes_and_adds_templates():
    records, info = b3.build_split("dev", 50, 1, "configs/cat_prior_v2.yaml", v31=True)
    assert info["v31"]["create_rule_templates"] == mk31.N_DEV
    assert info["agent_by_kind"]["v3:create_rule_v31"] == mk31.N_DEV
    agent = [r for r in records if r["source"] == "agent"]
    assert not any(mk31.create_rule_problem({"tool_calls": b3._calls_of(r)}) for r in agent)


def test_runner_checks_the_bucket_owner_before_any_regional_sync():
    text = (ROOT / "scripts/runners/v31.sh").read_text()
    head = text.index(
        "aws s3api head-bucket --bucket sagemaker-$R-$ACCOUNT --expected-bucket-owner $ACCOUNT --region $R"
    )
    sync = text.index("aws s3 sync")
    assert head < sync and text.count("aws s3 sync") == 1
    after = text[head:sync]
    assert "skipping $R" in after and "continue" in after
    assert "skipping $R" in text[sync : sync + 300]  # a failed sync skips the region too


def test_runner_dry_run_plans_spot_g7e_training_and_the_agent_sets(tmp_path):
    import subprocess

    script = ROOT / "scripts/runners/v31.sh"
    assert subprocess.run(["bash", "-n", str(script)], check=False).returncode == 0
    env = {
        "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin",
        "DRY_RUN": "1",
        "OUT": str(tmp_path / "v31"),
    }
    out = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True, check=True).stdout
    train = next(line for line in out.splitlines() if "hrc_slm.train sagemaker" in line)
    for want in (
        "--instance ml.g7e.2xlarge",
        "--spot",
        "--job-name hrc-slm-qwen35-9b-v31s",
        "--data-dir data/sft_v31",
    ):
        assert want in train
    assert "--hp config=configs/qwen35-9b-v3.yaml" in train
    evals = [line for line in out.splitlines() if "hrc_slm.eval" in line]
    assert [
        ("tasks_test.jsonl" in e, "tasks_test_heldout.jsonl" in e, "tasks_probes_v3_locked.jsonl" in e)
        for e in evals
    ] == [(True, False, False), (False, True, False), (False, False, True)]
    assert all("--pipeline v3" in e for e in evals)
    assert "--runid probes-v3-locked-v31" in evals[-1]
    for never in ("categorize", "golden", "misata", "probes_v3_dev"):
        assert never not in "\n".join(evals)
    assert "report_probes_v3.py" in out
    assert "patch_chat_template.py" in out and "--instance-pool" in out and "hrc_slm.serve teardown" in out
    assert "report_agent.py" in out and "--reference bedrock:claude-sonnet-5-5" in out
    assert not any(
        line.startswith(("aws ", "uv run --group aws python -m boto")) for line in out.splitlines()
    )
