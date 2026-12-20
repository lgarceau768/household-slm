"""Offline tests for the categorization web page core (dry-run arms, no network, no Streamlit)."""

from __future__ import annotations

import pytest

from demo import categorize_app as app
from demo import side_by_side as sbs
from hrc_slm.eval.arms import Completion, FakeArm
from hrc_slm.tools.household import generate_household


@pytest.fixture(scope="module")
def state():
    return generate_household(sbs.DEMO_SEED, "test")


@pytest.fixture(scope="module")
def queue(state):
    return app.transaction_queue(state)


def dry_arms(state, names=("sagemaker:x", "bedrock:claude-haiku-5-5?json")):
    args = app.parse_args(["--dry-run"])
    return app.build_arms(list(names), args, state)


def test_queue_starts_with_held_back_rows_then_other_merchants(state, queue):
    held = sbs.demo_transactions(state, 5)
    assert [q["description"] for q in queue[:5]] == [r["description"] for r in held]
    assert {q["source"] for q in queue[:5]} == {"held-back demo"}
    assert len(queue) > 5 and queue[5]["source"] == "other synthetic"
    assert queue[0]["expected"]["category"] and queue[0]["input"]["account_kind"]


def test_run_arms_builds_one_graded_row_per_arm(state, queue):
    out = app.run_arms(dry_arms(state), queue[0])
    assert [r["arm"] for r in out["rows"]] == ["dry-run:sagemaker:x", "dry-run:bedrock:claude-haiku-5-5?json"]
    assert all(r["ok"] is True and not r["error"] for r in out["rows"])
    assert out["rows"][0]["tuned"] and not out["rows"][1]["tuned"]
    assert queue[0]["description"] in out["user"] and "categorize" in out["system"].lower()


def test_arm_that_raises_shows_in_its_row_and_others_still_answer(state, queue):
    def boom(system, user):
        raise ConnectionError("endpoint is off")

    arms = [FakeArm(boom, name="sagemaker:down"), *dry_arms(state, ("bedrock:claude-haiku-5-5?json",))]
    out = app.run_arms(arms, queue[0])
    bad, good = out["rows"]
    assert bad["tuned"] and bad["ok"] is None and "ConnectionError: endpoint is off" in bad["error"]
    assert good["ok"] is True


def test_invalid_reply_is_a_miss_with_an_error(state, queue):
    arm = FakeArm(lambda s, u: "<script>alert(1)</script>", name="bedrock:junk")
    (row,) = app.run_arms([arm], queue[0])["rows"]
    assert row["ok"] is False and row["error"] and row["raw"].startswith("<script>")


def test_wrong_category_is_a_miss(state, queue):
    wrong = '{"merchant_group": "X", "category": "Uncategorized", "subcategory": "", "kind": "spend"}'
    arm = FakeArm(lambda s, u: Completion(wrong, {}, 0.5, 0.01), name="bedrock:wrong")
    (row,) = app.run_arms([arm], queue[0])["rows"]
    if queue[0]["expected"]["category"] != "Uncategorized":
        assert row["ok"] is False


def test_custom_row_has_no_expected_label(state):
    item = app.custom_item(" CORNER CAFE ", -4.5, "credit")
    (row,) = app.run_arms(dry_arms(state, ("bedrock:claude-haiku-5-5?json",)), item)["rows"]
    assert item["expected"] is None and item["description"] == "CORNER CAFE"
    assert row["ok"] is None


def test_scoreboard_accumulates_accuracy_latency_and_cost(state, queue):
    wrong = '{"merchant_group": "X", "category": "Nope", "subcategory": "", "kind": "spend"}'
    arms = dry_arms(state, ("bedrock:ok",))
    board = app.Scoreboard()
    down = FakeArm(lambda s, u: (_ for _ in ()).throw(RuntimeError("off")), name="sagemaker:down")
    slow = FakeArm(lambda s, u: Completion(wrong, {}, 2.0, 0.01), name="bedrock:slow")
    for item in queue[:3]:
        board.add(app.run_arms([*arms, down, slow], item)["rows"])
    board.add(app.run_arms([*arms, down, slow], app.custom_item("A CAFE", -3.0, "credit"))["rows"])
    table = {r["arm"]: r for r in board.table()}
    assert board.rows_tried == 4
    assert table["dry-run:bedrock:ok"]["accuracy"] == "3/3 (100%)"
    assert table["bedrock:slow"]["accuracy"] == "0/3 (0%)"
    assert table["bedrock:slow"]["mean latency"] == "2.00s"
    assert table["bedrock:slow"]["$ per 1,000 calls"] == "$10.00"
    assert table["sagemaker:down"]["errors"] == 4 and table["sagemaker:down"]["accuracy"] == "n/a"


def test_unbuildable_arm_becomes_a_failed_row(state, queue):
    args = app.parse_args([])
    (arm,) = app.build_arms(["nonsense:spec"], args, state)
    (row,) = app.run_arms([arm], queue[0])["rows"]
    assert "arm unavailable" in row["error"]


def test_parse_args_defaults_and_overrides():
    a = app.parse_args(["--region", "us-east-2", "--endpoint", "e1", "--dry-run"])
    assert (a.region, a.endpoint, a.dry_run, a.household) == ("us-east-2", "e1", True, sbs.DEMO_SEED)
    assert app.default_arm_specs("e1")[0] == "sagemaker:e1"


def test_parse_args_rejects_arm_kinds_outside_the_allowlist():
    import pytest

    from demo.categorize_app import parse_args

    with pytest.raises(SystemExit):
        parse_args(["--arms", "openai-compat:http://169.254.169.254/latest"])
    assert parse_args(["--arms", "sagemaker:x", "bedrock:claude-haiku-5-5?json"]).arms == [
        "sagemaker:x",
        "bedrock:claude-haiku-5-5?json",
    ]
