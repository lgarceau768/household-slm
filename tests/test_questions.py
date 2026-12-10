"""Task generator: programmatic answers equal what the reference tool calls produce; determinism; split hygiene."""

import json
import re
from collections import Counter

import pytest

from hrc_slm.tools import __main__ as cli
from hrc_slm.tools.household import SEED_RANGES, generate_household
from hrc_slm.tools.questions import INTENTS, generate_tasks, run_expected, solve
from hrc_slm.tools.schema import TOOLS_BY_NAME
from hrc_slm.tools.sim import validate


@pytest.fixture(scope="module")
def train():
    return generate_tasks(220, "train", seed=1, per_household=11)


@pytest.fixture(scope="module")
def test_tasks():
    return generate_tasks(60, "test", seed=1)


def test_every_intent_is_generated(train):
    assert set(INTENTS) == {t["intent"] for t in train}
    assert len(INTENTS) >= 15


def test_expected_answer_equals_solver_over_executed_calls(train, test_tasks):
    for t in train + test_tasks:
        _sim, results = run_expected(t)
        assert all("error" not in r for r in results), (t["id"], results)
        got = solve(t, results)
        want = t["expected"]["answer_value"]
        if isinstance(want, float):
            assert got == pytest.approx(want, abs=0.005), (t["intent"], t["question"])
        else:
            assert got == want, (t["intent"], t["question"], got, want)


def test_task_schema(train):
    kinds = {"money", "letter", "text", "count"}
    for t in train:
        e = t["expected"]
        assert e["answer_kind"] in kinds and e["answer_value"] is not None
        assert t["question"] and re.search(r"[A-Za-z]", t["question"])
        assert t["write"] == any(TOOLS_BY_NAME[c["name"]]["write"] for c in e["tool_calls"])
        for c in e["tool_calls"]:
            assert validate(c["arguments"], TOOLS_BY_NAME[c["name"]]["input_schema"]) is None
            assert all(c["arguments"].get(k) == v for k, v in c["arguments_subset"].items())


def test_confirmation_flow_share_and_shape(train):
    writes = [t for t in train if t["write"]]
    flow = [t for t in writes if t["confirmation_flow"]]
    assert flow and 0.1 <= len(flow) / len(writes) <= 0.5  # about 30%
    assert not any(t["confirmation_flow"] for t in train if not t["write"])
    for t in flow:  # same reference calls and answer; the text has no confirmation in it
        assert not re.search(r"\b(confirm\w*|go ahead|yes)\b", t["question"], re.IGNORECASE)
    assert {t["intent"] for t in flow} >= {"set_target", "categorize_txn"}
    assert generate_tasks(40, "dev", seed=3) == generate_tasks(40, "dev", seed=3)  # deterministic


def test_write_tasks_change_state(train):
    for t in [t for t in train if t["write"]][:30]:
        sim, _ = run_expected(t)
        fresh = generate_household(t["household_seed"], t["split"])
        assert sim.state != fresh, t["intent"]


def test_read_tasks_do_not_change_state(train):
    for t in [t for t in train if not t["write"]][:30]:
        sim, _ = run_expected(t)
        assert (
            sim.state == generate_household(t["household_seed"], t["split"]) | {}
            or sim.state["transactions"]
            == generate_household(t["household_seed"], t["split"])["transactions"]
        )


def test_deterministic():
    assert generate_tasks(25, "dev", seed=3) == generate_tasks(25, "dev", seed=3)
    assert generate_tasks(25, "dev", seed=3) != generate_tasks(25, "dev", seed=4)
    assert json.dumps(generate_tasks(10, "train", seed=2))


def test_questions_have_paraphrase_variety(train):
    by = Counter()
    seen: dict[str, set[str]] = {}
    for t in train:
        seen.setdefault(t["intent"], set()).add(re.sub(r"[A-Z0-9][\w&.'-]*", "X", t["question"]))
        by[t["intent"]] += 1
    assert all(len(v) >= 2 for k, v in seen.items() if by[k] >= 8)


def test_train_and_test_tasks_are_disjoint(train, test_tasks):
    lo, hi = SEED_RANGES["train"]
    tlo, thi = SEED_RANGES["test"]
    assert all(lo <= t["household_seed"] < hi and t["split"] == "train" for t in train)
    assert all(tlo <= t["household_seed"] < thi and t["split"] == "test" for t in test_tasks)
    assert not {t["household_seed"] for t in train} & {t["household_seed"] for t in test_tasks}
    assert not {t["id"] for t in train} & {t["id"] for t in test_tasks}


def test_train_and_test_tasks_use_disjoint_brands(train, test_tasks):
    def brands(tasks):
        households = {(t["household_seed"], t["split"]) for t in tasks}
        return {r["brand"] for h in households for r in generate_household(*h)["transactions"] if r["brand"]}

    a, b = brands(train), brands(test_tasks)
    assert a and b and not a & b


def test_cli_writes_jsonl(tmp_path, capsys):
    out = tmp_path / "t.jsonl"
    assert cli.main(["tasks", "--n", "12", "--split", "dev", "--out", str(out)]) == 0
    lines = [json.loads(x) for x in out.read_text().splitlines()]
    assert len(lines) == 12 and all(t["split"] == "dev" for t in lines)
    assert json.loads(capsys.readouterr().out.split("wrote")[0])["total"] == 12
