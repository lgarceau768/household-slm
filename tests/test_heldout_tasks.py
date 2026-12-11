"""Held-out agent test set: test-only phrasings disjoint from train, new household seeds, abstain + composite tasks."""

import json
import re
from collections import Counter

import pytest

from hrc_slm.tools import __main__ as cli
from hrc_slm.tools.household import SEED_RANGES
from hrc_slm.tools.questions import (
    ABSTAIN_BUILDERS,
    COMPOSITE_BUILDERS,
    HELDOUT_TEMPLATES,
    INTENTS,
    generate_heldout_tasks,
    generate_tasks,
    run_expected,
    solve,
)


@pytest.fixture(scope="module")
def heldout():
    return generate_heldout_tasks(300, seed=0)


@pytest.fixture(scope="module")
def seen():
    return generate_tasks(1500, "train", seed=0) + generate_tasks(200, "dev", seed=0) + generate_tasks(300, "test", seed=0)  # fmt: skip


def _template_rx(tpl: str) -> re.Pattern:
    parts = re.split(r"\{[a-z_]+\}", tpl)
    return re.compile("^" + ".+".join(re.escape(p) for p in parts) + "$")


TEMPLATE_RXS = [_template_rx(t) for ts in HELDOUT_TEMPLATES.values() for t in ts]


def test_heldout_counts_by_type(heldout):
    c = Counter(t["task_type"] for t in heldout)
    assert len(heldout) == 300 and c == {"paraphrase": 210, "abstain": 60, "composite": 30}
    assert {t["intent"] for t in heldout if t["task_type"] == "paraphrase"} == set(INTENTS)
    assert {t["meta"]["abstain_type"] for t in heldout if t["task_type"] == "abstain"} == set(
        ABSTAIN_BUILDERS
    )
    assert {t["meta"]["composite_type"] for t in heldout if t["task_type"] == "composite"} == set(
        COMPOSITE_BUILDERS
    )
    assert len({t["id"] for t in heldout}) == 300 and all(t["split"] == "heldout" for t in heldout)


def test_question_texts_disjoint_from_train_dev_test(heldout, seen):
    assert not {t["question"] for t in heldout} & {t["question"] for t in seen}


def test_seen_generation_never_emits_a_heldout_template(seen):
    for t in seen:
        assert not any(rx.match(t["question"]) for rx in TEMPLATE_RXS), t["question"]


def test_every_heldout_paraphrase_uses_a_heldout_template(heldout):
    for t in heldout:
        if t["task_type"] == "paraphrase":
            assert any(rx.match(t["question"]) for rx in TEMPLATE_RXS), t["question"]
            assert t["meta"]["phrasing"] == "test"


def test_every_intent_has_heldout_phrasings():
    keys = {k.split(":")[0] for k in HELDOUT_TEMPLATES}
    assert keys == set(INTENTS) and all(len(v) >= 3 for v in HELDOUT_TEMPLATES.values())


def test_household_seeds_disjoint_from_train_dev_test(heldout, seen):
    lo, hi = SEED_RANGES["heldout"]
    seeds = {t["household_seed"] for t in heldout}
    assert all(lo <= s < hi for s in seeds)
    for split in ("train", "dev", "test"):
        a, b = SEED_RANGES[split]
        assert not any(a <= s < b for s in seeds)
    assert not seeds & {t["household_seed"] for t in seen}


def test_expected_answers_match_solver(heldout):
    for t in heldout:
        if t["task_type"] == "abstain":
            continue
        _sim, results = run_expected(t)
        assert all("error" not in r for r in results), (t["id"], results)
        got, want = solve(t, results), t["expected"]["answer_value"]
        assert json.dumps(got) == json.dumps(want) or got == pytest.approx(want, abs=0.005), (
            t["id"],
            got,
            want,
        )


def test_abstain_tasks_are_unanswerable(heldout):
    for t in heldout:
        if t["task_type"] != "abstain":
            continue
        e = t["expected"]
        assert e["abstain"] and e["tool_calls"] == [] and e["answer_value"] is None and not t["write"]
        assert not t["confirmation_flow"]
        sim, _ = run_expected(t)
        kind = t["meta"]["abstain_type"]
        if kind == "unknown_merchant":
            assert (
                sim.execute("search_transactions", {"merchant": t["meta"]["merchant"]})["total_matches"] == 0
            )
        if kind == "unknown_line":
            assert "error" in sim.execute("set_budget_target", {"item": t["meta"]["item"], "target": 100})
        if kind == "missing_month":
            from hrc_slm.tools.household import month_bounds

            s, end = month_bounds(t["meta"]["period"])
            assert sim.execute("search_transactions", {"start": s, "end": end})["total_matches"] == 0
        if kind == "ambiguous_charge":
            assert len(t["meta"]["candidates"]) >= 2
        if kind == "ambiguous_trip":
            assert len(t["meta"]["trips"]) >= 2


def test_no_heldout_task_names_a_shared_trip_label(heldout):
    from hrc_slm.tools.household import generate_household
    from hrc_slm.tools.questions import _names_ambiguous_trip

    for t in heldout:
        assert not _names_ambiguous_trip(generate_household(t["household_seed"], "heldout"), t["question"]), (
            t["id"]
        )


def test_composites_chain_two_intents(heldout):
    comp = [t for t in heldout if t["task_type"] == "composite"]
    for t in comp:
        assert len(t["expected"]["parts"]) == 2 and t["expected"]["answer_kind"] == "composite"
        assert not t["confirmation_flow"]
    tg = [t for t in comp if t["meta"]["composite_type"] == "target_grade"]
    assert tg and all(t["write"] and [c["name"] for c in t["expected"]["tool_calls"]] == ["set_budget_target", "get_report_card"] for t in tg)  # fmt: skip


def test_heldout_is_deterministic(heldout):
    assert generate_heldout_tasks(300, seed=0) == heldout
    assert generate_heldout_tasks(30, seed=1) != generate_heldout_tasks(30, seed=2)


def test_cli_heldout_flag(tmp_path, capsys):
    out = tmp_path / "h.jsonl"
    assert cli.main(["tasks", "--heldout", "--n", "20", "--out", str(out)]) == 0
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert len(rows) == 20 and all(r["split"] == "heldout" for r in rows)
    assert '"by_task_type"' in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.main(["tasks", "--heldout", "--split", "test", "--out", str(out)])
    with pytest.raises(SystemExit):
        cli.main(["tasks", "--out", str(out)])
