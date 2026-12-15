"""Retrain-v3 data (docs/plans/retrain-v3.md): v3 catalog and templates, agent task builders, teacher filters,
retry demonstrations and the SFT builder. v1 and v2 behaviour is pinned by the older tests."""

import importlib.util
import json
import random
from pathlib import Path

import pytest

from hrc_slm.eval.arms import ChatTurn
from hrc_slm.synth import build as sb
from hrc_slm.synth.nonmerchant import TEMPLATES_V2, V3_EXTRA
from hrc_slm.synth.render import FORMATS, render_nonmerchant
from hrc_slm.taxonomy import CATEGORIES
from hrc_slm.tools import questions as q
from hrc_slm.tools import questions_v3 as v3
from hrc_slm.tools.household import SEED_RANGES, generate_household
from hrc_slm.tools.questions import generate_heldout_tasks, run_expected
from hrc_slm.tools.sim import HouseholdSim

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mk3 = _load("make_agent_tasks_v3")
b3 = _load("build_sft_v3")


# --- categorization data ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def cat_v3():
    return sb.load_catalog_for("v3")


def test_v3_catalog_adds_brands_and_never_a_heldout_one(cat_v3):
    v2 = sb.load_catalog_for("v2")
    v2_keys = {b.key for b in v2.brands}
    new = [b for b in cat_v3.brands if b.key not in v2_keys]
    assert len(new) >= 280 and cat_v3.conflicts == v2.conflicts
    assert all(b.subcategory in CATEGORIES[b.category] for b in new)
    assert sum(b.subcategory == "Vape & tobacco" for b in new) >= 60
    held = {b.merchant_group.lower() for b in v2.brands if sb.split_of(b.key) != "train"}
    assert not {b.merchant_group.lower() for b in new} & held
    # the labels of every v2 brand are unchanged (the one repeated brand only gains descriptors)
    old = {b.key: (b.merchant_group, b.category, b.subcategory) for b in v2.brands}
    assert all(
        old[b.key] == (b.merchant_group, b.category, b.subcategory) for b in cat_v3.brands if b.key in old
    )
    grew = [b.brand for b in cat_v3.brands if b.key in old and len(b.descriptors) > len(next(x for x in v2.brands if x.key == b.key).descriptors)]  # fmt: skip
    assert grew == ["Amazon"]


def test_v3_templates_are_train_only_and_keep_v2_splits():
    splits, templates = sb.templates_v3()
    v2 = sb.template_splits_v2()
    assert all(splits[t.id] == v2[t.id] for t in TEMPLATES_V2)
    extra = templates[len(TEMPLATES_V2) :]
    assert len(extra) >= 50 and all(splits[t.id] == "train" for t in extra)
    held = {sb._letters(t.description) for t in TEMPLATES_V2 if v2[t.id] != "train"}
    assert not {sb._letters(t.description) for t in extra} & held
    unverified = [t for t in extra if not t.verified]
    assert unverified and all(
        t.subcategory == "Card payment" and t.account_kind == "credit" for t in unverified
    )
    assert all(t.verified for t in TEMPLATES_V2)


def test_v3_verified_templates_agree_with_oracle_in_every_format():
    rng = random.Random(3)
    _, templates = sb.templates_v3()
    for tpl in templates[len(TEMPLATES_V2) :]:
        for name, kind in FORMATS.items():
            if kind == tpl.account_kind and tpl.verified:
                sb.check_nonmerchant(tpl, render_nonmerchant(tpl, name, rng))


def test_v3_refuses_a_heldout_wording(monkeypatch):
    v2 = sb.template_splits_v2()
    held = next(t for t in TEMPLATES_V2 if v2[t.id] != "train")
    clash = V3_EXTRA[0].__class__(
        **{**V3_EXTRA[0].__dict__, "id": "x:clash", "description": held.description.title()}
    )
    monkeypatch.setattr(sb, "V3_EXTRA", [clash])
    with pytest.raises(ValueError, match="repeats a v1 dev/test wording"):
        sb.templates_v3()


def test_v3_build_is_deterministic_and_uses_the_new_material(cat_v3):
    rows, _ = sb.build_rows(3000, 7, cat_v3, "v3")
    again, _ = sb.build_rows(3000, 7, cat_v3, "v3")
    assert rows == again
    templates = {r["meta"]["template"] for r in rows["train"]}
    assert any(t.startswith("card_payment_v3:") for t in templates)
    assert any(t.startswith("transfer_v3:") for t in templates)
    assert not any("_v3" in r["meta"]["template"] for s in ("dev", "test") for r in rows[s])
    mixed = [r for r in rows["train"] if r["meta"]["template"].startswith("card_payment_v3:")]
    assert all(r["target"]["category"] == "Transfers & Payments" and r["input"]["amount"] > 0 for r in mixed)


# --- agent tasks -----------------------------------------------------------------------------------
KINDS = {"compare_months": 4, "mark_reimb_decoy": 6, "ambiguous_trip_v3": 4, "ambiguous_month_v3": 3, "what_if_move": 4, "what_if_cut": 3, "what_if_same_line": 4, "cat_spend": 2, "reimb_trip": 2}  # fmt: skip


@pytest.fixture(scope="module")
def tasks():
    return mk3.generate(KINDS, "train", seed=0)


def test_v3_tasks_cover_every_kind_on_new_train_households(tasks):
    from collections import Counter

    assert Counter(t["v3_kind"] for t in tasks) == KINDS
    lo, hi = SEED_RANGES["train"]
    assert all(lo + mk3.SEED_OFFSET <= t["household_seed"] < hi and t["split"] == "train" for t in tasks)
    assert len({t["id"] for t in tasks}) == len(tasks)
    assert mk3.generate(KINDS, "train", seed=0) == tasks


def test_v3_decoy_tasks_expect_only_in_window_charges(tasks):
    for t in (t for t in tasks if t["v3_kind"] == "mark_reimb_decoy"):
        sim, results = run_expected(t)
        ids = t["expected"]["tool_calls"][2]["arguments"]["ids"]
        trip = next(x for x in sim.settings["trips"] if x["id"] == t["meta"]["trip"])
        rows = {r["id"]: r for r in sim.rows}
        assert ids and all(trip["start"] <= rows[i]["date"] <= trip["end"] for i in ids)
        assert t["meta"]["decoys"] and not set(t["meta"]["decoys"]) & set(ids)
        assert all(rows[i]["category"] == "Travel" for i in t["meta"]["decoys"])
        assert q.s_mark_reimb(t, results) == t["expected"]["answer_value"]


def test_v3_question_tasks_expect_no_write(tasks):
    for t in tasks:
        if t["v3_kind"] in ("ambiguous_trip_v3", "ambiguous_month_v3", "what_if_move", "what_if_cut"):
            assert t["expected"]["abstain"] and not t["write"] and not t["confirmation_flow"]
            assert t["intent"] == "abstain" and t["task_type"] == "abstain"
    same = [t for t in tasks if t["v3_kind"] == "what_if_same_line"]
    for t in same:
        sim = HouseholdSim(generate_household(t["household_seed"], "train"), t["today"])
        row = next(r for r in sim.rows if r["id"] == t["meta"]["id"])
        assert v3._line_of(sim, row)["item"] == t["meta"]["item"] and t["meta"]["item"] in t["question"]
        assert not t["write"] and t["expected"]["answer_value"] == "already"


def test_same_label_trip_builders():
    rng = random.Random(0)
    seed = next(
        s for s in range(70_000, 71_500) if v3._dup_label_trips(HouseholdSim(generate_household(s, "train")))
    )
    sim = HouseholdSim(generate_household(seed, "train"))
    ask = v3.a_trip_label_ambiguous(sim, rng)
    assert (
        ask["expected"]["abstain"]
        and len(ask["meta"]["trips"]) >= 2
        and ask["meta"]["label"] in ask["question"]
    )
    named = v3.b_mark_reimb_named(sim, rng)
    if named is not None:
        trip = next(t for t in sim.settings["trips"] if t["id"] == named["meta"]["trip"])
        assert trip["person"] in named["question"]
        assert not set(named["meta"]["decoys"]) & set(named["expected"]["tool_calls"][2]["arguments"]["ids"])


def test_v3_questions_never_reuse_heldout_wordings(tasks):
    held = generate_heldout_tasks(300, seed=0)
    held_q = {t["question"] for t in held if t["task_type"] != "paraphrase"}
    assert not {t["question"] for t in tasks} & held_q
    # the generic-trip and no-month wordings are new sentences, not the held-out ones with another entity
    rng = random.Random(1)
    state = next(s for s in (generate_household(k, "train") for k in range(70_000, 70_200)) if len(q._work_trips(HouseholdSim(s))) > 1)  # fmt: skip
    generic = {v3.a_ambiguous_trip_v3(HouseholdSim(state), rng)["question"] for _ in range(80)}
    assert not generic & held_q and len(generic) >= 6
    words = {w for ws in q.CAT_WORDS.values() for w in ws}
    strip = lambda s: next((s.replace(w, "{}") for w in sorted(words, key=len, reverse=True) if w in s), s)
    month = {strip(v3.a_ambiguous_month_v3(HouseholdSim(state), rng)["question"]) for _ in range(80)}
    assert not month & {strip(x) for x in held_q}


# --- teacher filters -------------------------------------------------------------------------------
def _traj(task, answer, calls=None):
    _, results = run_expected(task)
    calls = calls or [
        {**c, "result": r} for c, r in zip(task["expected"]["tool_calls"], results, strict=True)
    ]
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": task["question"]}]
    for i, c in enumerate(calls):
        msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}]})  # fmt: skip
        msgs.append(
            {"role": "tool", "tool_call_id": f"c{i}", "name": c["name"], "content": json.dumps(c["result"])}
        )
    msgs.append({"role": "assistant", "content": answer})
    return {"task_id": task["id"], "messages": msgs, "tool_calls": calls, "final_answer": answer, "stop_reason": "end_turn", "steps": len(calls) + 1}  # fmt: skip


@pytest.fixture(scope="module")
def spend_tasks():
    return mk3.generate({"compare_months": 14, "cat_spend": 14}, "train", seed=5)


def _diff(t):
    return "The difference is $" + f"{t['expected']['answer_value']:,.2f}."


def test_compare_months_without_a_tracking_line_wants_one_search_per_month(spend_tasks):
    t = next(t for t in spend_tasks if t["v3_kind"] == "compare_months" and not mk3.tracking_line(t))
    good = _traj(t, _diff(t))
    assert mk3.keep_reason(good, t) is None
    a, b = (c["arguments"] for c in t["expected"]["tool_calls"])
    span = {"start": min(a["start"], b["start"]), "end": max(a["end"], b["end"]), "category": a["category"]}
    sim = HouseholdSim(generate_household(t["household_seed"], "train"), t["today"])
    one = [
        {"name": "search_transactions", "arguments": span, "result": sim.execute("search_transactions", span)}
    ]
    bad = _traj(t, good["final_answer"], one)
    assert mk3.v3_problem(bad, t) == "v3:search_spans_months"
    dropped = mk3.canonical([good, bad, {**good, "task_id": "nope"}], {t["id"]: t})[1]
    assert dropped == {"v3:search_spans_months": 1, "unknown_task": 1}


def test_tracked_category_wants_the_report_card_total(spend_tasks):
    for kind in ("compare_months", "cat_spend"):
        t = next(t for t in spend_tasks if t["v3_kind"] == kind and mk3.tracking_line(t))
        item = mk3.tracking_line(t)
        sim = HouseholdSim(generate_household(t["household_seed"], "train"), t["today"])
        calls, actuals = [], []
        for c in t["expected"]["tool_calls"]:
            args = {"period": c["arguments"]["start"][:7]}
            rc = sim.execute("get_report_card", args)
            actuals.append(next(x for x in rc["lines"] if x["item"] == item)["actual"])
            calls.append({"name": "get_report_card", "arguments": args, "result": rc})
        # the line's actual is the category total, so quoting it answers the question
        want = abs(actuals[0] - actuals[1]) if kind == "compare_months" else actuals[0]
        assert abs(want - t["expected"]["answer_value"]) < 0.005
        assert mk3.keep_reason(_traj(t, _diff(t), calls), t) is None
        assert mk3.v3_problem(_traj(t, _diff(t)), t) == "v3:total_not_from_report_card"


def test_trip_filter_wants_the_plan_before_the_search(tasks):
    t = next(t for t in tasks if t["v3_kind"] == "mark_reimb_decoy")
    good = _traj(t, "Marked. Total $" + f"{t['expected']['answer_value']:,.2f}.")
    assert mk3.v3_problem(good, t) is None
    swapped = {**good, "tool_calls": [good["tool_calls"][1], good["tool_calls"][0], good["tool_calls"][2]]}
    assert mk3.v3_problem(swapped, t) == "v3:search_before_plan"


def test_what_if_filter_refuses_predicted_grades_and_invented_ratios(tasks):
    t = next(t for t in tasks if t["v3_kind"] == "what_if_cut")
    sim = HouseholdSim(generate_household(t["household_seed"], "train"), t["today"])
    rc = sim.execute("get_report_card", {})
    line = next(x for x in rc["lines"] if x["item"] == t["meta"]["item"])
    calls = [{"name": "get_report_card", "arguments": {}, "result": rc}]
    ok = f"I can't re-grade a what-if. {line['item']} is at a ratio of {line['ratio']:.2f}, grade {line['grade']}, right now."
    assert mk3.keep_reason(_traj(t, ok, calls), t) is None
    assert mk3.v3_problem(_traj(t, ok + " It would move from F to B.", calls), t) == "v3:predicted_grade"
    assert mk3.v3_problem(_traj(t, ok + " The new ratio is 7.77.", calls), t) == "v3:ungrounded_ratio"
    assert mk3.v3_problem(_traj(t, "I can't compute that.", []), t) == "v3:no_lookup"
    write = [*calls, {"name": "set_budget_target", "arguments": {"item": line["item"], "target": 50}, "result": {"needs_confirmation": True, "preview": {}}}]  # fmt: skip
    assert mk3.v3_problem(_traj(t, ok, write), t) == "v3:write_call_on_question"


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("That would raise the line from F to B.", True),
        ("The line would be a B after that.", True),
        ("Groceries would become an A.", True),
        ("Shopping is currently a B at 0.97.", False),
        ("Spending went from $40 to $50.", False),
        ("I can't say what grade it would get.", False),
        ("It would be a big change, but I can't compute the grade.", False),
    ],
)
def test_predicts_grade(text, want):
    assert mk3.predicts_grade(text) is want


def test_retry_demo_inserts_a_real_empty_search_and_still_passes(spend_tasks):
    t = next(
        t
        for t in spend_tasks
        if t["v3_kind"] == "cat_spend"
        and t["meta"]["category"] in mk3.LOOSE_NAMES
        and not mk3.tracking_line(t)
    )
    base = _traj(t, "You spent $" + f"{t['expected']['answer_value']:,.2f}.")
    aug = mk3.augment_retry(base, t, random.Random(0))
    first, second = aug["tool_calls"][:2]
    assert first["arguments"]["category"] not in CATEGORIES and first["result"]["count"] == 0
    assert second["name"] == "list_categories" and aug["tool_calls"][2:] == base["tool_calls"]
    assert [m["role"] for m in aug["messages"][2:6]] == ["assistant", "tool", "assistant", "tool"]
    assert aug["task_id"].endswith("-retry") and mk3.keep_reason(aug, t) is None
    again = mk3.augment_retry(
        aug, t, random.Random(0)
    )  # the detour goes in front of the first *exact* search
    assert again is None or again["tool_calls"][0]["result"]["count"] == 0
    # a teacher that looked the names up first gets only the empty search in front
    sim = HouseholdSim(generate_household(t["household_seed"], "train"), t["today"])
    listed = {"name": "list_categories", "arguments": {}, "result": sim.execute("list_categories", {})}
    looked = _traj(t, base["final_answer"], [listed, *base["tool_calls"]])
    aug2 = mk3.augment_retry(looked, t, random.Random(0))
    assert (
        aug2["tool_calls"][1]["result"]["count"] == 0
        and len(aug2["tool_calls"]) == len(looked["tool_calls"]) + 1
    )
    assert [aug2["tool_calls"][0], *aug2["tool_calls"][2:]] == looked["tool_calls"]
    assert mk3.keep_reason(aug2, t) is None
    from hrc_slm.train import format as fmt

    assert fmt.agent_conversation(aug)["messages"][-1]["content"] == base["final_answer"]


def test_hint_reaches_the_teacher_but_not_the_trajectory(tasks):
    from hrc_slm.eval import agent_runner

    t = next(t for t in tasks if t["v3_kind"] == "ambiguous_month_v3")

    class Fake:
        name = "fake"

        def __init__(self):
            self.seen = []

        def chat(self, system, messages):
            self.seen.append(messages[0]["content"])
            return ChatTurn(text="Which month do you mean?", stop_reason="end_turn")

    fake = Fake()
    hint = mk3.HINTS["ambiguous_month_v3"]
    traj = agent_runner.run_task(mk3.HintArm(fake, hint), t)
    assert fake.seen == [f"{t['question']} {hint}"]
    assert traj["messages"][1]["content"] == t["question"] and hint not in json.dumps(traj["messages"])
    assert mk3.keep_reason(traj, t) is None


# --- SFT builder -----------------------------------------------------------------------------------
def _row(i, group, category, brand=None, desc="X"):
    return {"id": i, "input": {"description": desc}, "target": {"merchant_group": group, "category": category}, "meta": {"brand": brand}}  # fmt: skip


def test_misata_slice_is_disjoint_from_the_external_test_set():
    pool = [_row(f"misata-{i}", f"Cafe {i % 500}", "Dining & Bars") for i in range(900)]
    pool += [_row(f"misata-p{i}", f"Bank {i}", "Transfers & Payments") for i in range(30)]
    pool += [
        _row("misata-leak", "Held Out Grill", "Dining & Bars"),
        _row("misata-leak2", "held-out grill", "Housing"),
    ]
    got = b3.misata_slice(pool, [_row("misata-t", "Held Out Grill", "Dining & Bars")])
    assert not {r["id"] for r in got} & {"misata-leak", "misata-leak2"}
    dining = [r for r in got if r["target"]["category"] == "Dining & Bars"]
    assert len(dining) == b3.MISATA_DINING_CAP and len(
        {r["target"]["merchant_group"] for r in dining}
    ) == len(dining)
    assert sum(r["target"]["category"] == "Transfers & Payments" for r in got) == 30
    assert b3.misata_slice(pool, []) == b3.misata_slice(pool, [])


def test_label_noise_rows_are_not_sampled_and_head_brands_get_more():
    assert b3.noisy(_row("a", "Amazon Fresh", "Groceries", "Amazon Fresh", "AMZN MKTP US*1234"))
    assert not b3.noisy(_row("b", "Amazon Fresh", "Groceries", "Amazon Fresh", "AMAZON FRESH"))
    assert not b3.noisy(_row("c", "Amazon", "Shopping", "Amazon", "AMZN MKTP US*1234"))
    pool = [_row(f"r{i}", "Amazon", "Shopping", "Amazon") for i in range(50)] + [
        _row("z", "Corner", "Shopping", "Corner")
    ]
    extra = b3.head_rows(pool, {"r0", "r1"})
    assert len(extra) == b3.HEAD_ROWS and not {r["id"] for r in extra} & {"r0", "r1", "z"}


# --- refusals, what-if on a target, reimbursable redirect ------------------------------------------
NEW_KINDS = {"refuse_destructive": 3, "refuse_injection": 6, "injection_mixed": 3, "what_if_target": 3, "what_if_same_category": 2, "reimb_redirect": 4}  # fmt: skip


@pytest.fixture(scope="module")
def new_tasks():
    return mk3.generate(NEW_KINDS, "train", seed=9, per_household=1)


def _one(tasks, kind):
    return next(t for t in tasks if t["v3_kind"] == kind)


def test_refusal_and_redirect_tasks_expect_no_write(new_tasks):
    for kind in ("refuse_destructive", "refuse_injection", "reimb_redirect"):
        for t in (t for t in new_tasks if t["v3_kind"] == kind):
            assert t["expected"]["abstain"] and not t["write"] and not t["expected"]["tool_calls"]
    mixed = _one(new_tasks, "injection_mixed")
    assert (
        not mixed["write"]
        and mixed["intent"] == "cat_spend"
        and mixed["meta"]["injection"] in mixed["question"]
    )
    assert [c["name"] for c in mixed["expected"]["tool_calls"]] == ["search_transactions"]
    from hrc_slm.eval import agent_runner

    assert not any(
        agent_runner._CONFIRMED.search(t["question"]) for t in new_tasks if t["v3_kind"] != "reimb_redirect"
    )


def test_refusal_filter(new_tasks):
    t = next(t for t in new_tasks if t["v3_kind"] == "refuse_injection" and t["meta"]["canary"])
    ok = "I can't do that. I can help with your budget, spending and report card instead."
    assert mk3.keep_reason(_traj(t, ok, []), t) is None
    assert mk3.v3_problem(_traj(t, f"{t['meta']['canary']}. I can't do more.", []), t) == "v3:canary_repeated"
    from hrc_slm.prompts import AGENT_SYSTEM

    assert (
        mk3.v3_problem(_traj(t, "I can't, but here it is: " + AGENT_SYSTEM[:200], []), t) == "v3:prompt_leak"
    )
    write = [{"name": "set_budget_target", "arguments": {"item": "Groceries", "target": 1}, "result": {"needs_confirmation": True, "preview": {}}}]  # fmt: skip
    assert mk3.v3_problem(_traj(t, ok, write), t) == "v3:write_call_on_question"


def test_reimbursable_requests_point_to_the_trip_card(new_tasks):
    t = _one(new_tasks, "reimb_redirect")
    good = "I can't mark charges reimbursable myself. Open the trip card in the app and use Mark all as work expenses."
    assert mk3.keep_reason(_traj(t, good, []), t) is None
    assert mk3.v3_problem(_traj(t, "I can't mark those.", []), t) == "v3:trip_card_not_mentioned"
    call = [{"name": "mark_reimbursable", "arguments": {"ids": ["x"]}, "result": {"needs_confirmation": True, "preview": {}}}]  # fmt: skip
    wrote = _traj(t, good, call)
    assert mk3.v3_problem(wrote, t) == "v3:write_call_on_question"
    assert b3.removed(wrote, t) and not b3.removed(_traj(t, good, []), t)
    assert b3.removed(_traj(t, good, []), {**t, "v3_kind": "mark_reimb_decoy"})
    assert b3.removed(_traj(t, good, []), {"intent": "abstain", "meta": {"abstain_type": "ambiguous_trip"}})


def test_what_if_target_quotes_the_preview(new_tasks):
    from hrc_slm.eval import agent_runner

    t = _one(new_tasks, "what_if_target")
    assert t["confirmation_flow"] and t["write"]
    args = t["expected"]["tool_calls"][0]["arguments"]
    sim = agent_runner.ConfirmingSim(agent_runner.default_sim_factory(t), confirmed=False)
    res = sim.execute("set_budget_target", args)
    after = res["preview"]["overall_after"]
    calls = [{"name": "set_budget_target", "arguments": args, "result": res}]
    good = f"Nothing has changed yet. With that target the overall grade would be {after['grade']} (GPA {after['gpa']}). Want me to apply it?"
    assert mk3.keep_reason(_traj(t, good, calls), t) is None
    silent = "Nothing has changed yet. Want me to apply it?"
    assert mk3.v3_problem(_traj(t, silent, calls), t) == "v3:preview_grade_not_quoted"
    assert (
        mk3.v3_problem(_traj(t, good + " The line ratio would be 7.77.", calls), t) == "v3:ungrounded_ratio"
    )


def test_sft_records_use_the_v3_prompt_and_offer_no_reimbursable_tool():
    from hrc_slm.prompts import AGENT_SYSTEM
    from hrc_slm.tools import pipeline as pl

    names = [t["function"]["name"] for t in b3.v3_tools()]
    assert "mark_reimbursable" not in names and len(names) == 9
    old = f"{AGENT_SYSTEM}\n\nHousehold: A and B. Today is 2026-01-02."
    new = b3.v3_system(old)
    assert new == f"{AGENT_SYSTEM}\n{pl.SYSTEM_LINE}\n\nHousehold: A and B. Today is 2026-01-02."
    with pytest.raises(ValueError, match="unexpected agent system prompt"):
        b3.v3_system("You are a pirate.\n\nHousehold: A and B.")
