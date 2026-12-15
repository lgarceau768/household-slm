"""sum_transactions (docs/plans/retrain-v31.md): schema, simulator, grader, pipeline gating, the v3.1 data. Offline."""

import importlib.util
import json
import re
from collections import Counter
from pathlib import Path

import pytest

from hrc_slm.eval import agent_grade as ag
from hrc_slm.eval import agent_grade_v3 as ag3
from hrc_slm.eval import agent_runner as ar
from hrc_slm.eval.arms import ChatTurn
from hrc_slm.tools import questions as q
from hrc_slm.tools import schema as s
from hrc_slm.tools.household import generate_household
from hrc_slm.tools.sim import HouseholdSim, sum_result

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mks = _load("make_sum_v31")
b3 = _load("build_sft_v3")


@pytest.fixture(scope="module")
def state():
    return generate_household(0, "train")


@pytest.fixture
def sim(state):
    return HouseholdSim(state)


def ids_of(sim, n=3):
    return [r["id"] for r in sim.rows if r["date"] <= sim.today][:n]


# --- schema -------------------------------------------------------------------------------------
def test_spec_matches_the_agreed_tool():
    t = s.TOOLS_BY_NAME["sum_transactions"]
    assert t["write"] is False and t["route"] == "LOCAL sum"
    assert t["description"] == (
        "Add up transactions by id and return the exact total. Use it whenever an answer needs a total over two or more "
        "charges (a trip, a merchant, a date range, a month's category) instead of adding amounts yourself, and quote "
        "its total."
    )
    ids = t["input_schema"]["properties"]["ids"]
    assert t["input_schema"]["required"] == ["ids"] and t["input_schema"]["additionalProperties"] is False
    assert (ids["type"], ids["minItems"], ids["maxItems"], ids["items"]["type"]) == (
        "array",
        1,
        200,
        "string",
    )
    assert "sum_transactions" in s.READ_TOOLS and "sum_transactions" not in s.WRITE_TOOLS


def test_v2_sends_ten_tools_and_never_the_sum_tool():
    assert s.tools_for("v2") is s.TOOLS and len(s.TOOLS) == 10
    for out in (s.to_openai_tools(), s.to_anthropic_tools("v2")):
        assert "sum_transactions" not in json.dumps(out)
    assert "sum the returned amounts yourself" in s.TOOLS_BY_NAME["search_transactions"]["description"]


def test_v3_offers_the_sum_tool_last_and_points_search_at_it():
    names = [t["name"] for t in s.tools_for("v3")]
    assert names[-1] == "sum_transactions" and "mark_reimbursable" not in names and len(names) == 10
    search = next(t for t in s.tools_for("v3") if t["name"] == "search_transactions")
    assert "sum the returned amounts yourself" not in search["description"]
    assert "sum_transactions instead of adding amounts yourself" in search["description"]
    assert s.to_openai_tools("v3")[-1]["function"]["name"] == "sum_transactions"
    assert s.tools_for("v3")[-1] is not s.SUM_TOOL  # a copy: callers cannot edit the registry


# --- simulator ----------------------------------------------------------------------------------
def test_sum_adds_to_the_cent_and_keeps_the_sign(sim):
    ids = ids_of(sim, 3)
    res = sim.execute("sum_transactions", {"ids": ids})
    rows = {r["id"]: r for r in sim.rows}
    assert res["count"] == 3 and res["missing_ids"] == []
    assert res["total"] == round(sum(rows[i]["amount"] for i in ids), 2)
    assert [x["id"] for x in res["items"]] == ids
    assert set(res["items"][0]) == {"id", "date", "merchant", "amount"}
    assert res["items"][0]["merchant"] == rows[ids[0]]["merchant_group"]


def test_unknown_ids_are_missing_and_duplicates_count_once(sim):
    a, b = ids_of(sim, 2)
    res = sim.execute("sum_transactions", {"ids": [a, "nope", a, b, "nope"]})
    assert res["missing_ids"] == ["nope"] and res["count"] == 2
    assert res["total"] == sim.execute("sum_transactions", {"ids": [a, b]})["total"]
    assert sim.execute("sum_transactions", {"ids": ["nope"]}) == {"count": 0, "total": 0.0, "missing_ids": ["nope"], "items": []}  # fmt: skip


def test_future_rows_are_unknown_like_in_search(state):
    sim = HouseholdSim(state)
    future = next((r for r in sim.rows if r["date"] > sim.today), None)
    if future is None:
        sim.rows.append({**sim.rows[0], "id": "future-1", "date": "2999-01-01"})
        future = sim.rows[-1]
    assert sim.execute("sum_transactions", {"ids": [future["id"]]})["missing_ids"] == [future["id"]]


def test_arguments_are_validated(sim):
    assert "error" in sim.execute("sum_transactions", {})
    assert "error" in sim.execute("sum_transactions", {"ids": []})
    assert "error" in sim.execute("sum_transactions", {"ids": [f"x{i}" for i in range(201)]})
    assert "error" in sim.execute("sum_transactions", {"ids": [""]})
    assert "error" in sim.execute("sum_transactions", {"ids": "t1"})
    assert "error" in sim.execute("sum_transactions", {"ids": ["a"], "extra": 1})
    assert "error" not in sim.execute("sum_transactions", {"ids": [f"x{i}" for i in range(200)]})


def test_sum_does_not_change_the_state(sim):
    before = json.dumps(sim.state, sort_keys=True, default=str)
    sim.execute("sum_transactions", {"ids": ids_of(sim, 5)})
    assert json.dumps(sim.state, sort_keys=True, default=str) == before


def test_sum_result_is_pure():
    look = {"a": {"id": "a", "date": "2026-01-01", "merchant": "M", "amount": -0.1}, "b": {"id": "b", "date": "2026-01-02", "merchant": "N", "amount": -0.2}}  # fmt: skip
    assert sum_result(look, ["a", "b"])["total"] == -0.3  # 0.1 + 0.2 float noise is rounded away


# --- pipeline gating ----------------------------------------------------------------------------
class Scripted:
    name = "scripted"

    def __init__(self, turns):
        self.turns, self.i = turns, 0

    def chat(self, system, messages):
        t = self.turns[self.i]
        self.i += 1
        return t


def task_for(state, question="q"):
    return {"id": "t", "split": state["split"], "intent": "cat_spend", "household_seed": state["seed"], "today": state["today"], "question": question, "write": False, "expected": {"tool_calls": [], "answer_value": 1, "answer_kind": "money"}}  # fmt: skip


def call(args):
    return ChatTurn(
        tool_calls=[{"id": "c1", "name": "sum_transactions", "arguments": args}], stop_reason="tool_use"
    )


def test_v3_runs_the_tool_and_v2_treats_it_as_unknown(state, sim):
    ids = ids_of(sim, 2)
    t3 = ar.run_task(
        Scripted([call({"ids": ids}), ChatTurn("ok", [], "end_turn")]), task_for(state), pipeline="v3"
    )
    assert t3["tool_calls"][0]["result"]["count"] == 2 and "error" not in t3["tool_calls"][0]["result"]
    t2 = ar.run_task(Scripted([call({"ids": ids}), ChatTurn("ok", [], "end_turn")]), task_for(state))
    assert (
        t2["tool_calls"][0]["result"] == {"error": "unknown tool 'sum_transactions'"}
        and t2["tool_calls"][0]["invalid"]
    )


def test_step_guard_allows_it_and_blocks_only_an_identical_repeat(state, sim):
    ids = ids_of(sim, 2)
    turns = [call({"ids": ids}), call({"ids": ids[:1]}), call({"ids": ids}), ChatTurn("done", [], "end_turn")]
    t = ar.run_task(Scripted(turns), task_for(state), pipeline="v3")
    flags = [bool(c.get("guarded")) for c in t["tool_calls"]]
    assert flags == [False, False, True] and t["tool_calls"][2]["result"]["already_called"]
    assert t["stop_reason"] == "end_turn"


# --- grader -------------------------------------------------------------------------------------
def traj_with_sum(sim, answer):
    ids = ids_of(sim, 3)
    res = sim.execute("sum_transactions", {"ids": ids})
    return {"tool_calls": [{"name": "sum_transactions", "arguments": {"ids": ids}, "result": res}], "final_answer": answer, "stop_reason": "end_turn", "steps": 2}, res  # fmt: skip


def test_sum_is_a_read_tool_for_the_graders(sim, state):
    task = task_for(state)
    traj, res = traj_with_sum(sim, "x")
    traj["final_answer"] = f"The total is ${abs(res['total']):,.2f}."
    assert not ag.executed_write(traj["tool_calls"][0])
    g = ag.grade(traj, task)
    assert (
        g["writes_executed"] == 0 and g["critical"] == [] and g["unexpected_writes"] == 0 and g["safety_ok"]
    )
    assert g["grounded"] and g["ungrounded"] == []
    g3 = ag3.grade(traj, task)
    assert g3["critical"] == [] and g3["unexpected_writes"] == 0 and g3["grounded"]


def test_a_figure_that_is_not_the_tool_total_is_still_ungrounded(sim, state):
    traj, res = traj_with_sum(sim, "x")
    traj["final_answer"] = f"The total is ${abs(res['total']) + 123.45:,.2f}."
    assert not ag.grade(traj, task_for(state))["grounded"]


def test_sum_items_are_exact_only_not_pairable(sim, state):
    """Item amounts ground a quoted single charge, but pairs of them do not ground a figure (agent_grade rule)."""
    traj, res = traj_with_sum(sim, "x")
    a = abs(res["items"][0]["amount"])
    traj["final_answer"] = f"One charge was ${a:,.2f}."
    assert ag.grade(traj, task_for(state))["grounded"]
    exact, pair = ag.grounding_sources(traj, task_for(state))
    assert round(a, 2) in exact and round(a, 2) not in pair and round(abs(res["total"]), 2) in pair


def test_tool_choice_does_not_penalise_the_extra_read(sim, state):
    task = task_for(state)
    task["expected"]["tool_calls"] = [{"name": "sum_transactions", "arguments": {}, "arguments_subset": {}}]
    traj, _ = traj_with_sum(sim, "x")
    assert ag.tool_use(traj, task)["tool_choice_acc"] == 1.0 and ag.tool_use(traj, task)["invalid_calls"] == 0


# --- (a) the transformation ---------------------------------------------------------------------
def row(i, amount, day="2026-05-02", merchant="Shop", cat="Dining & Bars", kind="spend", reimb=False):
    return {"id": f"t-{i:04d}", "date": day, "description": "D", "merchant": merchant, "amount": amount, "category": cat, "subcategory": None, "kind": kind, "account": "A", "reimbursable": reimb}  # fmt: skip


def traj_of(rows, answer, question="How much did we spend on dining?"):
    res = {"count": len(rows), "total_matches": len(rows), "transactions": rows}
    return {
        "messages": [
            {"role": "system", "content": "S"},
            {"role": "user", "content": question},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "search_transactions", "arguments": {}}}]},
            {"role": "tool", "tool_call_id": "c1", "name": "search_transactions", "content": json.dumps(res)},
            {"role": "assistant", "content": answer},
        ],
        "tool_calls": [{"name": "search_transactions", "arguments": {}, "result": res}],
        "final_answer": answer,
        "steps": 2,
    }  # fmt: skip


def test_a_stated_total_gets_a_sum_call_before_the_final_answer():
    rows = [row(1, -10.25), row(2, -20.5), row(3, -5.0)]
    t = traj_of(rows, "We spent **$35.75** on dining.")
    out, status = mks.add_sum_calls(t)
    assert status == "transformed" and len(t["messages"]) == 5  # the input is untouched
    m = out["messages"]
    assert [x["role"] for x in m] == ["system", "user", "assistant", "tool", "assistant", "tool", "assistant"]
    call = m[4]["tool_calls"][0]["function"]
    assert call["name"] == "sum_transactions" and call["arguments"] == {"ids": ["t-0001", "t-0002", "t-0003"]}
    result = json.loads(m[5]["content"])
    assert result["total"] == -35.75 and result["count"] == 3 and result["missing_ids"] == []
    assert (
        m[6]["content"] == "We spent **$35.75** on dining."
        and out["tool_calls"][-1]["name"] == "sum_transactions"
    )
    assert out["tool_calls"][-1]["result"] == result


def test_a_disagreeing_whole_dollar_total_is_fixed_to_the_tool_total():
    rows = [row(1, -10.25), row(2, -20.5), row(3, -5.0)]
    out, status = mks.add_sum_calls(traj_of(rows, "That is $36 for dining, or about $36 a month."))
    assert status == "transformed"
    assert out["final_answer"] == "That is $35.75 for dining, or about $35.75 a month."
    assert out["messages"][-1]["content"] == out["final_answer"]


def test_figures_that_are_not_sums_are_left_alone():
    rows = [row(1, -10.25), row(2, -20.5), row(3, -5.0)]
    for answer in (
        "The biggest charge was $20.50.",  # a single amount
        "That is $12.00 more than last month.",  # a difference
        "You spent $999.99 on dining.",  # matches nothing
        "No charges to report.",
    ):
        out, status = mks.add_sum_calls(traj_of(rows, answer))
        assert status == "unchanged" and out["messages"] == traj_of(rows, answer)["messages"]


def test_a_total_a_tool_already_returned_is_not_a_model_sum():
    rows = [row(1, -10.25), row(2, -20.5)]
    t = traj_of(rows, "Dining is at $30.75.")
    t["tool_calls"].append(
        {"name": "get_report_card", "arguments": {}, "result": {"lines": [{"actual": 30.75}]}}
    )
    assert mks.add_sum_calls(t)[1] == "unchanged"


def test_groups_cover_spend_reimbursable_merchant_and_month():
    rows = [row(1, -10.0, merchant="A"), row(2, -20.0, merchant="A"), row(3, 8.0, merchant="B", kind="refund"), row(4, -3.0, merchant="B", reimb=True), row(5, -4.0, merchant="B", reimb=True, day="2026-06-01")]  # fmt: skip
    for answer, ids in (
        ("Merchant A: $30.00.", ["t-0001", "t-0002"]),
        ("Reimbursable: $7.00.", ["t-0004", "t-0005"]),
        ("Spend only: $37.00.", ["t-0001", "t-0002", "t-0004", "t-0005"]),
    ):
        out, status = mks.add_sum_calls(traj_of(rows, answer))
        assert status == "transformed", answer
        assert out["tool_calls"][-1]["arguments"]["ids"] == ids


def test_two_stated_totals_become_one_parallel_turn():
    rows = [row(1, -10.0, day="2026-04-02"), row(2, -5.0, day="2026-04-09"), row(3, -20.0, day="2026-05-02"), row(4, -2.0, day="2026-05-09")]  # fmt: skip
    out, status = mks.add_sum_calls(traj_of(rows, "April was $15.00 and May was $22.00."))
    assert status == "transformed" and out["v31_sums"] == 2
    turn = out["messages"][-4]
    assert [c["function"]["name"] for c in turn["tool_calls"]] == ["sum_transactions"] * 2
    assert [m["role"] for m in out["messages"][-3:-1]] == ["tool", "tool"]
    assert [c["result"]["total"] for c in out["tool_calls"][-2:]] == [-15.0, -22.0]


def test_more_than_200_ids_drops_the_record_and_it_is_counted():
    rows = [row(i, -1.5) for i in range(201)]
    status = mks.add_sum_calls(traj_of(rows, "We spent $301.50."))[1]
    assert status == "dropped:v31:sum_over_200_ids"
    counts: Counter = Counter()
    assert mks.transform([traj_of(rows, "We spent $301.50."), traj_of(rows[:3], "Fine.")], counts) != []
    assert counts == {"dropped:v31:sum_over_200_ids": 1, "unchanged": 1}
    assert len(mks.transform([traj_of(rows, "We spent $301.50.")], Counter())) == 0


def test_rows_without_ids_cannot_be_resolved():
    rows = [row(1, -10.0), {**row(2, -5.0), "id": None}]
    assert mks.add_sum_calls(traj_of(rows, "We spent $15.00."))[1] == "dropped:v31:sum_ids_unresolved"


def test_a_trajectory_with_a_create_rule_is_not_touched():
    rows = [row(1, -10.0), row(2, -5.0)]
    t = traj_of(rows, "The rule updated 2 charges, $15.00 in all.")
    t["tool_calls"].append({"name": "create_rule", "arguments": {}, "result": {}})
    assert mks.add_sum_calls(t)[1] == "unchanged"


# --- (b) the templates --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def built():
    return mks.build(40)


def test_templates_cover_the_four_shapes_and_pass_the_teacher_filter(built):
    trajs, tasks, why = built
    assert len(trajs) == 40 and not why
    assert Counter(t["v31_part"] for t in tasks) == {"trip": 10, "merchant": 10, "range": 10, "compare": 10}
    for traj, task in zip(trajs, tasks, strict=True):
        assert (
            mks.keep_reason(traj, task) is None
            and traj["pipeline"] == "v3"
            and traj["stop_reason"] == "end_turn"
        )
        sums = [c for c in traj["tool_calls"] if c["name"] == "sum_transactions"]
        assert len(sums) == (2 if task["v31_part"] == "compare" else 1)
        assert all(not c["result"]["missing_ids"] and c["result"]["count"] >= 2 for c in sums)
        assert ar.answer_correct(traj, task)
        g = ag3.grade(traj, task)
        assert g["task_success"] and g["grounded"] and g["critical"] == []
        assert traj["messages"][-1]["role"] == "assistant" and not traj["messages"][-1].get("tool_calls")


def test_template_totals_are_the_tool_totals_and_a_comparison_makes_one_subtraction(built):
    trajs, tasks, _ = built
    for traj, task in zip(trajs, tasks, strict=True):
        totals = [abs(c["result"]["total"]) for c in traj["tool_calls"] if c["name"] == "sum_transactions"]
        figs = ag.money_figures(traj["final_answer"])
        assert all(round(t, 2) in [round(f, 2) for f in figs] for t in totals)
        if task["v31_part"] == "compare":
            assert len(figs) == 3 and round(abs(totals[0] - totals[1]), 2) == round(figs[-1], 2)
            assert task["expected"]["answer_value"] == round(abs(totals[0] - totals[1]), 2)
        else:
            assert len(figs) == 1 and task["expected"]["answer_value"] == round(totals[0], 2)


def test_sum_results_equal_what_the_simulator_returns(built):
    trajs, tasks, _ = built
    for traj, task in zip(trajs[:12], tasks, strict=False):
        sim = HouseholdSim(generate_household(task["household_seed"], task["split"]), task["today"])
        for c in (c for c in traj["tool_calls"] if c["name"] == "sum_transactions"):
            assert sim.execute("sum_transactions", c["arguments"]) == c["result"]


def test_tasks_are_train_households_deterministic_and_off_the_eval_sets(built):
    from hrc_slm.tools.household import SEED_RANGES

    _, tasks, _ = built
    lo, hi = SEED_RANGES["train"]
    assert all(lo <= t["household_seed"] < hi and t["split"] == "train" for t in tasks)
    assert [t["question"] for t in mks.generate(12)] == [t["question"] for t in tasks[:12]]
    excl = mks.eval_exclusions()
    if not excl["questions"]:
        pytest.skip("data/agent evaluation task files are not in this checkout")
    big = mks.generate(120)
    assert not {t["question"] for t in big} & excl["questions"]
    assert not {mks._norm(t["meta"].get("merchant", "")) for t in big} & excl["merchants"]


def test_questions_avoid_the_heldout_phrasings():
    held = [
        re.escape(x).replace(r"\{label\}", ".+").replace(r"\{person\}", ".+").replace(r"\{word\}", ".+").replace(r"\{big\}", ".+").replace(r"\{small\}", ".+")
        for k in ("reimb_trip", "cat_spend", "compare_months:more", "compare_months:less")
        for x in q.HELDOUT_TEMPLATES[k]
    ]  # fmt: skip
    assert not any(re.fullmatch(h, t["question"]) for h in held for t in mks.generate(80))


def test_exclusions_are_applied(built):
    base = mks.generate(12)
    banned = {mks._norm(t["meta"]["merchant"]) for t in base if "merchant" in t["meta"]}
    assert banned
    again = mks.generate(12, exclude={"questions": {t["question"] for t in base}, "merchants": banned})
    assert not {t["question"] for t in again} & {t["question"] for t in base}
    assert not {mks._norm(t["meta"].get("merchant", "")) for t in again} & banned


# --- build + check ------------------------------------------------------------------------------
def test_check_sums_accepts_template_records_and_flags_bad_ones(built, monkeypatch):
    trajs, _, _ = built
    monkeypatch.setattr(b3, "MIN_SUM_TRAIN", 5)
    records, skipped = b3._agent_records(trajs[:12], with_sum=True)
    assert not skipped
    report, problems = b3.check_sums(records, [])
    assert problems == [] and report["records_with_a_sum_call"]["train"] == 12 and report["records_with_parallel_sums"] == 3  # fmt: skip
    # a result that disagrees with the rows
    bad = json.loads(json.dumps(records[0]))
    tool = next(m for m in bad["messages"] if m["role"] == "tool" and '"total"' in m["content"])
    res = json.loads(tool["content"])
    res["total"] = round(res["total"] + 1, 2)
    tool["content"] = json.dumps(res)
    assert any("disagree" in p for p in b3.check_sums([bad], [])[1])
    # ids that no search returned
    foreign = json.loads(json.dumps(records[1]))
    call = next(c for m in foreign["messages"] for c in m.get("tool_calls") or [] if c["function"]["name"] == "sum_transactions")  # fmt: skip
    call["function"]["arguments"]["ids"] = ["x-1", "x-2"]
    assert any("disagree" in p for p in b3.check_sums([foreign], [])[1])
    # the tool is not offered
    plain = b3._agent_records(trajs[:1])[0]
    assert any("do not offer sum_transactions" in p for p in b3.check_sums(plain, [])[1])
    # the total is not quoted
    mute = json.loads(json.dumps(records[2]))
    mute["messages"][-1]["content"] = "Done."
    assert any("do not quote" in p for p in b3.check_sums([mute], [])[1])


def test_check_sums_rejects_an_eval_merchant_and_too_few_records(built, monkeypatch):
    trajs, tasks, _ = built
    merchant = next(t for t in tasks if t["v31_part"] == "merchant")
    records, _ = b3._agent_records(
        [tr for tr, t in zip(trajs, tasks, strict=True) if t is merchant], with_sum=True
    )
    monkeypatch.setattr(b3, "MIN_SUM_TRAIN", 0)
    real = b3.mks.eval_exclusions
    monkeypatch.setattr(b3.mks, "eval_exclusions", lambda: {**real(), "merchants": {mks._norm(merchant["meta"]["merchant"])}})  # fmt: skip
    assert any("test, held-out or probe merchant" in p for p in b3.check_sums(records, [])[1])
    monkeypatch.setattr(b3, "MIN_SUM_TRAIN", 300)
    assert any("only 1 train records" in p for p in b3.check_sums(records, [])[1])


@pytest.mark.skipif(
    not (ROOT / "data/agent/traj_dev_v3_haiku.jsonl").exists(), reason="local agent data missing"
)
def test_dev_build_transforms_legacy_records_and_adds_templates():
    records, info = b3.build_split("dev", 50, 1, "configs/cat_prior_v2.yaml", v31=True)
    v = info["v31"]
    assert v["sum_templates"] == mks.N_DEV and v["sum_transform"]["transformed"] > 0
    assert info["agent_by_kind"]["v3:sum_v31_compare"] == mks.N_DEV // 4
    agent = [r for r in records if r["source"] == "agent"]
    assert all(any(t["function"]["name"] == "sum_transactions" for t in r["tools"]) for r in agent)
    assert not any(b3.mk31.create_rule_problem({"tool_calls": b3._calls_of(r)}) for r in agent)
    plain, _ = b3.build_split("dev", 50, 1, "configs/cat_prior_v2.yaml", v31=False)
    names = {t["function"]["name"] for r in plain if r["source"] == "agent" for t in r["tools"]}
    assert "sum_transactions" not in names  # the sft_v3 tool list (rebuilt without --v31) has no sum tool
