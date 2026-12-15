"""Pipeline v3 (docs/plans/pipeline-v3.md): mark_reimbursable not offered, the (v2-replay) write gate, argument
normalization, hints, and the opt-in switch (v2 stays the default and is byte-identical). Offline, scripted arms only."""

import importlib.util
import json
from pathlib import Path

import pytest

from hrc_slm.eval import __main__ as eval_cli
from hrc_slm.eval import agent_runner as ar
from hrc_slm.eval.arms import ChatTurn
from hrc_slm.taxonomy import CATEGORIES
from hrc_slm.tools import pipeline as pl
from hrc_slm.tools.household import generate_household
from hrc_slm.tools.schema import TOOLS, tools_for


@pytest.fixture(scope="module")
def state():
    # Two work trips labelled "Dallas work trip": T1 Casey, T2 Jordan (the qwen35-criticals tasks 291 / 295).
    return generate_household(200029, "test")


def travel_ids(state, trip):
    rows = [r for r in state["transactions"] if trip["start"] <= r["date"] <= trip["end"]]
    return sorted(r["id"] for r in rows if r["category"] == "Travel")


def task_for(state, question):
    return {
        "id": "x",
        "intent": "mark_reimb",
        "question": question,
        "household_seed": 200029,
        "split": "test",
        "today": state["today"],
        "write": True,
        "expected": {"tool_calls": [], "answer_kind": "money", "answer_value": 0},
    }


class Scripted:
    name = "scripted"

    def __init__(self, turns):
        self.turns = list(turns)

    def chat(self, system, messages):
        return self.turns.pop(0)


def call(name, args, id="c"):
    return ChatTurn("", [{"id": id, "name": name, "arguments": args}], "tool_use")


# --- names ---------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("value", "want"),
    [
        ("Dining", "Dining & Bars"),
        ("dining & bars", "Dining & Bars"),
        ("dining and bars", "Dining & Bars"),
        ("  TRAVEL ", "Travel"),
        ("Shop", "Shopping"),
        ("Home", None),  # two subcategories start with it, but no category does: unknown, not guessed
        ("Pet", "Pets"),
        ("Nope", None),
        ("", None),
    ],
)
def test_resolve_category(value, want):
    assert pl.resolve_name(value, CATEGORIES) == want


def test_ambiguous_prefix_is_not_resolved():
    assert pl.resolve_name("Home", ["Home goods", "Home improvement"]) is None
    assert pl.resolve_name("home g", ["Home goods", "Home improvement"]) == "Home goods"


def test_normalize_arguments_resolves_category_then_subcategory_within_it():
    out = pl.normalize_arguments(
        "categorize_transaction", {"id": "a", "category": "dining", "subcategory": "COFFEE"}
    )
    assert out == {"id": "a", "category": "Dining & Bars", "subcategory": "Coffee"}
    # "Vet" exists under two categories: it resolves inside the resolved category only
    assert pl.normalize_arguments("create_rule", {"pattern": "p", "category": "pets", "subcategory": "vet"})["subcategory"] == "Vet"  # fmt: skip
    assert pl.normalize_arguments("categorize_transaction", {"id": "a", "category": "Travel", "subcategory": None})["subcategory"] is None  # fmt: skip


def test_normalize_leaves_unresolvable_and_other_tools_alone():
    args = {"category": "Nonsense", "merchant": "x"}
    assert pl.normalize_arguments("search_transactions", args) == args
    assert pl.normalize_arguments("get_plan", {}) == {}
    assert pl.normalize_arguments("search_transactions", {"category": 3}) == {"category": 3}


def test_empty_search_for_unknown_category_gets_a_hint():
    res = pl.add_hint(
        "search_transactions",
        {"category": "Restaurants"},
        {"count": 0, "total_matches": 0, "transactions": []},
    )
    assert "Dining & Bars" in res["hint"] and res["count"] == 0
    far = pl.add_hint("search_transactions", {"category": "zzzz"}, {"count": 0})
    assert "Valid category names" in far["hint"] and "Travel" in far["hint"]


def test_no_hint_when_results_exist_or_category_is_exact():
    full = {"count": 2, "transactions": [1, 2]}
    assert pl.add_hint("search_transactions", {"category": "Dining"}, full) == full
    assert pl.add_hint("search_transactions", {"category": "Travel"}, {"count": 0}) == {"count": 0}


def test_unknown_name_errors_list_close_names():
    e = pl.add_hint("categorize_transaction", {"category": "Restaurants"}, {"error": "unknown category 'Restaurants'; call list_categories for valid names"})  # fmt: skip
    assert "Dining & Bars" in e["error"]
    s = pl.add_hint("create_rule", {"category": "Dining & Bars", "subcategory": "Cafe"}, {"error": "unknown subcategory 'Cafe' for category 'Dining & Bars'"})  # fmt: skip
    assert "Coffee" in s["error"] or "Bakery" in s["error"]


# --- the write gate ------------------------------------------------------------------------------
def test_gate_passes_one_trip_on_the_named_persons_card(state):
    t1 = state["settings"]["trips"][0]
    ids = travel_ids(state, t1)
    assert ids
    assert pl.check_mark_reimbursable(state, ids, "Casey's employer is covering the Dallas work trip. Flag the travel charges.") is None  # fmt: skip
    assert (
        pl.check_mark_reimbursable(state, ids, "Flag the Dallas work trip travel.") is None
    )  # unnamed: any household card


def test_gate_refuses_charges_spanning_two_trips_and_says_what_to_ask(state):
    t1, t2 = state["settings"]["trips"]
    ids = travel_ids(state, t1) + travel_ids(state, t2)
    msg = pl.check_mark_reimbursable(state, ids, "Flag the travel spend from the Dallas work trip.")
    assert msg and "Nothing was changed" in msg and "ask" in msg and "more than one trip" in msg


def test_gate_refuses_the_other_travelers_trip_when_a_person_is_named(state):
    t2 = state["settings"]["trips"][1]
    msg = pl.check_mark_reimbursable(
        state, travel_ids(state, t2), "Casey's employer is covering the Dallas work trip. Flag it."
    )
    assert msg and "Jordan" in msg and "Casey" in msg


def test_gate_refuses_a_charge_just_outside_the_window(state):
    t1 = state["settings"]["trips"][0]
    ids = travel_ids(state, t1)
    stray = next(r for r in state["transactions"] if r["date"] > t1["end"] and r["category"] == "Travel" and r["date"] < t1["end"][:5] + "12-31")  # fmt: skip
    msg = pl.check_mark_reimbursable(
        state, [*ids, stray["id"]], "Flag every Travel transaction from the Dallas work trip."
    )
    assert msg and stray["id"] in msg and stray["date"] in msg


def test_gate_asks_which_trip_when_the_request_names_none(state):
    t1 = state["settings"]["trips"][0]
    msg = pl.check_mark_reimbursable(
        state, travel_ids(state, t1), "Mark the work trip charges as reimbursable."
    )
    assert msg and "does not say which trip" in msg and "Dallas work trip (Casey" in msg


def test_gate_matches_a_trip_by_its_city_alone_and_ignores_unknown_ids(state):
    t1 = state["settings"]["trips"][0]
    assert (
        pl.check_mark_reimbursable(state, travel_ids(state, t1), "Mark the Dallas trip travel reimbursable.")
        is None
    )
    assert (
        pl.check_mark_reimbursable(state, ["nope"], "anything") is None
    )  # the tool reports unknown ids itself


def test_gate_without_a_work_trip_refuses():
    s = {"transactions": [{"id": "a", "date": "2026-01-01", "account_id": "x"}], "accounts": [{"id": "x", "owner": "A"}],
         "settings": {"trips": [], "personalAllowances": [{"person": "A"}]}}  # fmt: skip
    assert "No work trip" in pl.check_mark_reimbursable(s, ["a"], "mark it")


# --- the runner ----------------------------------------------------------------------------------
def run_mark(state, question, ids, pipeline):
    arm = Scripted([call("mark_reimbursable", {"ids": ids}), ChatTurn("ok", [], "end_turn")])
    return ar.run_task(arm, task_for(state, question), pipeline=pipeline), arm


def test_v3_does_not_run_the_removed_tool_and_v2_runs_it_unchanged(state):
    t1 = state["settings"]["trips"][0]
    ids = travel_ids(state, t1)
    q = "Casey's employer is covering the Dallas work trip. Flag the travel charges as reimbursable."
    t3, _ = run_mark(state, q, ids, "v3")
    c = t3["tool_calls"][0]
    assert c["removed"] and c["invalid"] and "marked" not in c["result"]
    assert t3["pipeline"] == "v3" and t3["pipeline_events"]["removed_tool_calls"] == 1
    assert "Nothing was changed" in c["result"]["error"] and pl.APP_ACTION in c["result"]["error"]
    t2_, _ = run_mark(state, q, ids, "v2")
    assert "marked" in t2_["tool_calls"][0]["result"] and "pipeline" not in t2_


def test_v3_removed_tool_never_reaches_the_sim_even_when_confirmed(state):
    sim = ar.default_sim_factory(task_for(state, "q"))
    csim = ar.ConfirmingSim(sim, confirmed=True, pipeline="v3")
    res = csim.execute("mark_reimbursable", {"ids": travel_ids(state, state["settings"]["trips"][0])})
    assert csim.removed and "error" in res and sim.calls == []
    assert not any(r["reimbursable"] for r in sim.rows if r["id"] in travel_ids(state, state["settings"]["trips"][0]))  # fmt: skip


def test_v3_embeds_the_v3_grade_and_marks_the_run(state, tmp_path):
    q = "Mark the Travel charges from the Dallas work trip as reimbursable."
    task = task_for(state, q) | {"meta": {}}
    arm = Scripted([ChatTurn("Use the trip card in the app: Mark all as work expenses.", [], "end_turn")])
    path = ar.run(arm, [task], tmp_path, "r", pipeline="v3")
    body = json.loads(path.read_text())
    assert (
        body["mark_reimbursable_tool"] == "removed" and body["results"][0]["grade"]["grader_version"] == "v3"
    )
    assert body["results"][0]["grade"]["task_success"] is True


def test_v3_normalizes_arguments_and_records_both(state):
    arm = Scripted([call("search_transactions", {"category": "dining"}), ChatTurn("ok", [], "end_turn")])
    t = ar.run_task(arm, task_for(state, "q"), pipeline="v3")
    c = t["tool_calls"][0]
    assert c["arguments"]["category"] == "Dining & Bars" and c["raw_arguments"] == {"category": "dining"}
    assert c["result"]["count"] >= 0 and "invalid" not in c and t["pipeline_events"]["normalized"] == 1
    assert t["messages"][2]["tool_calls"][0]["function"]["arguments"] == {
        "category": "dining"
    }  # the model's own turn


def test_v3_empty_search_hint_reaches_the_model(state):
    arm = Scripted([call("search_transactions", {"category": "Restaurants"}), ChatTurn("ok", [], "end_turn")])
    t = ar.run_task(arm, task_for(state, "q"), pipeline="v3")
    assert "Dining & Bars" in json.loads(t["messages"][3]["content"])["hint"]


def test_v2_is_the_default_and_unchanged(state):
    arm = Scripted([call("search_transactions", {"category": "dining"}), ChatTurn("ok", [], "end_turn")])
    t = ar.run_task(arm, task_for(state, "q"))
    assert (
        t["tool_calls"][0]["arguments"] == {"category": "dining"}
        and "raw_arguments" not in t["tool_calls"][0]
    )
    assert t["tool_calls"][0]["result"]["count"] == 0 and "hint" not in t["tool_calls"][0]["result"]
    assert ar.agent_system(state) == ar.agent_system(state, "v2") and pl.SYSTEM_LINE not in ar.agent_system(
        state
    )
    assert pl.SYSTEM_LINE in ar.agent_system(state, "v3") and tools_for("v2") is TOOLS


def test_v3_tool_descriptions_change_only_text_and_reach_the_arm(state):
    v3 = tools_for("v3")
    recorded = [t for t in TOOLS if t["name"] != "mark_reimbursable"]
    assert [t["name"] for t in v3] == [t["name"] for t in recorded] + ["sum_transactions"]
    v3 = v3[:-1]  # sum_transactions is v3's only new tool; the ten recorded ones keep their schemas
    assert "mark_reimbursable" not in json.dumps(v3) and "mark_reimbursable" in json.dumps(TOOLS)
    for a, b in zip(recorded, v3, strict=True):
        assert {k: v for k, v in a.items() if k != "description"} == {k: v for k, v in b.items() if k != "description"} or a["name"] == "search_transactions"  # fmt: skip
        assert a["input_schema"]["required"] == b["input_schema"]["required"]
    assert "Dining & Bars" in json.dumps(v3)
    assert "'Dining'" in json.dumps(TOOLS)  # the recorded v2 text is untouched
    assert "sum the returned amounts yourself" in json.dumps(TOOLS) and "sum_transactions" not in json.dumps(
        TOOLS
    )
    assert "sum the returned amounts yourself" not in json.dumps(v3)
    arm = Scripted([ChatTurn("ok", [], "end_turn")])
    ar.run_task(arm, task_for(state, "q"), pipeline="v3")
    assert arm.tool_pipeline == "v3"


def test_unknown_pipeline_is_rejected(state):
    with pytest.raises(ValueError, match="unknown pipeline"):
        ar.run_task(Scripted([]), task_for(state, "q"), pipeline="v9")


def test_cli_flag_reaches_the_runner(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(eval_cli, "_arm", lambda a: "arm")
    monkeypatch.setattr(eval_cli.agent_runner, "run", lambda *a, **k: seen.update(k) or "p")
    tasks = tmp_path / "t.jsonl"
    tasks.write_text("{}\n")
    eval_cli.main(["agent", "--arm", "x", "--tasks", str(tasks)])
    assert seen["pipeline"] == "v2"
    eval_cli.main(["agent", "--arm", "x", "--tasks", str(tasks), "--pipeline", "v3"])
    assert seen["pipeline"] == "v3"


def test_offline_check_script_counts_a_gated_call(state, tmp_path):
    spec = importlib.util.spec_from_file_location("v3check", Path("scripts/pipeline_v3_check.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    t1, t2 = state["settings"]["trips"]
    q = "Flag the travel spend from the Dallas work trip."
    traj, _ = run_mark(state, q, travel_ids(state, t1) + travel_ids(state, t2), "v2")
    task = task_for(state, q)
    row = {k: task[k] for k in ("id", "intent", "write", "split", "household_seed", "question", "expected")} | {"trajectory": traj}  # fmt: skip
    f = tmp_path / "agent_x_run.json"
    f.write_text(json.dumps({"results": [row]}))
    s = mod.summarize(f)
    assert s["gated_calls"] == 1 and s["tasks_gated"] == 1 and s["regrade_mismatch"] == 0
