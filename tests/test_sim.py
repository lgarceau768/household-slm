"""HouseholdSim: every tool, error handling, write effects, grading parity with the grading port."""

import pytest

from hrc_slm.tools.grading import grade
from hrc_slm.tools.household import add_months, generate_household
from hrc_slm.tools.schema import TOOLS
from hrc_slm.tools.sim import HouseholdSim, validate


@pytest.fixture(scope="module")
def state():
    return generate_household(1, "train")


@pytest.fixture
def sim(state):
    return HouseholdSim(state)


def test_every_tool_runs_and_is_json_serializable(sim):
    import json

    args = {
        "get_report_card": {},
        "get_dashboard": {},
        "search_transactions": {"limit": 5},
        "get_budget": {},
        "get_plan": {},
        "list_categories": {},
        "set_budget_target": {"item": "Groceries", "target": 800},
        "categorize_transaction": {"id": sim.rows[0]["id"], "category": "Shopping", "subcategory": None},
        "create_rule": {"pattern": "zzzz-no-match", "category": "Shopping"},
        "mark_reimbursable": {"ids": [sim.rows[1]["id"]]},
    }
    assert set(args) == {t["name"] for t in TOOLS}
    for name, a in args.items():
        res = sim.execute(name, a)
        assert "error" not in res, (name, res)
        json.dumps(res)


def test_errors_not_exceptions(sim):
    assert "unknown tool" in sim.execute("nope", {})["error"]
    assert "unexpected argument" in sim.execute("get_plan", {"x": 1})["error"]
    assert "missing required" in sim.execute("set_budget_target", {"item": "Rent"})["error"]
    assert "error" in sim.execute("set_budget_target", {"item": "Rent", "target": -5})
    assert "error" in sim.execute("set_budget_target", {"item": "No such line", "target": 5})
    assert "error" in sim.execute("get_report_card", {"period": "July"})
    assert "error" in sim.execute("search_transactions", {"limit": 0})
    assert "error" in sim.execute("search_transactions", {"start": "2026/01/01"})
    assert "error" in sim.execute("categorize_transaction", {"id": "zzz", "category": "Groceries"})
    assert "error" in sim.execute("categorize_transaction", {"id": sim.rows[0]["id"], "category": "Nope"})
    assert "error" in sim.execute(
        "categorize_transaction", {"id": sim.rows[0]["id"], "category": "Groceries", "subcategory": "Bar"}
    )
    assert "error" in sim.execute("create_rule", {"pattern": "(", "category": "Groceries"})
    assert "error" in sim.execute("mark_reimbursable", {"ids": ["nope"]})
    assert "error" in sim.execute("mark_reimbursable", {"ids": []})
    assert sim.execute("get_plan", None).get("debts")
    assert "error" in sim.execute("get_plan", "x")  # type: ignore[arg-type]


def test_validate_rejects_bool_as_number():
    assert validate({"target": True}, {"type": "object", "properties": {"target": {"type": "number"}}})


def test_report_card_matches_grading_port(sim, state):
    res = sim.execute("get_report_card", {"period": add_months(state["today"][:7], -1)})
    period = res["period"]
    ledger = [r for r in state["transactions"] if r["date"][:7] == period]
    direct = grade(ledger, state["budget"], {"as_of": res["as_of"], "prorate": 1.0})
    assert res["overall"]["gpa"] == direct["overall"]["gpa"] is not None
    assert {x["item"]: x["grade"] for x in res["lines"]} == {x["item"]: x["grade"] for x in direct["lines"]}


def test_report_card_default_period_is_current_month(sim, state):
    assert sim.execute("get_report_card")["period"] == state["today"][:7]
    assert sim.execute("get_report_card", {"period": "2030-01"})["overall"]["gpa"] is None


def test_search_filters_and_order(sim):
    allr = sim.execute("search_transactions", {})
    dates = [t["date"] for t in allr["transactions"]]
    assert dates == sorted(dates, reverse=True)
    assert allr["total_matches"] == len(sim.rows)
    t = allr["transactions"][10]
    one = sim.execute(
        "search_transactions", {"start": t["date"], "end": t["date"], "category": t["category"]}
    )
    assert t["id"] in {x["id"] for x in one["transactions"]}
    by_m = sim.execute("search_transactions", {"merchant": t["merchant"].upper()})
    assert by_m["total_matches"] >= 1 and all(
        t["merchant"].lower() in (x["description"] + x["merchant"]).lower() for x in by_m["transactions"]
    )
    big = sim.execute("search_transactions", {"min_amount": 500})
    assert all(abs(x["amount"]) >= 500 for x in big["transactions"])
    small = sim.execute("search_transactions", {"max_amount": 20})
    assert all(abs(x["amount"]) <= 20 for x in small["transactions"])
    assert sim.execute("search_transactions", {"limit": 3})["count"] == 3


def test_dashboard_and_plan(sim):
    d = sim.execute("get_dashboard")
    assert d["left_to_spend"]["this_week"] <= d["left_to_spend"]["month"]
    order = d["debt_plan"]["order"]
    assert [o["rank"] for o in order] == list(range(1, len(order) + 1))
    non_min = [o for o in order if not o["minimum_only"]]
    assert [o["effective_apr"] for o in non_min] == sorted(
        (o["effective_apr"] for o in non_min), reverse=True
    )
    plan = sim.execute("get_plan")
    assert {"decisions", "debts", "trips", "goals", "personal_allowances"} <= set(plan)


def test_write_tools_mutate_only_this_sim(state):
    a, b = HouseholdSim(state), HouseholdSim(state)
    before = b.execute("get_budget")
    res = a.execute("set_budget_target", {"item": "Groceries", "target": 999})
    assert res["old_target"] != 999 and res["new_target"] == 999
    assert next(x for x in a.execute("get_budget")["lines"] if x["item"] == "Groceries")["target"] == 999
    assert b.execute("get_budget") == before
    assert next(ln for ln in state["budget"] if ln["item"] == "Groceries")["target"] != 999


def test_categorize_rule_and_reimbursable(sim):
    row = next(r for r in sim.rows if r["kind"] == "spend" and r["category"] != "Pets")
    res = sim.execute("categorize_transaction", {"id": row["id"], "category": "Pets", "subcategory": "Vet"})
    assert res["new"] == {"category": "Pets", "subcategory": "Vet"} and res["old"]["category"] != "Pets"
    assert row["category"] == "Pets"
    mg = row["merchant_group"]
    rule = sim.execute(
        "create_rule",
        {"pattern": mg.lower(), "field": "merchant", "category": "Gifts", "subcategory": "Donation"},
    )
    expected = sum(1 for r in sim.rows if r["merchant_group"] == mg)
    assert rule["transactions_updated"] >= expected and all(
        r["category"] == "Gifts" for r in sim.rows if r["merchant_group"] == mg
    )
    ids = [r["id"] for r in sim.rows[:3]]
    mk = sim.execute("mark_reimbursable", {"ids": ids + ["ghost"]})
    assert mk["marked"] == ids and mk["not_found"] == ["ghost"]
    assert mk["total_amount"] == round(sum(abs(r["amount"]) for r in sim.rows[:3]), 2)
    assert all(r["reimbursable"] for r in sim.rows[:3])


def test_subtotal_target_is_rejected(state):
    sub = next((ln for ln in state["budget"] if ln["kind"] == "subtotal"), None)
    if sub is None:
        pytest.skip("household has no subtotal line")
    assert "error" in HouseholdSim(state).execute("set_budget_target", {"item": sub["item"], "target": 10})


def test_calls_are_logged(sim):
    sim.execute("get_plan")
    sim.execute("bogus")
    assert [c["name"] for c in sim.calls] == ["get_plan", "bogus"]
