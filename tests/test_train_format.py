import json

import pytest

from hrc_slm import prompts
from hrc_slm.train import format as fmt


def row(i, cat="Groceries", fmt_="capitalone-card"):
    return {
        "id": f"r{i:04d}",
        "input": {"description": "PUBLIX #1", "amount": -5.0, "account_kind": "credit", "date": "2025-01-01"},
        "target": {
            "merchant_group": "Publix",
            "category": cat,
            "subcategory": "Supermarket",
            "kind": "spend",
        },
        "meta": {"issuer_format": fmt_},
    }


def test_cat_conversation():
    c = fmt.cat_conversation(row(1))
    sys_, user, asst = c["messages"]
    assert sys_["content"] == prompts.categorize_system()
    assert user["content"] == prompts.render_categorize_user(row(1)["input"])
    assert asst["content"] == (
        '{"merchant_group":"Publix","category":"Groceries","subcategory":"Supermarket","kind":"spend"}'
    )
    assert "tools" not in c


def good_traj():
    return {
        "messages": [
            {"role": "user", "content": "how much on dining?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "1",
                        "type": "function",
                        "function": {"name": "search_transactions", "arguments": '{"category": "Dining"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "1", "content": {"rows": []}},
            {"role": "assistant", "content": "Nothing yet."},
        ]
    }


def test_agent_conversation_normalizes():
    c = fmt.agent_conversation(good_traj(), 3)
    assert c["id"] == "agent-000003" and c["source"] == "agent"
    assert c["messages"][0] == {"role": "system", "content": prompts.AGENT_SYSTEM}
    call = c["messages"][2]["tool_calls"][0]["function"]
    assert call == {"name": "search_transactions", "arguments": {"category": "Dining"}}
    assert c["messages"][2]["content"] == ""
    assert c["messages"][3] == {"role": "tool", "content": '{"rows": []}'}
    assert {t["function"]["name"] for t in c["tools"]} >= {"search_transactions"}


@pytest.mark.parametrize(
    "mutate",
    [
        lambda t: t["messages"].pop(),  # ends on a tool message
        lambda t: t["messages"][1]["tool_calls"][0]["function"].update(name="nope"),
        lambda t: t["messages"].__setitem__(0, {"role": "system", "content": "s"}) or t["messages"].pop(0),
        lambda t: t["messages"][-1].update(content="  "),
        lambda t: t["messages"][1]["tool_calls"][0]["function"].update(arguments="[1]"),
        lambda t: t["messages"].append({"role": "bogus", "content": "x"}),
    ],
)
def test_agent_conversation_rejects(mutate):
    t = good_traj()
    mutate(t)
    with pytest.raises(ValueError):
        fmt.agent_conversation(t)


def test_stratified_sample_deterministic_and_covers_strata():
    rows = [row(i, "Groceries") for i in range(50)] + [row(100 + i, "Dining", "truist") for i in range(3)]
    a = fmt.stratified_sample(rows, 10, seed=1)
    assert a == fmt.stratified_sample(list(reversed(rows)), 10, seed=1)
    assert len(a) == 10
    assert sum(r["target"]["category"] == "Dining" for r in a) == 3
    assert fmt.stratified_sample(rows, 10, seed=2) != a
    assert len(fmt.stratified_sample(rows, None)) == 53
    assert len(fmt.stratified_sample(rows, 999)) == 53


def test_build_sft_roundtrip(tmp_path):
    cat = tmp_path / "cat.jsonl"
    cat.write_text("\n".join(json.dumps(row(i)) for i in range(20)))
    bad = good_traj()
    bad["messages"].pop()
    ag = tmp_path / "ag.jsonl"
    ag.write_text(json.dumps(good_traj()) + "\n" + json.dumps(bad) + "\n")
    out = tmp_path / "sub" / "train.jsonl"
    res = fmt.build_sft(out, cat, 5, ag)
    assert res == {"out": str(out), "cat": 5, "agent": 1, "agent_skipped": 1, "agent_too_long": 0}
    recs = fmt.read_jsonl(out)
    assert sorted(r["source"] for r in recs) == ["agent"] + ["cat"] * 5
    assert fmt.read_jsonl(out) == recs
    only_cat = fmt.build_sft(tmp_path / "c.jsonl", cat=cat)
    assert only_cat["cat"] == 20 and only_cat["agent"] == 0
