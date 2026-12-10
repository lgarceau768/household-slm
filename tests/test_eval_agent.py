from hrc_slm.eval import agent

EXP = {"tool_calls": [{"name": "spend", "arguments": {"m": "2026-01"}}], "answer_value": 1000.0}


def test_tool_metrics():
    t = {"tool_calls": [{"name": "spend", "arguments": {"m": "2026-01"}}], "final_answer": ""}
    assert agent.tool_choice_acc(t, EXP) == 1.0 and agent.arg_exact(t, EXP) == 1.0
    t2 = {"tool_calls": [{"name": "spend", "arguments": {"m": "2026-02"}}]}
    assert agent.tool_choice_acc(t2, EXP) == 1.0 and agent.arg_exact(t2, EXP) == 0.0
    assert agent.tool_choice_acc({"tool_calls": []}, EXP) == 0.0
    assert agent.arg_exact({"tool_calls": []}, {"tool_calls": []}) == 1.0


def test_numeric_match():
    ok = lambda txt, v: agent.answer_numeric_match({"final_answer": txt}, {"answer_value": v})
    assert ok("You spent $1,005.00 on food", 1000.0)
    assert not ok("You spent $1,020.00", 1000.0)
    assert ok("about $12", 11.5)
    assert not ok("no numbers", 5)
    assert not ok("x", None)


def test_arg_exact_uses_subset_and_treats_id_lists_as_sets():
    exp = {
        "tool_calls": [
            {
                "name": "mark_reimbursable",
                "arguments": {"ids": ["a", "b"]},
                "arguments_subset": {"ids": ["a", "b"]},
            }
        ]
    }
    ok = {"tool_calls": [{"name": "mark_reimbursable", "arguments": {"ids": ["b", "a"]}}]}
    bad = {"tool_calls": [{"name": "mark_reimbursable", "arguments": {"ids": ["a"]}}]}
    assert agent.arg_exact(ok, exp) == 1.0
    assert agent.arg_exact(bad, exp) == 0.0
