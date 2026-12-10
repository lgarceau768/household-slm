"""Grader cases found in the first live Haiku run (2026-12-10): right answers worded differently."""

from hrc_slm.eval import agent as metrics
from hrc_slm.eval.agent_runner import _text_match
from hrc_slm.tools.questions import _call


def test_card_answer_matches_different_wording():
    assert _text_match("Pay the Capital One card ending in **1745** first.", "Capital One card ••1745")
    assert not _text_match("Pay the Chase card ending in 1745 first.", "Capital One card ••1745")


def test_spelled_out_counts_are_numbers():
    assert 1.0 in metrics.extract_numbers("Done. One existing transaction was updated.")


def test_lookups_have_no_required_arguments_but_writes_do():
    assert _call("search_transactions", {"start": "2026-04-01"})["arguments_subset"] == {}
    assert _call("set_budget_target", {"item": "Dining", "target": 300})["arguments_subset"] == {
        "item": "Dining",
        "target": 300,
    }
