import json

import pytest

from hrc_slm.eval import arms
from hrc_slm.eval.arms import ClaudeArm, OpenAICompatArm, make_arm, to_anthropic_messages
from hrc_slm.pricing import cost_claude
from hrc_slm.spend import SpendCapExceeded, SpendGuard
from tests.test_bedrock_fakes import ScriptedAnthropic, block_text, block_tool, reply


def test_bedrock_client_built_with_region_and_profile(monkeypatch):
    seen = {}

    class Mantle:
        def __init__(self, **kw):
            seen.update(kw)

    import anthropic

    monkeypatch.setattr(anthropic, "AnthropicBedrock", Mantle)
    monkeypatch.delenv("AWS_REGION", raising=False)
    monkeypatch.delenv("AWS_DEFAULT_REGION", raising=False)
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    ClaudeArm("claude-sonnet-5-5")._get_client()
    assert seen == {"aws_region": "us-east-1", "aws_profile": None}
    monkeypatch.setenv("AWS_REGION", "us-west-2")
    monkeypatch.setenv("AWS_PROFILE", "envp")
    ClaudeArm("claude-sonnet-5-5")._get_client()
    assert seen == {"aws_region": "us-west-2", "aws_profile": "envp"}
    ClaudeArm("claude-sonnet-5-5", region="eu-west-1", profile="p")._get_client()
    assert seen == {"aws_region": "eu-west-1", "aws_profile": "p"}


def test_anthropic_provider_uses_plain_client(monkeypatch):
    import anthropic

    monkeypatch.setattr(anthropic, "Anthropic", lambda: "plain")
    arm = ClaudeArm("claude-haiku-5-5", provider="anthropic")
    assert arm._get_client() == "plain" and arm.api_model == "claude-haiku-5-5"
    with pytest.raises(ValueError):
        ClaudeArm("x", provider="nope")


def test_model_ids_and_complete_request():
    cl = ScriptedAnthropic([reply([block_text("hi")])])
    arm = make_arm("bedrock:claude-sonnet-5-5")
    arm._client = cl
    assert arm.name == "bedrock:claude-sonnet-5-5" and arm.api_model == "global.anthropic.claude-sonnet-5-5"
    c = arm.complete("sys", "user")
    req = cl.calls[0]
    assert req["model"] == "global.anthropic.claude-sonnet-5-5"
    assert "temperature" not in req and "tool_choice" not in req and "fallbacks" not in req
    assert c.text == "hi" and c.cost_usd == pytest.approx(cost_claude("claude-sonnet-5-5", c.usage))
    assert ClaudeArm("anthropic.claude-haiku-5-5").model == "claude-haiku-5-5"  # prefix accepted


def test_json_suffix_enforces_categorize_schema():
    cl = ScriptedAnthropic([reply([block_text('{"merchant_group": "X", "category": "Groceries"}')])])
    arm = make_arm("bedrock:claude-sonnet-5-5?json")
    arm._client = cl
    assert (
        arm.name == "bedrock:claude-sonnet-5-5+json" and arm.api_model == "global.anthropic.claude-sonnet-5-5"
    )
    arm.complete("sys", "user")
    fmt = cl.calls[0]["output_config"]["format"]
    assert fmt["type"] == "json_schema" and cl.calls[0]["output_config"]["effort"] == "low"
    schema = fmt["schema"]
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == {"merchant_group", "category", "subcategory", "kind"}
    assert "Groceries" in schema["properties"]["category"]["enum"]
    # plain spec sends no format
    cl2 = ScriptedAnthropic([reply([block_text("{}")])])
    plain = make_arm("bedrock:claude-sonnet-5-5")
    plain._client = cl2
    plain.complete("sys", "user")
    assert "format" not in cl2.calls[0]["output_config"]


def test_make_arm_specs():
    assert make_arm("claude:claude-haiku-5-5").provider == "bedrock"
    assert make_arm("anthropic:claude-haiku-5-5").provider == "anthropic"
    assert make_arm("bedrock:claude-haiku-5-5", region="r", profile="p").region == "r"
    assert isinstance(make_arm("openai-compat:http://x"), OpenAICompatArm)
    assert "Bedrock" in arms.BEDROCK_PRICE_NOTE


def test_guard_checked_before_and_recorded_after(tmp_path):
    g = SpendGuard(0.003, "baseline", tmp_path / "l.jsonl")
    cl = ScriptedAnthropic([reply([block_text("a")]), reply([block_text("b")])])
    arm = ClaudeArm("claude-haiku-5-5", client=cl, guard=g)
    arm.complete("s", "u")  # haiku: 1000 in + 100 out = 0.00015
    assert g.total() == pytest.approx(0.00015)
    g.record("m", {}, 1.0)
    with pytest.raises(SpendCapExceeded):
        arm.complete("s", "u")
    assert len(cl.calls) == 1  # refused before calling


def test_to_anthropic_messages_parallel_results_in_one_user_message():
    msgs = [
        {"role": "user", "content": "q"},
        {
            "role": "assistant",
            "content": "let me look",
            "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "get_budget", "arguments": {}}},
                {"id": "b", "type": "function", "function": {"name": "get_plan", "arguments": {}}},
            ],
        },
        {"role": "tool", "tool_call_id": "a", "name": "get_budget", "content": "{}"},
        {
            "role": "tool",
            "tool_call_id": "b",
            "name": "get_plan",
            "content": '{"error": "x"}',
            "is_error": True,
        },
        {"role": "assistant", "content": "done"},
    ]
    out = to_anthropic_messages(msgs)
    assert [m["role"] for m in out] == ["user", "assistant", "user", "assistant"]
    assert out[1]["content"][0] == {"type": "text", "text": "let me look"}
    assert out[1]["content"][1]["type"] == "tool_use" and out[1]["content"][1]["input"] == {}
    results = out[2]["content"]
    assert [r["tool_use_id"] for r in results] == ["a", "b"]
    assert "is_error" not in results[0] and results[1]["is_error"] is True
    assert out[3]["content"] == [{"type": "text", "text": "done"}]


def test_chat_parses_tool_use_and_stop_reasons():
    cl = ScriptedAnthropic(
        [
            reply(
                [
                    block_text("checking"),
                    block_tool("t1", "get_budget", {}),
                    block_tool("t2", "get_plan", {}),
                ],
                "tool_use",
            ),
            reply([block_text("no")], "refusal"),
            reply([block_text("cut")], "pause_turn"),
        ]
    )
    arm = ClaudeArm("claude-sonnet-5-5", client=cl)
    t = arm.chat("sys", [{"role": "user", "content": "q"}])
    assert [c["name"] for c in t.tool_calls] == ["get_budget", "get_plan"] and t.stop_reason == "tool_use"
    assert t.text == "checking" and t.cost_usd > 0
    req = cl.calls[0]
    assert [x["name"] for x in req["tools"]][:2] == [
        "get_report_card",
        "get_dashboard",
    ] and "route" not in req["tools"][0]
    assert req["system"] == "sys" and req["max_tokens"] == arm.agent_max_tokens
    assert arm.chat("s", [{"role": "user", "content": "q"}]).stop_reason == "refusal"
    assert arm.chat("s", [{"role": "user", "content": "q"}]).stop_reason == "other"


def _resp(msg, finish="stop", usage=None):
    return {
        "choices": [{"message": msg, "finish_reason": finish}],
        "usage": usage or {"prompt_tokens": 7, "completion_tokens": 3},
    }


def test_openai_chat_payload_and_tool_calls():
    sent = {}

    def post(url, payload, headers):
        sent.update(url=url, payload=payload)
        return _resp(
            {
                "content": None,
                "tool_calls": [{"id": "x1", "function": {"name": "get_plan", "arguments": "{}"}}],
            },
            "tool_calls",
        )

    arm = OpenAICompatArm("http://h/", http_post=post)
    msgs = [
        {"role": "user", "content": "q"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "p", "type": "function", "function": {"name": "get_budget", "arguments": {"a": 1}}}
            ],
        },
        {"role": "tool", "tool_call_id": "p", "name": "get_budget", "content": "{}", "is_error": True},
    ]
    t = arm.chat("sys", msgs)
    p = sent["payload"]
    assert sent["url"] == "http://h/v1/chat/completions"
    assert (p["temperature"], p["top_p"]) == (0.2, 0.9) and p["tools"][0]["type"] == "function"
    assert p["messages"][0] == {"role": "system", "content": "sys"}
    assert p["messages"][2]["tool_calls"][0]["function"]["arguments"] == json.dumps({"a": 1})
    assert p["messages"][3] == {"role": "tool", "tool_call_id": "p", "content": "{}"}
    assert t.tool_calls == [{"id": "x1", "name": "get_plan", "arguments": {}}] and t.stop_reason == "tool_use"
    assert t.usage == {"input_tokens": 7, "output_tokens": 3}


def test_openai_parsing_edge_cases():
    parse = arms.parse_openai_chat_response
    hermes = '<tool_call>\n{"name": "get_budget", "arguments": {}}\n</tool_call>\n<tool_call>{"name": "search_transactions", "arguments": {"merchant": "x"}}</tool_call>'
    t = parse(_resp({"content": "Looking. " + hermes}))
    assert [c["name"] for c in t.tool_calls] == ["get_budget", "search_transactions"]
    assert (
        t.tool_calls[1]["arguments"] == {"merchant": "x"}
        and t.text == "Looking."
        and t.stop_reason == "tool_use"
    )
    bad = parse(_resp({"content": "<tool_call>{oops</tool_call>"}))
    assert bad.tool_calls[0]["invalid"] and bad.stop_reason == "tool_use"
    badargs = parse(_resp({"tool_calls": [{"function": {"name": "get_plan", "arguments": "{nope"}}]}))
    assert badargs.tool_calls[0]["invalid"] and badargs.tool_calls[0]["arguments"] == {}
    listargs = parse(_resp({"tool_calls": [{"function": {"name": "get_plan", "arguments": "[1]"}}]}))
    assert listargs.tool_calls[0]["invalid"]
    final = parse(_resp({"content": "answer"}, "length"))
    assert final.stop_reason == "max_tokens" and final.text == "answer" and not final.tool_calls
    assert parse(_resp({"content": "x"}, "content_filter")).stop_reason == "refusal"
    obj = parse(_resp({"tool_calls": [{"function": {"name": "get_plan", "arguments": {"a": 1}}}]}))
    assert obj.tool_calls[0]["arguments"] == {"a": 1}
