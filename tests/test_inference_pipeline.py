"""Inference pipeline: per-lane sampling, bounded retries, structured request logs, smoke check. All offline."""

from __future__ import annotations

import io
import json
import logging

import pytest

from hrc_slm.prompts import _taxonomy
from hrc_slm.serve import sampling
from hrc_slm.serve.arm import SageMakerArm
from hrc_slm.serve.client import InferenceError, SageMakerChatClient, is_retryable


class ClientError(Exception):
    """Shaped like botocore's ClientError (the client only reads .response)."""

    def __init__(self, code, status, original=None):
        super().__init__(code)
        self.response = {
            "Error": {"Code": code, "Message": "m"},
            "ResponseMetadata": {"HTTPStatusCode": status},
        }
        if original is not None:
            self.response["OriginalStatusCode"] = original


class ReadTimeoutError(Exception):
    pass


class EndpointConnectionError(Exception):
    pass


def reply(content, tool_calls=None, finish="stop"):
    msg = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return {
        "choices": [{"message": msg, "finish_reason": finish}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 5},
    }


class Scripted:
    """invoke_endpoint returns (or raises) the next scripted item."""

    def __init__(self, *items):
        self.items, self.bodies = list(items), []

    def invoke_endpoint(self, **kw):
        self.bodies.append(json.loads(kw["Body"]))
        item = self.items.pop(0)
        if isinstance(item, Exception):
            raise item
        return {"Body": io.BytesIO(json.dumps(item).encode())}


def client(rt):
    c = SageMakerChatClient("ep", "us-east-1", runtime=rt)
    c.sleeps = []
    c._sleep = c.sleeps.append
    return c


def test_lane_sampling_is_one_config():
    assert sampling.LANES == {"categorize": sampling.CATEGORIZE, "agent": sampling.AGENT}
    assert sampling.CATEGORIZE.request_fields() == {"temperature": 0.0, "max_tokens": 128}
    assert sampling.AGENT.request_fields() == {"temperature": 0.2, "max_tokens": 1024, "top_p": 0.9}
    assert sampling.lane_of(sampling.Sampling(0.0, 128)) == "categorize"
    assert sampling.lane_of(sampling.Sampling(0.0, 4096)) == "categorize"  # a raised bound keeps its lane
    assert sampling.lane_of(sampling.Sampling(0.7, 1024, 0.8)) == "custom"


def test_client_sends_lane_sampling():
    rt = Scripted(reply("a"), reply("b"))
    c = client(rt)
    c.chat([{"role": "user", "content": "q"}], **sampling.CATEGORIZE.kwargs())
    c.chat([{"role": "user", "content": "q"}])
    cat, agent = rt.bodies
    assert cat["temperature"] == 0.0 and cat["max_tokens"] == 128 and "top_p" not in cat
    assert agent["temperature"] == 0.2 and agent["top_p"] == 0.9 and agent["max_tokens"] == 1024
    assert cat["chat_template_kwargs"] == agent["chat_template_kwargs"] == {"enable_thinking": False}


def test_arm_uses_lanes():
    rt = Scripted(reply("{}"), reply("done"))
    arm = SageMakerArm("ep", client=client(rt))
    arm.complete("s", "u")
    arm.chat("s", [{"role": "user", "content": "q"}])
    assert rt.bodies[0]["max_tokens"] == 128 and "tools" not in rt.bodies[0]
    assert rt.bodies[1]["top_p"] == 0.9 and rt.bodies[1]["tools"]


def test_retries_throttling_then_succeeds():
    rt = Scripted(ClientError("ThrottlingException", 400), ClientError("InternalFailure", 500), reply("ok"))
    c = client(rt)
    out = c.chat([{"role": "user", "content": "q"}])
    assert out["attempts"] == 3 and out["latency_s"] >= 0 and len(c.sleeps) == 2
    assert c.sleeps[0] <= c.backoff_s and c.sleeps[1] <= 2 * c.backoff_s


def test_retries_are_bounded():
    rt = Scripted(*[ClientError("ThrottlingException", 400)] * 5)
    c = client(rt)
    with pytest.raises(InferenceError) as e:
        c.chat([])
    assert e.value.attempts == 3 and e.value.code == "ThrottlingException" and len(rt.items) == 2


@pytest.mark.parametrize(
    "exc",
    [
        ClientError("ModelError", 424, original=400),  # the model rejected the request
        ClientError("ModelError", 424, original=500),  # container failure: not retried blindly
        ClientError("ValidationError", 400),
        ReadTimeoutError("read timeout"),  # the request may still be running on the GPU
    ],
)
def test_no_retry_on_client_or_model_errors(exc):
    rt = Scripted(exc, reply("never"))
    c = client(rt)
    with pytest.raises(InferenceError) as e:
        c.chat([])
    assert e.value.attempts == 1 and c.sleeps == [] and len(rt.items) == 1


def test_retryable_classification():
    assert is_retryable(ClientError("ModelError", 424, original=503))
    assert is_retryable(ClientError("Whatever", 503))
    assert is_retryable(EndpointConnectionError("down"))
    assert not is_retryable(ValueError("bad json"))


def test_malformed_model_output_is_returned_not_retried():
    rt = Scripted(reply("not json at all"), reply("never"))
    out = client(rt).chat([], **sampling.CATEGORIZE.kwargs())
    assert out["choices"][0]["message"]["content"] == "not json at all" and out["attempts"] == 1


def test_request_log_has_metrics_and_no_text(caplog):
    secret_q, secret_a = "spent at SECRETMART 123.45", "You spent 999.99"
    rt = Scripted(reply(secret_a))
    with caplog.at_level(logging.INFO, logger="hrc_slm.serve.requests"):
        client(rt).chat([{"role": "user", "content": secret_q}], **sampling.CATEGORIZE.kwargs())
    (rec,) = caplog.records
    line = json.loads(rec.getMessage())
    assert line["lane"] == "categorize" and line["status"] == "ok" and line["attempts"] == 1
    assert line["prompt_tokens"] == 11 and line["completion_tokens"] == 5 and line["latency_s"] >= 0
    assert line["finish_reason"] == "stop" and line["max_tokens"] == 128
    assert "SECRETMART" not in rec.getMessage() and "999.99" not in rec.getMessage()


def test_error_and_context_logs(caplog):
    with caplog.at_level(logging.INFO, logger="hrc_slm.serve.requests"):
        with pytest.raises(InferenceError):
            client(Scripted(ClientError("ValidationError", 400))).chat([])
        big = [
            {
                "role": "user",
                "content": "x" * int(sampling.MAX_CONTEXT_TOKENS * sampling.GUARD_CHARS_PER_TOKEN),
            }
        ]
        with pytest.raises(sampling.ContextTooLong):
            client(Scripted()).chat(big)
    err, long_ = (json.loads(r.getMessage()) for r in caplog.records)
    assert err["status"] == "error" and err["error_code"] == "ValidationError" and err["http_status"] == 400
    assert long_["status"] == "context_too_long" and long_["attempts"] == 0
    assert "xxxx" not in caplog.text


def _good_category():
    return next(iter(_taxonomy()))


def _smoke_replies():
    cat = {
        "merchant_group": "Blue Heron Coffee",
        "category": _good_category(),
        "subcategory": "x",
        "kind": "spend",
    }
    call = {"id": "c1", "type": "function", "function": {"name": "get_budget", "arguments": "{}"}}
    return [
        reply(json.dumps(cat)),
        reply(None, [call], "tool_calls"),
        reply("Your groceries target is listed."),
    ]


def test_run_smoke_passes_on_a_healthy_pipeline():
    from hrc_slm.serve.__main__ import run_smoke

    rt = Scripted(*_smoke_replies())
    out = run_smoke(SageMakerArm("ep", client=client(rt)))
    assert out["ok"] and out["categorize"]["ok"] and out["agent"]["tools"] == ["get_budget"]
    assert out["agent"]["stop_reason"] == "end_turn" and out["agent"]["answer_chars"] > 0
    assert "answer" not in out["agent"]  # sizes only, never the answer text
    assert rt.bodies[0]["temperature"] == 0.0 and rt.bodies[1]["temperature"] == 0.2


def test_run_smoke_fails_on_empty_answer_and_endpoint_error():
    from hrc_slm.serve.__main__ import run_smoke

    replies = _smoke_replies()
    replies[2] = reply("")
    out = run_smoke(SageMakerArm("ep", client=client(Scripted(*replies))))
    assert out["categorize"]["ok"] and not out["agent"]["ok"] and not out["ok"]
    assert out["agent"]["stop_reason"] == "end_turn" and out["agent"]["answer_chars"] == 0
    out = run_smoke(SageMakerArm("ep", client=client(Scripted(*[ClientError("ValidationError", 400)] * 2))))
    assert not out["ok"] and "ValidationError" in out["categorize"]["error"] and "error" in out["agent"]


def test_cli_smoke_exit_code(monkeypatch, tmp_path, capsys):
    from hrc_slm.serve import __main__ as cli
    from hrc_slm.serve import arm as arm_mod
    from hrc_slm.serve import sagemaker as sm

    monkeypatch.setattr(sm, "RECORD_DIR", tmp_path)
    rt = Scripted(*_smoke_replies())

    def fake_arm(endpoint, instance, region, profile, ic, reasoning="off", model=None):
        assert (
            endpoint == "hrc-slm-x"
            and reasoning == "off"
            and instance == "ml.g5.2xlarge"
            and region == "us-west-2"
            and ic is None
        )
        return SageMakerArm(endpoint, instance, client=client(rt))

    monkeypatch.setattr(arm_mod, "SageMakerArm", fake_arm)
    assert cli.main(["smoke", "--endpoint", "hrc-slm-x", "--region", "us-west-2"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True


# ---- reasoning arms and model profiles (candidates: Qwen3.5-9B, Qwen4-35B-A3B)


def test_reasoning_arm_replaces_thinking_off_and_raises_max_tokens():
    from hrc_slm.serve.arm import make_sagemaker_arm
    from hrc_slm.serve.sagemaker import REASONING_MAX_TOKENS

    rt = Scripted(reply("{}"), reply("done"))
    arm = make_sagemaker_arm("sagemaker:q4?instance=ml.p5.4xlarge&reasoning=low")
    arm.client = client(rt)
    assert arm.name == "sagemaker:q4+reasoning-low" and arm.reasoning == "low"
    arm.complete("s", "u")
    arm.chat("s", [{"role": "user", "content": "q"}])
    for body in rt.bodies:
        assert body["chat_template_kwargs"] == {"reasoning_effort": "low"}  # replaced, never merged
        assert body["max_tokens"] == REASONING_MAX_TOKENS
    assert rt.bodies[0]["temperature"] == 0.0 and rt.bodies[1]["top_p"] == 0.9  # lane sampling unchanged


def test_default_arm_stays_thinking_off():
    from hrc_slm.serve.arm import make_sagemaker_arm

    rt = Scripted(reply("{}"))
    arm = make_sagemaker_arm("sagemaker:ep")
    arm.client = client(rt)
    arm.complete("s", "u")
    assert arm.name == "sagemaker:ep" and rt.bodies[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert rt.bodies[0]["max_tokens"] == 128
    with pytest.raises(ValueError):
        make_sagemaker_arm("sagemaker:ep?reasoning=medium")


def test_reasoning_logged_with_lane(caplog):
    with caplog.at_level(logging.INFO, logger="hrc_slm.serve.requests"):
        client(Scripted(reply("x"))).chat(
            [], max_tokens=4096, chat_template_kwargs={"reasoning_effort": "low"}
        )
    line = json.loads(caplog.records[0].getMessage())
    assert line["reasoning"] == "low" and line["lane"] == "agent" and line["max_tokens"] == 4096


class FakeSM:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        def f(**kw):
            self.calls.append((name, kw))
            raise AssertionError(f"no AWS call expected: {name}")

        return f


def test_cli_deploy_passes_model_image_account(monkeypatch):
    from hrc_slm.serve import __main__ as cli
    from hrc_slm.serve import sagemaker as sm

    seen = {}

    def fake_deploy(c, cfg, wait=True):
        seen["cfg"] = cfg
        return {"ok": True}

    monkeypatch.setattr(sm, "deploy", fake_deploy)
    argv = [
        "deploy",
        "--endpoint",
        "hrc-slm-qwen4-ref",
        "--model",
        "qwen4-35b-a3b",
        "--account",
        "123456789012",
    ]
    argv += [
        "--role-arn",
        "arn:aws:iam::123456789012:role/r",
        "--region",
        "us-east-1",
        "--max-instances",
        "1",
    ]
    assert cli.main(argv, clients=object()) == 0
    cfg = seen["cfg"]
    assert cfg.model == "qwen4-35b-a3b" and cfg.model_s3 is None and cfg.instance_type == "ml.p5.4xlarge"
    assert cfg.image_uri == "123456789012.dkr.ecr.us-east-1.amazonaws.com/hrc-slm-vllm:qwen4"

    argv = ["deploy", "--model", "qwen3.5-9b", "--model-s3", "s3://b/m/", "--image", "img:1"]
    argv += ["--role-arn", "r", "--region", "us-east-1"]
    assert cli.main(argv, clients=object()) == 0
    assert seen["cfg"].image_uri == "img:1" and seen["cfg"].instance_type == "ml.g5.2xlarge"


def test_cli_deploy_validation_errors_exit_2(monkeypatch, capsys):
    from hrc_slm.serve import __main__ as cli
    from hrc_slm.serve import sagemaker as sm

    monkeypatch.setattr(sm, "deploy", lambda *a, **k: pytest.fail("must not deploy"))
    base = ["--role-arn", "r", "--region", "us-east-1"]
    assert cli.main(["deploy", "--model", "qwen4-35b-a3b", *base], clients=object()) == 2  # no image/account
    assert cli.main(["deploy", "--model", "qwen3.5-9b", *base], clients=object()) == 2  # no model_s3
    assert "error:" in capsys.readouterr().err


def test_cli_smoke_model_and_reasoning(monkeypatch, tmp_path, capsys):
    from hrc_slm.serve import __main__ as cli
    from hrc_slm.serve import arm as arm_mod
    from hrc_slm.serve import sagemaker as sm

    monkeypatch.setattr(sm, "RECORD_DIR", tmp_path)
    seen = {}

    def fake_arm(endpoint, instance, region, profile, ic, reasoning="off", model=None):
        seen.update(instance=instance, reasoning=reasoning)
        return SageMakerArm(
            endpoint, instance, client=client(Scripted(*_smoke_replies())), reasoning=reasoning
        )

    monkeypatch.setattr(arm_mod, "SageMakerArm", fake_arm)
    argv = [
        "smoke",
        "--endpoint",
        "q4",
        "--model",
        "qwen4-35b-a3b",
        "--reasoning",
        "low",
        "--region",
        "us-east-1",
    ]
    assert cli.main(argv) == 0
    assert seen == {"instance": "ml.p5.4xlarge", "reasoning": "low"}
    (tmp_path / "q4.json").write_text(json.dumps({"instance": "ml.g6e.xlarge"}))
    assert cli.main(argv) == 0 and seen["instance"] == "ml.g6e.xlarge"
    capsys.readouterr()


# ---- XML tool-call text fallback (Qwen3.5 / Qwen4 profiles only)


def _xml_tools():
    from hrc_slm.tools.schema import to_openai_tools

    return to_openai_tools()


SEARCH_ARGS = {"start": "2026-04-01", "end": "2026-04-30", "category": "Groceries", "min_amount": 20.5}


def _rendered_call_text(template: str) -> str:
    """An assistant tool-call turn rendered by the model's own (vendored) chat template, as the model would emit it."""
    import re

    from tests.test_candidates import JinjaTok

    call = {"type": "function", "function": {"name": "search_transactions", "arguments": SEARCH_ARGS}}
    budget = {"type": "function", "function": {"name": "get_budget", "arguments": {}}}
    msgs = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "Checking.", "tool_calls": [call, budget]},
        {"role": "tool", "tool_call_id": "c1", "content": "{}"},
        {"role": "tool", "tool_call_id": "c2", "content": "{}"},
    ]
    text = JinjaTok(template).apply_chat_template(msgs, tools=_xml_tools(), enable_thinking=False)
    turn = text.split("<|im_start|>assistant\n")[-1].split("<|im_end|>")[0]
    return re.sub(r"^<think>\s*</think>\s*", "", turn)


@pytest.mark.parametrize("template", ["qwen3_5.jinja", "qwen4_compat.jinja"])
def test_xml_fallback_round_trips_the_templates_format(template):
    from hrc_slm.serve.client import normalize_response, parse_xml_tool_calls

    text = _rendered_call_text(template)
    assert "<function=search_transactions>" in text
    content, calls = parse_xml_tool_calls(text, _xml_tools())
    assert content == "Checking."
    assert [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in calls] == [
        ("search_transactions", SEARCH_ARGS),
        ("get_budget", {}),
    ]
    data = normalize_response(reply(text), "xml", _xml_tools())
    msg = data["choices"][0]
    assert msg["finish_reason"] == "tool_calls" and len(msg["message"]["tool_calls"]) == 2
    assert msg["message"]["content"] == "Checking."


GOOD = "<tool_call>\n<function=get_budget>\n</function>\n</tool_call>"


@pytest.mark.parametrize(
    "text",
    [
        "<tool_call>\n<function=get_budget>\n",  # truncated
        "<tool_call>\n<function=no_such_tool>\n</function>\n</tool_call>",
        "<tool_call>\n<function=search_transactions>\n<parameter=bogus>\nx\n</parameter>\n</function>\n</tool_call>",
        (
            "<tool_call>\n<function=search_transactions>\n<parameter=min_amount>\nabout 20\n</parameter>\n"
            "</function>\n</tool_call>"
        ),  # value does not fit the number type
        "<tool_call>\n<function=get_budget>\nstray text\n</function>\n</tool_call>",
        GOOD + "\nAnd then I will answer.",  # text after the calls
        GOOD + "\n<tool_call>\n<function=get_budget>",  # one good, one broken: nothing is taken
        '<tool_call>\n{"name": "get_budget", "arguments": {}}\n</tool_call>',  # hermes JSON is not this format
    ],
)
def test_xml_fallback_never_repairs(text):
    from hrc_slm.serve.client import normalize_response, parse_xml_tool_calls

    assert parse_xml_tool_calls(text, _xml_tools()) is None
    data = normalize_response(reply(text), "xml", _xml_tools())
    msg = data["choices"][0]["message"]
    assert msg["content"] == text and "tool_calls" not in msg  # left as a format leak for the grader


def test_xml_fallback_only_for_xml_profiles():
    from hrc_slm.serve.client import normalize_response, tool_format_for

    assert tool_format_for(None) == tool_format_for("qwen3-8b") == "hermes"
    assert tool_format_for("qwen3.5-9b") == tool_format_for("qwen4-35b-a3b") == "xml"
    xml = _rendered_call_text("qwen3_5.jinja")
    hermes_out = normalize_response(reply(xml), "hermes", _xml_tools())["choices"][0]["message"]
    assert hermes_out["content"] == xml and "tool_calls" not in hermes_out  # Qwen3-8B behaviour unchanged
    hermes = '<tool_call>\n{"name": "get_budget", "arguments": {}}\n</tool_call>'
    out = normalize_response(reply(hermes), "hermes")["choices"][0]["message"]
    assert out["tool_calls"][0]["function"]["name"] == "get_budget"


def test_arm_picks_tool_format_from_spec_or_deploy_record(monkeypatch, tmp_path):
    from hrc_slm.serve import sagemaker as sm
    from hrc_slm.serve.arm import make_sagemaker_arm

    monkeypatch.setattr(sm, "RECORD_DIR", tmp_path)
    assert make_sagemaker_arm("sagemaker:ep").client.tool_format == "hermes"
    assert make_sagemaker_arm("sagemaker:ep?model=qwen4-35b-a3b").client.tool_format == "xml"
    (tmp_path / "q35.json").write_text(json.dumps({"model_profile": "qwen3.5-9b"}))
    arm = make_sagemaker_arm("sagemaker:q35")
    assert arm.model == "qwen3.5-9b" and arm.client.tool_format == "xml"


def test_arm_chat_recovers_xml_calls_end_to_end():
    text = _rendered_call_text("qwen4_compat.jinja")
    c = SageMakerChatClient("ep", "us-east-1", runtime=Scripted(reply(text)), tool_format="xml")
    turn = SageMakerArm("ep", client=c, model="qwen4-35b-a3b").chat("s", [{"role": "user", "content": "q"}])
    assert [tc["name"] for tc in turn.tool_calls] == ["search_transactions", "get_budget"]
    assert turn.tool_calls[0]["arguments"] == SEARCH_ARGS and turn.stop_reason == "tool_use"
