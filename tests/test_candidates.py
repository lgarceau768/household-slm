"""Offline checks for the candidate models (docs/plans/candidates.md): Qwen3.5-9B training render and serving
profile, Qwen4-35B-A3B reference-arm serving profile and reasoning-effort kwargs.

The chat templates are the models' own, vendored in tests/fixtures/chat_templates (no Hub access in tests) and
rendered the way transformers' apply_chat_template does (sandboxed Jinja, trim_blocks/lstrip_blocks, tojson)."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import ClassVar

import jinja2
import pytest
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment

from hrc_slm.serve import sagemaker as sm
from hrc_slm.tools.schema import TOOLS_BY_NAME
from hrc_slm.train import format as fmt
from hrc_slm.train import train as T
from tests.test_serve import make

TEMPLATES = Path(__file__).parent / "fixtures" / "chat_templates"


class _Generation(Extension):
    """{% generation %} ... {% endgeneration %} (transformers' assistant-mask tag): render the body as is."""

    tags: ClassVar[set[str]] = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return jinja2.nodes.Scope(body).set_lineno(lineno)


def _raise(msg):
    raise jinja2.TemplateError(msg)


class JinjaTok:
    def __init__(self, name: str):
        env = ImmutableSandboxedEnvironment(
            trim_blocks=True, lstrip_blocks=True, extensions=[_Generation, jinja2.ext.loopcontrols]
        )
        env.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: (
            json.dumps(
                x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys
            )
        )
        env.globals["raise_exception"] = _raise
        self.template = env.from_string((TEMPLATES / name).read_text())

    def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False, **kw):
        assert tokenize is False
        return self.template.render(
            messages=messages, tools=tools, add_generation_prompt=add_generation_prompt, **kw
        )

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": text.split()}


def _call(name, args):
    return {"type": "function", "function": {"name": name, "arguments": args}}


# Invented household, merchant and ids: no real data.
TRAJ = {
    "task_id": "cand-1",
    "messages": [
        {"role": "user", "content": "How much did we spend at Blue Heron Coffee in May?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                _call(
                    "search_transactions",
                    {"merchant": "Blue Heron", "start": "2026-05-01", "end": "2026-05-31", "limit": 50},
                )
            ],
        },
        {"role": "tool", "content": '[{"id": "t1", "amount": -4.75}]'},
        {"role": "assistant", "content": "You spent $4.75 there in May."},
        {"role": "user", "content": "Yes: mark it reimbursable and set Dining to 450.5."},
        {
            "role": "assistant",
            "content": "Doing both now.",
            "tool_calls": [
                _call("mark_reimbursable", {"ids": ["t1"]}),
                _call("set_budget_target", {"item": "Dining", "target": 450.5}),
            ],
        },
        {"role": "tool", "content": '{"ok": true}'},
        {"role": "tool", "content": '{"ok": true}'},
        {"role": "assistant", "content": "Done: t1 is reimbursable and Dining is now $450.50."},
    ],
}

_XML_CALL = re.compile(r"<tool_call>\n<function=([^>]+)>\n(.*?)</function>\n</tool_call>", re.DOTALL)
_XML_PARAM = re.compile(r"<parameter=([^>]+)>\n(.*?)\n</parameter>\n", re.DOTALL)


def parse_xml_tool_calls(text: str) -> list[dict]:
    """What vLLM's qwen3_coder / qwen4 tool parsers do: XML blocks -> calls, values typed by the tool schema."""
    calls = []
    for name, body in _XML_CALL.findall(text):
        props = TOOLS_BY_NAME[name]["input_schema"]["properties"]
        args = {}
        for key, raw in _XML_PARAM.findall(body):
            typ = props[key]["type"]
            args[key] = {"number": float, "integer": int, "array": json.loads, "object": json.loads}.get(
                typ, str
            )(raw)
        calls.append({"name": name, "arguments": args})
    return calls


def _assistant_calls(msg):
    return [
        {"name": c["function"]["name"], "arguments": c["function"]["arguments"]} for c in msg["tool_calls"]
    ]


@pytest.fixture
def rec():
    return fmt.agent_conversation(TRAJ)


def test_qwen35_one_text_per_user_query_each_turn_trained_once(rec):
    tok, spec = JinjaTok("qwen3_5.jinja"), T.TEMPLATES["qwen3_5"]
    texts = T.render_turns(tok, rec, spec)
    assert len(texts) == 2  # two user queries
    msgs = rec["messages"]
    turns = [[2, 4], [6, 9]]  # assistant indices (system prompt inserted at 0)
    for text, idx in zip(texts, turns, strict=True):
        assert text.count(spec.response_part) == len(idx)  # earlier query's turns are plain history: masked
        for i in idx:
            assert msgs[i]["role"] == "assistant"
            prompt = tok.apply_chat_template(
                msgs[:i], tools=rec["tools"], add_generation_prompt=True, enable_thinking=False
            )
            assert prompt.endswith(spec.response_part) and text.startswith(prompt)
    assert "<|im_start|>user\n<tool_response>\n" in texts[0]  # tool results sit behind the instruction marker
    assert '"name": "search_transactions"' in texts[0]  # tool schemas rendered into the system turn
    # The Qwen3 per-turn mode on this template would train early turns again in later texts.
    per_turn = T.render_turns(tok, rec, T.TEMPLATES["qwen3"])
    assert sum(t.count(spec.response_part) for t in per_turn) > 4


def test_qwen35_tool_calls_round_trip_through_the_xml_format(rec):
    tok = JinjaTok("qwen3_5.jinja")
    texts = T.render_turns(tok, rec, T.TEMPLATES["qwen3_5"])
    msgs = rec["messages"]
    marker = T.TEMPLATES["qwen3_5"].response_part
    first = texts[0].split(marker)[1].split("<|im_end|>")[0]
    assert first.startswith("<tool_call>\n<function=search_transactions>")
    assert parse_xml_tool_calls(first) == _assistant_calls(msgs[2])
    second = texts[1].split(marker)[1].split("<|im_end|>")[0]
    assert second.startswith("Doing both now.\n\n<tool_call>")
    assert parse_xml_tool_calls(second) == _assistant_calls(msgs[6])


def test_qwen35_inference_prompt_is_the_trained_prefix():
    tok = JinjaTok("qwen3_5.jinja")
    p = tok.apply_chat_template(
        [{"role": "user", "content": "hi"}], add_generation_prompt=True, enable_thinking=False
    )
    assert p == "<|im_start|>user\nhi<|im_end|>\n" + T.QWEN_RESPONSE_PART


def test_shipped_qwen35_config():
    a = T.parse_args(["--config", "configs/qwen3.5-9b.yaml"], env={})
    assert a.model_name == "unsloth/Qwen3.5-9B" and a.template == "qwen3_5"
    assert a.load_in_4bit is False and a.load_in_16bit is True and a.max_seq_length == 16384
    with pytest.raises(SystemExit):
        T.parse_args(["--template", "nope"], env={})


def test_main_passes_16bit_and_template_markers(tmp_path, monkeypatch):
    from tests.test_train_train import install_fakes

    calls = []
    install_fakes(monkeypatch, calls)
    r = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]}
    for n in ("train", "dev"):
        (tmp_path / f"{n}.jsonl").write_text(json.dumps(r) + "\n")
    args = [
        "--config",
        "configs/qwen3.5-9b.yaml",
        "--model-dir",
        str(tmp_path / "m"),
        "--output-dir",
        str(tmp_path),
    ]
    args += ["--train-file", str(tmp_path / "train.jsonl"), "--dev-file", str(tmp_path / "dev.jsonl")]
    T.main(args)
    d = {c[0]: c for c in calls}
    assert d["load"][1]["load_in_16bit"] is True and d["load"][1]["load_in_4bit"] is False
    assert d["tro"][1:] == (T.QWEN_INSTRUCTION_PART, T.QWEN_RESPONSE_PART)


# ---------------------------------------------------------------- Qwen4 reference arm: reasoning effort

Q4_MSGS = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]


def test_qwen4_reasoning_kwargs_render_off_and_low():
    tok = JinjaTok("qwen4_compat.jinja")
    off = tok.apply_chat_template(Q4_MSGS, add_generation_prompt=True, **sm.reasoning_kwargs("off"))
    assert off.startswith("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n")
    assert off.endswith("<|im_start|>assistant\n<think></think>")
    low = tok.apply_chat_template(Q4_MSGS, add_generation_prompt=True, **sm.reasoning_kwargs("low"))
    assert "Reasoning effort is set to low." in low and low.endswith("<|im_start|>assistant\n<think>")
    assert sm.reasoning_kwargs(None) == {"enable_thinking": False}
    with pytest.raises(ValueError):
        sm.reasoning_kwargs("medium")


def test_qwen4_rejects_thinking_off_combined_with_an_effort():
    """Why the arm must replace the default kwargs, not merge into them."""
    tok = JinjaTok("qwen4_compat.jinja")
    with pytest.raises(jinja2.TemplateError, match="Conflicting"):
        tok.apply_chat_template(
            Q4_MSGS, add_generation_prompt=True, enable_thinking=False, reasoning_effort="low"
        )


def test_qwen4_renders_tool_turns_with_xml_calls(rec):
    tok = JinjaTok("qwen4_compat.jinja")
    text = tok.apply_chat_template(rec["messages"][:4], tools=rec["tools"], enable_thinking=False)
    assert "<|im_start|>tool\n" in text
    body = text.split("<|im_start|>assistant\n<think></think>")[1].split("<|im_end|>")[0]
    assert parse_xml_tool_calls(body) == _assistant_calls(rec["messages"][2])


# ---------------------------------------------------------------- serving profiles


def _cfg(tmp_path, **kw):
    base = {"endpoint": "ep", "model_s3": None, "role_arn": "arn:aws:iam::1:role/r", "region": "us-east-1"}
    return sm.DeployConfig(**{**base, "record_dir": tmp_path, **kw})


def test_default_profile_is_unchanged(tmp_path):
    c = _cfg(tmp_path, model_s3="s3://b/m")
    req = sm.model_request(c)
    assert req["PrimaryContainer"]["Environment"] == sm.CONTAINER_ENV
    assert req["PrimaryContainer"]["Image"] == sm.lmi_image_uri("us-east-1")
    assert c.instance_type == "ml.g5.2xlarge" and c.startup_timeout == 1800


def test_qwen35_profile(tmp_path):
    c = _cfg(tmp_path, model="qwen3.5-9b", model_s3="s3://b/m")
    pc = sm.model_request(c)["PrimaryContainer"]
    env = pc["Environment"]
    assert env["OPTION_TOOL_CALL_PARSER"] == "qwen3_coder" and env["OPTION_DTYPE"] == "bf16"
    assert not [k for k in env if "REASONING" in k]
    assert (
        pc["Image"] == sm.lmi_image_uri("us-east-1")
        and pc["ModelDataSource"]["S3DataSource"]["S3Uri"] == "s3://b/m/"
    )
    with pytest.raises(ValueError, match="model_s3"):
        sm.model_request(_cfg(tmp_path, model="qwen3.5-9b"))


def test_qwen4_profile_byo_image_hub_weights_pinned(tmp_path):
    with pytest.raises(ValueError, match="bring-your-own"):
        sm.model_request(_cfg(tmp_path, model="qwen4-35b-a3b"))
    c = _cfg(tmp_path, model="qwen4-35b-a3b", account="123456789012")
    pc = sm.model_request(c)["PrimaryContainer"]
    assert pc["Image"] == "123456789012.dkr.ecr.us-east-1.amazonaws.com/hrc-slm-vllm:qwen4"
    assert "ModelDataSource" not in pc
    env = pc["Environment"]
    assert env["SM_VLLM_MODEL"] == "Qwen/Qwen4-35B-A3B-FP8"
    revs = {env[k] for k in ("SM_VLLM_REVISION", "SM_VLLM_CODE_REVISION", "SM_VLLM_TOKENIZER_REVISION")}
    assert revs == {sm.QWEN4_FP8_REVISION} and env["SM_VLLM_TRUST_REMOTE_CODE"] == "true"
    assert env["SM_VLLM_TOOL_CALL_PARSER"] == env["SM_VLLM_REASONING_PARSER"] == "qwen4"
    assert env["SM_VLLM_MAX_MODEL_LEN"] == "16384"
    v = sm.endpoint_config_request(c)["ProductionVariants"][0]
    assert v["InstanceType"] == "ml.p5.4xlarge" and v["ContainerStartupHealthCheckTimeoutInSeconds"] == 3600
    explicit = _cfg(tmp_path, model="qwen4-35b-a3b", image="x.dkr.ecr.us-west-2.amazonaws.com/r:t")
    assert sm.model_request(explicit)["PrimaryContainer"]["Image"] == "x.dkr.ecr.us-west-2.amazonaws.com/r:t"


def test_deploy_qwen4_without_model_s3_records_profile(tmp_path):
    clients = make()
    rec = sm.deploy(clients, _cfg(tmp_path, model="qwen4-35b-a3b", account="123456789012"))
    assert rec["model_profile"] == "qwen4-35b-a3b" and rec["model_s3"] is None
    assert rec["instance"] == "ml.p5.4xlarge" and rec["image"].endswith("hrc-slm-vllm:qwen4")
    assert clients.s3.calls == []  # no S3 prefix check: the container pulls pinned weights from the Hub


def test_unknown_profile(tmp_path):
    with pytest.raises(ValueError, match="unknown model profile"):
        sm.model_request(_cfg(tmp_path, model="llama"))


# ---------------------------------------------------------------- Qwen3.5 loads as a VL processor


class FakeProcessor:
    """Like Qwen3VLProcessor: wraps the text tokenizer, carries the chat template, lacks tokenizer methods."""

    def __init__(self, tok):
        self.tokenizer = tok
        self.chat_template = "TEMPLATE"
        self.saved = []

    def save_pretrained(self, path):
        self.saved.append(path)


class BareTok:
    chat_template = None
    pad_token = None
    eos_token = "<|im_end|>"

    def __init__(self):
        self.saved = []

    def convert_tokens_to_ids(self, t):
        return 1

    def save_pretrained(self, path):
        self.saved.append(path)


def test_text_tokenizer_for_training_unwraps_processor():
    tok = BareTok()
    proc = FakeProcessor(tok)
    out = T.text_tokenizer_for_training(proc)
    assert out is tok and not hasattr(proc, "convert_tokens_to_ids")
    assert out.chat_template == "TEMPLATE" and out.pad_token == "<|im_end|>"
    plain = BareTok()
    plain.chat_template, plain.pad_token = "own", "<pad>"
    assert (
        T.text_tokenizer_for_training(plain) is plain
        and plain.chat_template == "own"
        and plain.pad_token == "<pad>"
    )


def test_main_with_processor_gives_trainer_the_text_tokenizer(tmp_path, monkeypatch):
    from tests.test_train_train import FakeTok, install_fakes

    calls = []
    install_fakes(monkeypatch, calls)
    unsloth = sys.modules["unsloth"]
    proc = FakeProcessor(FakeTok())
    real_load = unsloth.FastLanguageModel.from_pretrained

    def load(**kw):
        model, _ = real_load(**kw)
        return model, proc

    monkeypatch.setattr(unsloth.FastLanguageModel, "from_pretrained", staticmethod(load))
    r = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]}
    for n in ("train", "dev"):
        (tmp_path / f"{n}.jsonl").write_text(json.dumps(r) + "\n")
    args = [
        "--config",
        "configs/qwen3.5-9b.yaml",
        "--model-dir",
        str(tmp_path / "m"),
        "--output-dir",
        str(tmp_path),
    ]
    args += ["--train-file", str(tmp_path / "train.jsonl"), "--dev-file", str(tmp_path / "dev.jsonl")]
    T.main(args)
    d = {c[0]: c for c in calls}
    assert d["trainer"][1]["tokenizer"] is proc.tokenizer  # never the processor
    assert proc.tokenizer.saved == str(tmp_path / "m" / "adapter")
    assert proc.saved == [str(tmp_path / "m" / "adapter"), str(tmp_path / "m" / "merged")]
    assert d["save_merged"][1] == str(tmp_path / "m" / "merged")
