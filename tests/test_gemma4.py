"""Offline checks for the Gemma-4-12B-it candidate (docs/plans/gemma4-run.md): training render with the model's own chat
template (vendored, tests/fixtures/chat_templates/gemma4.jinja), launcher config and serving profiles."""

from __future__ import annotations

import json
import re
import sys
import types
from pathlib import Path

import pytest
import yaml

from hrc_slm.prompts import CHAT_TEMPLATE_KWARGS
from hrc_slm.serve import sagemaker as sm
from hrc_slm.serve.client import tool_format_for
from hrc_slm.train import format as fmt
from hrc_slm.train import train as T
from tests.test_candidates import TRAJ, JinjaTok, _call
from tests.test_serve import make
from tests.test_train_train import install_fakes

ROOT = Path(__file__).resolve().parents[1]
SPEC = T.TEMPLATES["gemma4"]


class GemmaTok(JinjaTok):
    """The real template plus what transformers adds: bos_token (the template prints it), and a whitespace tokenizer."""

    def __init__(self):
        super().__init__("gemma4.jinja")

    def apply_chat_template(self, messages, **kw):
        return super().apply_chat_template(messages, bos_token="<bos>", **kw)

    def save_pretrained(self, path):
        self.saved = path


@pytest.fixture
def rec():
    return fmt.agent_conversation(TRAJ)


def serving_messages(msgs):
    """The shape the agent loop sends at inference: tool_call_id and name on tool results, call ids on the calls."""
    out, pending = [], []
    for i, m in enumerate(msgs):
        m = dict(m)
        if m["role"] == "assistant" and m.get("tool_calls"):
            m["content"] = ""
            m["tool_calls"] = [{"id": f"srv{i}{k}", **c} for k, c in enumerate(m["tool_calls"])]
            pending = [(c["id"], c["function"]["name"]) for c in m["tool_calls"]]
        elif m["role"] == "tool":
            m["tool_call_id"], m["name"] = pending.pop(0)
        out.append(m)
    return out


# ---------------------------------------------------------------- training render


def test_one_pair_per_assistant_turn_prompt_is_the_serving_prompt(rec):
    tok = GemmaTok()
    pairs = T.render_pairs(tok, rec, SPEC)
    msgs = serving_messages(rec["messages"])
    turns = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
    assert len(pairs) == len(turns) == 4
    kw = {"tools": rec["tools"], "tokenize": False, **CHAT_TEMPLATE_KWARGS}
    for i, (prompt, _) in zip(turns, pairs, strict=True):
        # byte for byte what vLLM renders for this turn: names and ids only differ in the call_ id, which is not printed
        assert prompt == tok.apply_chat_template(msgs[:i], add_generation_prompt=True, **kw)
        assert prompt.startswith("<bos><|turn>system\n") and "<|tool>declaration:" in prompt


def test_prompt_endings_and_completions(rec):
    pairs = T.render_pairs(GemmaTok(), rec, SPEC)
    ends = [p.endswith(T.GEMMA_RESPONSE_PART) for p, _ in pairs]
    assert ends == [True, False, True, False]  # first turn of a query / resuming after tool results
    assert pairs[1][0].endswith("<tool_response|>") and pairs[3][0].endswith("<tool_response|>")
    first = pairs[0][1]
    assert first.startswith("<|tool_call>call:search_transactions{") and first.endswith(
        "<tool_call|><|tool_response>"
    )
    assert 'merchant:<|"|>Blue Heron<|"|>' in first and "limit:50" in first
    assert pairs[1][1] == "You spent $4.75 there in May.<turn|>"  # the trailing newline is not trained
    two_calls = pairs[2][1]
    assert two_calls.count("<|tool_call>") == 2 and two_calls.endswith("<tool_call|><|tool_response>")
    assert "Doing both now" not in two_calls  # tool-call turns are silent: see _inference_shaped_messages
    assert pairs[3][1] == "Done: t1 is reimbursable and Dining is now $450.50.<turn|>"


def test_tool_results_carry_the_name_of_their_call_even_for_parallel_calls(rec):
    prompt = T.render_pairs(GemmaTok(), rec, SPEC)[3][0]
    results = re.findall(r"<\|tool_response>response:(\w+)\{", prompt)
    assert results == ["search_transactions", "mark_reimbursable", "set_budget_target"]
    assert "response:unknown" not in prompt


def test_the_empty_thought_block_is_only_in_the_generation_prompt(rec):
    for prompt, completion in T.render_pairs(GemmaTok(), rec, SPEC):
        assert prompt.count(T.GEMMA_EMPTY_THOUGHT) == (1 if prompt.endswith(T.GEMMA_EMPTY_THOUGHT) else 0)
        assert "<|channel>" not in completion


def test_a_template_that_does_not_match_is_rejected(rec):
    class Bad(GemmaTok):
        def apply_chat_template(self, messages, **kw):
            return "<|turn>model\nno thought block"

    with pytest.raises(ValueError, match="Gemma markers"):
        T.render_pairs(Bad(), rec, SPEC)


def test_build_texts_masks_the_prompt_and_drops_long_conversations(rec):
    tok = GemmaTok()
    rows, dropped = T.build_texts(tok, [rec], 10**9, whole_conversation=True, spec=SPEC)
    pairs = T.render_pairs(tok, rec, SPEC)
    assert dropped == 0 and len(rows) == 4
    for row, (prompt, completion) in zip(rows, pairs, strict=True):
        p, c = len(tok(prompt)["input_ids"]), len(tok(completion)["input_ids"])
        assert row["labels"][:p] == [-100] * p and row["labels"][p:] == row["input_ids"][p:]
        assert len(row["input_ids"]) == len(row["attention_mask"]) == p + c and c > 0
    shortest = min(len(r["input_ids"]) for r in rows)
    rows, dropped = T.build_texts(tok, [rec], shortest, whole_conversation=True, spec=SPEC)
    assert rows == [] and dropped == 4  # one over-long turn drops the whole conversation
    rows, dropped = T.build_texts(tok, [rec], shortest, whole_conversation=False, spec=SPEC)
    assert len(rows) + dropped == 4 and 0 < len(rows) < 4


def test_tool_call_round_trip_through_the_gemma_format(rec):
    """What vLLM's gemma4 parser reads back: call:NAME{key:value,...} with <|"|> string delimiters."""
    completion = T.render_pairs(GemmaTok(), rec, SPEC)[0][1]
    name, body = re.search(r"<\|tool_call>call:(\w+)(\{.*\})<tool_call\|>", completion).groups()
    assert name == "search_transactions"
    as_json = re.sub(r'(\w+):(?=<\|"\|>|\d)', r'"\1":', body).replace('<|"|>', '"')
    assert json.loads(as_json) == {
        "end": "2026-05-31",
        "limit": 50,
        "merchant": "Blue Heron",
        "start": "2026-05-01",
    }


def test_text_only_conversation_without_tools():
    tok = GemmaTok()
    r = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]}
    [(prompt, completion)] = T.render_pairs(tok, r, SPEC)
    assert prompt == "<bos><|turn>user\nhi<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
    assert completion == "yo<turn|>"
    assert T.render_pairs(tok, {"messages": r["messages"][:1]}, SPEC) == []


def test_no_assumption_is_left_for_a_parallel_call_without_ids():
    msgs = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [_call("a", {}), _call("b", {"x": 1})]},
        {"role": "tool", "content": "1"},
        {"role": "tool", "content": "2"},
    ]
    out = T._inference_shaped_messages(msgs)
    assert [m.get("name") for m in out if m["role"] == "tool"] == ["a", "b"]
    assert out[2]["tool_call_id"] == out[1]["tool_calls"][0]["id"] != out[1]["tool_calls"][1]["id"]
    assert "id" not in msgs[1]["tool_calls"][0]  # the input is not mutated


def test_check_bos_wants_exactly_one_leading_bos():
    tok = types.SimpleNamespace(bos_token_id=2)
    T.check_bos(tok, [{"input_ids": [2, 105, 7]}])
    for bad in ([105, 7], [2, 2, 7]):
        with pytest.raises(SystemExit, match="exactly one BOS"):
            T.check_bos(tok, [{"input_ids": bad}])
    T.check_bos(types.SimpleNamespace(), [{"input_ids": [9, 9]}])  # no bos_token_id: nothing to compare


# ---------------------------------------------------------------- launcher config


def test_shipped_gemma4_config_is_the_qwen35_recipe():
    cfg = yaml.safe_load((ROOT / "configs/gemma4-12b.yaml").read_text())
    ref = yaml.safe_load((ROOT / "configs/qwen3.5-9b.yaml").read_text())
    assert {k: v for k, v in cfg.items() if v != ref.get(k)} == {
        "model_name": "unsloth/gemma-4-12b-it",
        "template": "gemma4",
    }
    a = T.parse_args(["--config", "configs/gemma4-12b.yaml"], env={})
    assert a.template == "gemma4" and a.load_in_16bit is True and a.load_in_4bit is False
    assert (a.max_seq_length, a.batch_size, a.grad_accum, a.r) == (16384, 1, 16, 16)


def test_main_trains_completions_only_with_prelabelled_rows(tmp_path, monkeypatch):
    calls = []
    install_fakes(monkeypatch, calls)
    sys.modules["unsloth"].FastLanguageModel.from_pretrained = staticmethod(
        lambda **kw: (calls.append(("load", kw)) or types.SimpleNamespace(
            save_pretrained=lambda p: None, save_pretrained_merged=lambda p, t, save_method: None
        ), GemmaTok())
    )  # fmt: skip
    collator = types.ModuleType("transformers")
    collator.DataCollatorForSeq2Seq = lambda tok, padding: ("collator", padding)
    monkeypatch.setitem(sys.modules, "transformers", collator)
    r = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]}
    for n in ("train", "dev"):
        (tmp_path / f"{n}.jsonl").write_text(json.dumps(r) + "\n")
    T.main(
        ["--config", "configs/gemma4-12b.yaml", "--model-dir", str(tmp_path / "m"), "--output-dir", str(tmp_path),
         "--train-file", str(tmp_path / "train.jsonl"), "--dev-file", str(tmp_path / "dev.jsonl")]
    )  # fmt: skip
    d = {c[0]: c for c in calls}
    assert "tro" not in d  # no marker-based masking: the labels are already in the rows
    assert d["load"][1]["model_name"] == "unsloth/gemma-4-12b-it" and d["load"][1]["load_in_16bit"] is True
    t = d["trainer"][1]
    assert t["data_collator"] == ("collator", True)
    assert (
        t["args"]["dataset_kwargs"] == {"skip_prepare_dataset": True}
        and "dataset_text_field" not in t["args"]
    )
    assert set(t["train_dataset"][0]) == {"input_ids", "attention_mask", "labels"}


# ---------------------------------------------------------------- serving profiles


def _cfg(tmp_path, **kw):
    base = {
        "endpoint": "hrc-slm-tuned-gemma4",
        "role_arn": "r",
        "region": "us-west-2",
        "record_dir": tmp_path,
    }
    return sm.DeployConfig(**{**base, "model_s3": "s3://b/m/", **kw})


def test_gemma4_profile_on_the_aws_vllm_dlc_with_the_gemma4_tool_parser(tmp_path):
    c = _cfg(tmp_path, model="gemma4-12b")
    pc = sm.model_request(c)["PrimaryContainer"]
    env = pc["Environment"]
    assert pc["Image"] == f"763104351884.dkr.ecr.us-west-2.amazonaws.com/{sm.GEMMA4_DLC_REPO_TAG}"
    assert sm.GEMMA4_DLC_REPO_TAG.startswith("vllm:0.35.0") and "djl-inference" not in pc["Image"]
    assert env["SM_VLLM_TOOL_CALL_PARSER"] == "gemma4" and env["SM_VLLM_ENABLE_AUTO_TOOL_CHOICE"] == "true"
    assert env["SM_VLLM_MODEL"] == "/opt/ml/model" and env["SM_VLLM_DTYPE"] == "bfloat16"
    assert env["SM_VLLM_MAX_MODEL_LEN"] == "16384"
    assert not [k for k in env if "REASONING" in k or "CHAT_TEMPLATE" in k]  # the model dir's own template
    assert "SM_VLLM_QUANTIZATION" not in env
    assert pc["ModelDataSource"]["S3DataSource"]["S3Uri"] == "s3://b/m/"
    assert c.instance_type == "ml.g6e.xlarge" and c.startup_timeout == 2400
    with pytest.raises(ValueError, match="model_s3"):
        sm.model_request(_cfg(tmp_path, model="gemma4-12b", model_s3=None))
    assert sm.container_env(c) == dict(c.profile.environment)  # no per-instance override on the L40S


def test_gemma4_fp8_profile_fits_the_a10g(tmp_path):
    c = _cfg(tmp_path, model="gemma4-12b-fp8")
    env = sm.container_env(c)
    assert c.instance_type == "ml.g5.2xlarge"
    assert env["SM_VLLM_QUANTIZATION"] == "fp8" and env["SM_VLLM_ENFORCE_EAGER"] == "true"
    assert env["SM_VLLM_GPU_MEMORY_UTILIZATION"] == "0.95"
    assert {k: v for k, v in env.items() if k in sm.GEMMA4_ENV} == sm.GEMMA4_ENV


def test_gemma4_bring_your_own_image_fallback(tmp_path):
    uri = "123456789012.dkr.ecr.us-west-2.amazonaws.com/hrc-slm-vllm:gemma4"
    pc = sm.model_request(_cfg(tmp_path, model="gemma4-12b", image=uri))["PrimaryContainer"]
    assert pc["Image"] == uri and pc["Environment"]["SM_VLLM_TOOL_CALL_PARSER"] == "gemma4"
    dockerfile = (ROOT / "deploy/byo-vllm-gemma4/Dockerfile").read_text()
    assert re.search(r"^FROM vllm/vllm-openai@sha256:[0-9a-f]{64}$", dockerfile, re.MULTILINE)
    assert (ROOT / "deploy/byo-vllm-qwen4/sagemaker-entrypoint.sh").is_file()  # the shared build context


def test_gemma4_deploy_records_profile_and_runs_through_the_instance_pool(tmp_path):
    clients = make()
    c = _cfg(tmp_path, model="gemma4-12b", instance_pool=["ml.g6e.xlarge", "ml.g6e.2xlarge"])
    rec = sm.deploy(clients, c)
    assert rec["model_profile"] == "gemma4-12b" and rec["image"].endswith(sm.GEMMA4_DLC_REPO_TAG)


def test_gemma4_client_needs_no_xml_fallback():
    assert tool_format_for("gemma4-12b") == tool_format_for("gemma4-12b-fp8") == "hermes"


def test_run_plan_names_only_things_that_exist():
    plan = (ROOT / "docs/plans/gemma4-run.md").read_text()
    for path in re.findall(
        r"(?:configs|deploy|scripts)/[\w./-]+\.(?:yaml|sh|py)|deploy/byo-vllm-gemma4/Dockerfile", plan
    ):
        assert (ROOT / path).exists(), path
    for model in set(re.findall(r"--model (gemma4[\w-]*)", plan)):
        assert model in sm.PROFILES
    for data in set(re.findall(r"data/(?:synth|agent|private)/[\w.]+", plan)):
        assert data in {"data/synth/test.jsonl", "data/private/golden.jsonl", "data/agent/tasks_test.jsonl",
                        "data/agent/tasks_test_heldout.jsonl"}  # fmt: skip
