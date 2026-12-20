"""Offline checks for the MiniCPM5 and small-model bake-off work (docs/plans/model-bakeoff.md, minicpm5-reference.md):
training render with the MiniCPM5 chat template (vendored, tests/fixtures/chat_templates), launcher configs, serving
profiles and the local MLX runner. No Hub, AWS or MLX access."""

from __future__ import annotations

import copy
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
from tests.test_candidates import TRAJ, JinjaTok
from tests.test_gemma4 import serving_messages
from tests.test_train_train import FakeTok, install_fakes

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/fixtures/chat_templates"
SPEC = T.TEMPLATES["minicpm5"]


class MiniTok(JinjaTok):
    def __init__(self, name="minicpm5.jinja"):
        super().__init__(name)

    def apply_chat_template(self, messages, **kw):
        return super().apply_chat_template(messages, bos_token="<|im_bos|>", **kw)


def one_query():
    return fmt.agent_conversation({**TRAJ, "messages": TRAJ["messages"][:4]})


def parse_calls(text: str) -> list[dict]:
    """What vLLM's minicpm5 tool parser does: <function name=..><param name=..>v</param></function> -> calls."""
    calls = []
    for name, body in re.findall(r'<function name="([^"]+)">(.*?)</function>', text, re.DOTALL):
        args = {k: json.loads(v) if v[:1] in "[{" or v.replace(".", "").isdigit() else v
                for k, v in re.findall(r'<param name="([^"]+)">(.*?)</param>', body, re.DOTALL)}  # fmt: skip
        calls.append({"name": name, "arguments": args})
    return calls


# ---------------------------------------------------------------- training render


def test_prompt_is_the_serving_prompt_and_each_turn_is_trained_once():
    rec, tok = one_query(), MiniTok()
    (text,) = T.render_turns(tok, rec, SPEC)
    msgs = rec["messages"]
    assert text.count(SPEC.response_part) == 2  # the tool-call turn and the answer
    for i in (i for i, m in enumerate(msgs) if m["role"] == "assistant"):
        prompt = tok.apply_chat_template(
            serving_messages(msgs)[:i], tools=rec["tools"], add_generation_prompt=True, **CHAT_TEMPLATE_KWARGS
        )
        assert prompt.endswith(SPEC.response_part)
        assert text.startswith(
            tok.apply_chat_template(
                msgs[:i], tools=rec["tools"], add_generation_prompt=True, **CHAT_TEMPLATE_KWARGS
            )
        )
    assert '"name": "search_transactions"' in text and "<|im_start|>user\n<tool_response>" in text


def test_xml_tool_calls_round_trip_with_json_arguments():
    one = one_query()
    (text,) = T.render_turns(MiniTok(), one, SPEC)
    first = text.split(SPEC.response_part)[1].split("<|im_end|>")[0]
    assert first.startswith('<function name="search_transactions">')
    sent = one["messages"][2]["tool_calls"][0]["function"]
    args = sent["arguments"]
    assert parse_calls(first) == [
        {
            "name": sent["name"],
            "arguments": args,
        }
    ]


def test_a_list_argument_is_json_in_the_bundled_template_but_a_python_repr_in_the_2b_one():
    rec = fmt.agent_conversation(
        {
            **TRAJ,
            "messages": [
                {"role": "user", "content": "mark t1"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"type": "function", "function": {"name": "mark_reimbursable", "arguments": {"ids": ["t1"]}}}
                ]},
                {"role": "tool", "content": '{"ok": true}'},
                {"role": "assistant", "content": "Done."},
            ],
        }
    )  # fmt: skip
    new = T.render_turns(MiniTok(), rec, SPEC)[0]
    old = T.render_turns(MiniTok("minicpm5_2b_shipped.jinja"), rec, SPEC)[0]
    assert '<param name="ids">["t1"]</param>' in new
    assert "<param name=\"ids\">['t1']</param>" in old  # why the 2B checkpoint's own template is not used


def test_a_second_user_query_is_refused_not_trained_twice():
    with pytest.raises(ValueError, match="chat template does not render"):
        T.render_turns(MiniTok(), fmt.agent_conversation(TRAJ), SPEC)


def test_bundled_template_is_the_vendored_15b_one():
    assert (ROOT / "hrc_slm/train/templates" / SPEC.chat_template_file).read_text() == (
        FIXTURES / "minicpm5.jinja"
    ).read_text()


def test_main_installs_the_bundled_template_before_rendering(tmp_path, monkeypatch):
    calls = []
    install_fakes(monkeypatch, calls)
    tok = FakeTok()
    monkeypatch.setattr(
        sys.modules["unsloth"].FastLanguageModel,
        "from_pretrained",
        staticmethod(lambda **kw: (calls.append(("load", kw)) or types.SimpleNamespace(
            save_pretrained=lambda p: None, save_pretrained_merged=lambda p, t, save_method: None
        ), tok)),
    )  # fmt: skip
    r = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]}
    for n in ("train", "dev"):
        (tmp_path / f"{n}.jsonl").write_text(json.dumps(r) + "\n")
    T.main(["--config", "configs/minicpm5-2b.yaml", "--model-dir", str(tmp_path / "m"), "--output-dir", str(tmp_path),
            "--train-file", str(tmp_path / "train.jsonl"), "--dev-file", str(tmp_path / "dev.jsonl")])  # fmt: skip
    assert tok.chat_template == (FIXTURES / "minicpm5.jinja").read_text()
    assert {c[0]: c for c in calls}["tro"][1:] == (T.QWEN_INSTRUCTION_PART, T.QWEN_RESPONSE_PART)


# ---------------------------------------------------------------- configs


def _diff(name):
    cfg = yaml.safe_load((ROOT / "configs" / name).read_text())
    ref = yaml.safe_load((ROOT / "configs/qwen3.5-9b.yaml").read_text())
    return {k: v for k, v in cfg.items() if v != ref.get(k)}, T.parse_args(
        ["--config", f"configs/{name}"], env={}
    )


def test_qwen35_4b_is_the_9b_recipe_with_a_smaller_model():
    diff, a = _diff("qwen3.5-4b.yaml")
    assert diff == {"model_name": "unsloth/Qwen3.5-4B"} and a.template == "qwen3_5"


def test_minicpm5_2b_is_the_9b_recipe_with_its_own_model_and_template():
    diff, a = _diff("minicpm5-2b.yaml")
    assert diff == {"model_name": "openbmb/MiniCPM5-2B", "template": "minicpm5"}
    assert (a.load_in_16bit, a.max_seq_length, a.r) == (True, 16384, 16)


# ---------------------------------------------------------------- serving profiles


def _cfg(tmp_path, **kw):
    base = {"endpoint": "hrc-slm-minicpm5", "role_arn": "r", "region": "us-west-2", "record_dir": tmp_path}
    return sm.DeployConfig(**{**base, "model_s3": None, **kw})


def test_reference_profile_pulls_a_pinned_revision_on_the_vllm_035_dlc(tmp_path):
    c = _cfg(tmp_path, model="minicpm5-15b-a2.5b")
    pc = sm.model_request(c)["PrimaryContainer"]
    env = pc["Environment"]
    assert pc["Image"].endswith(sm.GEMMA4_DLC_REPO_TAG) and sm.MINICPM5_DLC_REPO_TAG.startswith("vllm:0.35.0")
    assert "ModelDataSource" not in pc  # weights come from the Hub, no model_s3 needed
    assert env["SM_VLLM_MODEL"] == "openbmb/MiniCPM5-15B-A2.5B" and re.fullmatch(
        r"[0-9a-f]{40}", env["SM_VLLM_REVISION"]
    )
    assert env["SM_VLLM_TOKENIZER_REVISION"] == env["SM_VLLM_REVISION"]
    assert env["SM_VLLM_TOOL_CALL_PARSER"] == "minicpm5" and env["SM_VLLM_ENABLE_AUTO_TOOL_CHOICE"] == "true"
    assert "SM_VLLM_TRUST_REMOTE_CODE" not in env and "SM_VLLM_QUANTIZATION" not in env
    assert c.instance_type == "ml.g6e.xlarge" and c.startup_timeout == 3000


def test_reference_fp8_profile_fits_the_a10g(tmp_path):
    c = _cfg(tmp_path, model="minicpm5-15b-a2.5b-fp8")
    env = sm.container_env(c)
    assert (
        c.instance_type == "ml.g5.2xlarge"
        and "ModelDataSource" not in sm.model_request(c)["PrimaryContainer"]
    )
    assert env["SM_VLLM_QUANTIZATION"] == "fp8" and env["SM_VLLM_ENFORCE_EAGER"] == "true"
    assert {k: v for k, v in env.items() if k in sm.MINICPM5_REF_ENV} == sm.MINICPM5_REF_ENV


def test_tuned_2b_profile_serves_a_merged_model_from_s3(tmp_path):
    c = _cfg(tmp_path, model="minicpm5-2b", model_s3="s3://b/m/")
    pc = sm.model_request(c)["PrimaryContainer"]
    assert pc["ModelDataSource"]["S3DataSource"]["S3Uri"] == "s3://b/m/"
    assert pc["Environment"]["SM_VLLM_MODEL"] == "/opt/ml/model" and c.instance_type == "ml.g5.2xlarge"
    with pytest.raises(ValueError, match="model_s3"):
        sm.model_request(_cfg(tmp_path, model="minicpm5-2b"))


def test_minicpm5_calls_come_back_parsed_by_vllm_so_no_text_fallback():
    for p in ("minicpm5-15b-a2.5b", "minicpm5-15b-a2.5b-fp8", "minicpm5-2b"):
        assert (
            tool_format_for(p) == "hermes"
        )  # the client's XML fallback is Qwen-shaped; vLLM's parser does the work


# ---------------------------------------------------------------- local MLX runner


def _runner():
    import importlib.util

    spec = importlib.util.spec_from_file_location("mlx_bakeoff", ROOT / "scripts/mlx_bakeoff.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["mlx_bakeoff"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_runner_skips_a_model_over_the_size_limit_or_of_unknown_size():
    r = _runner()
    sizes = {"mlx-community/Qwen3.5-4B-MLX-4bit": 3.0, "mlx-community/MiniCPM5-2B-mlx-4Bit": 5.5}
    rows = {x["model"]: x for x in r.plan(None, 5.0, sizes.get)}
    assert rows["qwen3.5-4b"]["run"] and not rows["minicpm5-2b"]["run"] and not rows["lfm3-1.7b"]["run"]
    assert "over the 5 GB limit" in rows["minicpm5-2b"]["why"] and rows["lfm3-1.7b"]["why"] == "size unknown"
    assert [x["model"] for x in r.plan(["lfm3-1.7b"], 5.0, lambda _: 1.0)] == ["lfm3-1.7b"]


def test_hub_size_sums_blobs_and_refuses_partial_answers():
    r = _runner()
    ok = json.dumps({"siblings": [{"size": 2_000_000_000}, {"size": 1_000_000_000}]}).encode()
    urls = []
    assert r.hub_size_gb("x/y", lambda u: urls.append(u) or ok) == 3.0 and "blobs=true" in urls[0]
    assert r.hub_size_gb("x/y", lambda u: json.dumps({"siblings": [{"rfilename": "a"}]}).encode()) is None
    assert r.hub_size_gb("x/y", lambda u: b"not json") is None


def test_runner_commands_use_the_dev_set_the_openai_arm_and_no_paid_flags():
    r = _runner()
    ev = r.eval_cmd("qwen3.5-4b", 8765, r.TASKS, 3, "v3")
    assert (
        "openai-compat:http://127.0.0.1:8765" in ev
        and ev[ev.index("--tasks") + 1] == "data/agent/tasks_dev_v3.jsonl"
    )
    assert (
        ev[-2:] == ["--limit", "3"]
        and "tasks_test" not in " ".join(ev)
        and "tasks_probes_v3_locked" not in " ".join(ev)
    )
    assert r.server_cmd("a/b")[:4] == ["uvx", "--from", "mlx-lm", "mlx_lm.server"]
    assert copy.deepcopy(r.CANDIDATES).keys() == {"qwen3.5-4b", "minicpm5-2b", "lfm3-1.7b", "nanbeige4.3-3b"}


@pytest.mark.skipif(
    not (ROOT / "data/agent/tasks_dev_v3.jsonl").exists(),
    reason="data/ is gitignored; rebuild the agent tasks first",
)
def test_runner_dev_task_file_exists():
    assert (ROOT / _runner().TASKS).exists()


def test_plans_name_only_things_that_exist():
    for doc in ("model-bakeoff.md", "minicpm5-reference.md"):
        plan = (ROOT / "docs/plans" / doc).read_text()
        for path in re.findall(
            r"(?:configs|scripts|deploy)/[\w./-]+\.(?:yaml|sh|py)|hrc_slm/train/templates/[\w.]+", plan
        ):
            assert (ROOT / path).exists(), path
        for model in set(re.findall(r"--model (minicpm5[\w.-]*)", plan)):
            assert model in sm.PROFILES, model
