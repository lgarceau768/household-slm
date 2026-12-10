# ruff: noqa: RUF012
import json
import sys
import types

import pytest

from hrc_slm.train import train as T


class FakeTok:
    """Renders like the Qwen3 chat template with enable_thinking=False (enough of it to test the contract)."""

    def apply_chat_template(
        self, messages, tools=None, tokenize=False, add_generation_prompt=False, enable_thinking=True
    ):
        assert enable_thinking is False  # training must render the way serving does
        out = "<|im_start|>tools\n" if tools else ""
        last = len(messages) - 1
        for i, m in enumerate(messages):
            if m["role"] == "assistant" and i == last:  # template: the last assistant turn carries the block
                out += "<|im_start|>assistant\n" + T.THINK_OFF + m["content"] + "<|im_end|>\n"
            else:
                out += f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
        if add_generation_prompt:
            out += "<|im_start|>assistant\n" + T.THINK_OFF
        return out

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(range(len(text)))}

    def save_pretrained(self, path):
        self.saved = path


def test_parse_args_precedence(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("r: 32\nepochs: 2\n")
    a = T.parse_args(["--config", str(cfg), "--epochs", "1", "--sagemaker_program", "x"], env={})
    assert (a.r, a.epochs, a.lora_alpha, a.max_seq_length) == (32, 1.0, 16, 4096)
    assert a.train_file == "data/sft/train.jsonl"


def test_parse_args_sagemaker_env(tmp_path):
    ch = tmp_path / "train"
    ch.mkdir()
    (ch / "train.jsonl").write_text("{}")
    env = {
        "SM_CHANNEL_TRAIN": str(ch),
        "SM_CHANNEL_DEV": str(ch),
        "SM_MODEL_DIR": "/m",
        "SM_OUTPUT_DATA_DIR": "/o",
    }
    a = T.parse_args(["--bf16", "true", "--load_in_4bit", "false"], env=env)
    assert a.train_file == str(ch / "train.jsonl") and a.model_dir == "/m" and a.metrics_dir == "/o"
    assert a.load_in_4bit is False and a.bf16 is True


def test_config_unknown_key(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("bogus: 1\n")
    with pytest.raises(SystemExit):
        T.parse_args(["--config", str(cfg)], env={})


def test_shipped_config_parses():
    a = T.parse_args(["--config", "configs/qwen3-8b.yaml"], env={})
    assert a.model_name == "unsloth/Qwen3-8B" and a.r == 16 and a.packing is False
    assert T.ARGS["model_name"][1] == "unsloth/Qwen3-8B"


def test_empty_channel(tmp_path):
    with pytest.raises(SystemExit):
        T.resolve_data_file(str(tmp_path))


def test_build_texts_drops_long():
    recs = [
        {"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "x"}]},
        {"messages": [{"role": "user", "content": "b" * 500}, {"role": "assistant", "content": "y"}]},
    ]
    rows, dropped = T.build_texts(FakeTok(), recs, 200)
    assert len(rows) == 1 and dropped == 1


def test_render_turns_one_text_per_assistant_turn_matching_the_inference_prompt():
    msgs = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [{"x": 1}]},
        {"role": "tool", "content": "r"},
        {"role": "assistant", "content": "answer"},
    ]
    tok = FakeTok()
    texts = T.render_turns(tok, {"messages": msgs})
    assert len(texts) == 2
    for i, text in zip((2, 4), texts, strict=True):
        prompt = tok.apply_chat_template(msgs[:i], add_generation_prompt=True, enable_thinking=False)
        assert text.startswith(prompt) and prompt.endswith(T.QWEN_RESPONSE_PART)
        assert text.count(T.QWEN_RESPONSE_PART) == 1  # only the target turn is trainable
    assert texts[0].count("<|im_start|>assistant\n") == 1 and texts[1].count("<|im_start|>assistant\n") == 2
    assert T.render_turns(tok, {"messages": msgs[:2]}) == []  # no assistant turn, nothing to train on


def test_render_turns_rejects_a_template_that_does_not_match_the_marker():
    class Bad(FakeTok):
        def apply_chat_template(self, messages, **kw):
            return "<|im_start|>assistant\nno think block"

    with pytest.raises(ValueError, match="response marker"):
        T.render_turns(Bad(), {"messages": [{"role": "assistant", "content": "x"}]})


def test_markers_include_the_empty_think_block():
    assert T.QWEN_RESPONSE_PART == "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    assert T.QWEN_INSTRUCTION_PART == "<|im_start|>user\n"
    from hrc_slm.prompts import CHAT_TEMPLATE_KWARGS

    assert CHAT_TEMPLATE_KWARGS == {"enable_thinking": False}


def install_fakes(monkeypatch, calls):
    class Model:
        def save_pretrained(self, p):
            calls.append(("save_adapter", p))

        def save_pretrained_merged(self, p, tok, save_method):
            calls.append(("save_merged", p, save_method))

    class FLM:
        @staticmethod
        def from_pretrained(**kw):
            calls.append(("load", kw))
            return Model(), FakeTok()

        @staticmethod
        def get_peft_model(model, **kw):
            calls.append(("peft", kw))
            return model

    class State:
        best_metric = 0.1
        log_history = [{"eval_loss": 0.1}]

    class Trainer:
        def __init__(self, **kw):
            calls.append(("trainer", kw))
            self.state = State()

        def train(self, resume_from_checkpoint=None):
            calls.append(("train", resume_from_checkpoint))

    def unsloth_import_marker():
        pass

    unsloth = types.ModuleType("unsloth")
    unsloth.FastLanguageModel = FLM
    unsloth.is_bfloat16_supported = lambda: True
    ct = types.ModuleType("unsloth.chat_templates")

    def tro(trainer, instruction_part, response_part):
        calls.append(("tro", instruction_part, response_part))
        return trainer

    ct.train_on_responses_only = tro
    trl = types.ModuleType("trl")
    trl.SFTTrainer = Trainer
    trl.SFTConfig = lambda **kw: kw
    ds = types.ModuleType("datasets")
    ds.Dataset = types.SimpleNamespace(from_list=lambda rows: rows)
    for name, mod in [("unsloth", unsloth), ("unsloth.chat_templates", ct), ("trl", trl), ("datasets", ds)]:
        monkeypatch.setitem(sys.modules, name, mod)


def test_main_wiring(tmp_path, monkeypatch):
    calls = []
    install_fakes(monkeypatch, calls)
    rec = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]}
    for n in ("train", "dev"):
        (tmp_path / f"{n}.jsonl").write_text(json.dumps(rec) + "\n")
    T.main(
        [
            "--train-file", str(tmp_path / "train.jsonl"),
            "--dev-file", str(tmp_path / "dev.jsonl"),
            "--model-dir", str(tmp_path / "model"),
            "--output-dir", str(tmp_path / "ckpt"),
            "--config", "configs/qwen3-8b.yaml",
        ]
    )  # fmt: skip
    d = {c[0]: c for c in calls}
    assert d["load"][1]["load_in_4bit"] is True and d["load"][1]["model_name"] == "unsloth/Qwen3-8B"
    assert d["peft"][1]["r"] == 16 and "down_proj" in d["peft"][1]["target_modules"]
    cfg = d["trainer"][1]["args"]
    assert cfg["packing"] is False and cfg["load_best_model_at_end"] is True
    assert cfg["metric_for_best_model"] == "eval_loss" and cfg["lr_scheduler_type"] == "cosine"
    assert cfg["warmup_ratio"] == 0.03 and cfg["bf16"] is True
    assert d["tro"][1:] == ("<|im_start|>user\n", "<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert d["train"][1] is None
    assert d["save_merged"][2] == "merged_16bit" and d["save_merged"][1].endswith("model/merged")
    assert json.loads((tmp_path / "ckpt" / "metrics.json").read_text())["best_metric"] == 0.1


def test_main_resumes_checkpoint(tmp_path, monkeypatch):
    calls = []
    install_fakes(monkeypatch, calls)
    (tmp_path / "ckpt" / "checkpoint-10").mkdir(parents=True)
    rec = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]}
    f = tmp_path / "d.jsonl"
    f.write_text(json.dumps(rec) + "\n")
    T.main(["--train-file", str(f), "--dev-file", str(f), "--model-dir", str(tmp_path / "m"),
            "--output-dir", str(tmp_path / "ckpt")])  # fmt: skip
    assert ("train", True) in calls
