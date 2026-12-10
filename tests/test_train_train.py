# ruff: noqa: RUF012
import json
import sys
import types

import pytest

from hrc_slm.train import train as T


class FakeTok:
    def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False):
        return json.dumps({"m": messages, "t": bool(tools)})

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
    a = T.parse_args(["--config", "configs/qwen25-7b.yaml"], env={})
    assert a.model_name == "unsloth/Qwen2.5-7B-Instruct" and a.r == 16 and a.packing is False


def test_empty_channel(tmp_path):
    with pytest.raises(SystemExit):
        T.resolve_data_file(str(tmp_path))


def test_build_texts_drops_long():
    recs = [
        {"messages": [{"role": "user", "content": "a"}]},
        {"messages": [{"role": "user", "content": "b" * 500}]},
    ]
    rows, dropped = T.build_texts(FakeTok(), recs, 100)
    assert len(rows) == 1 and dropped == 1


def test_render_passes_tools():
    assert json.loads(T.render(FakeTok(), {"messages": [], "tools": [{"x": 1}]}))["t"] is True
    assert json.loads(T.render(FakeTok(), {"messages": []}))["t"] is False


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
            "--config", "configs/qwen25-7b.yaml",
        ]
    )  # fmt: skip
    d = {c[0]: c for c in calls}
    assert (
        d["load"][1]["load_in_4bit"] is True and d["load"][1]["model_name"] == "unsloth/Qwen2.5-7B-Instruct"
    )
    assert d["peft"][1]["r"] == 16 and "down_proj" in d["peft"][1]["target_modules"]
    cfg = d["trainer"][1]["args"]
    assert cfg["packing"] is False and cfg["load_best_model_at_end"] is True
    assert cfg["metric_for_best_model"] == "eval_loss" and cfg["lr_scheduler_type"] == "cosine"
    assert cfg["warmup_ratio"] == 0.03 and cfg["bf16"] is True
    assert d["tro"][1:] == ("<|im_start|>user\n", "<|im_start|>assistant\n")
    assert d["train"][1] is None
    assert d["save_merged"][2] == "merged_16bit" and d["save_merged"][1].endswith("model/merged")
    assert json.loads((tmp_path / "ckpt" / "metrics.json").read_text())["best_metric"] == 0.1


def test_main_resumes_checkpoint(tmp_path, monkeypatch):
    calls = []
    install_fakes(monkeypatch, calls)
    (tmp_path / "ckpt" / "checkpoint-10").mkdir(parents=True)
    rec = {"messages": [{"role": "user", "content": "hi"}]}
    f = tmp_path / "d.jsonl"
    f.write_text(json.dumps(rec) + "\n")
    T.main(["--train-file", str(f), "--dev-file", str(f), "--model-dir", str(tmp_path / "m"),
            "--output-dir", str(tmp_path / "ckpt")])  # fmt: skip
    assert ("train", True) in calls
