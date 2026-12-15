"""Unsloth QLoRA training entrypoint (local CUDA box or SageMaker training job).

Heavy imports (unsloth, trl, datasets) happen inside main(), unsloth first so its patches apply.
SageMaker env: SM_CHANNEL_TRAIN, SM_CHANNEL_DEV, SM_MODEL_DIR, SM_OUTPUT_DATA_DIR; hyperparameters arrive as argv.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path

import yaml

from hrc_slm.prompts import CHAT_TEMPLATE_KWARGS

# Qwen3 with enable_thinking=False: the generation prompt (what vLLM renders at inference) already ends with an
# empty think block, so the model answers right after it. The response marker includes that block: the trained
# span starts after it, and assistant turns rendered as plain history (no block) are never trained.
THINK_OFF = "<think>\n\n</think>\n\n"
QWEN_INSTRUCTION_PART = (
    "<|im_start|>user\n"  # also matches tool results (the Qwen3 template wraps them in a user turn)
)
QWEN_RESPONSE_PART = "<|im_start|>assistant\n" + THINK_OFF
CHECKPOINT_DIR = "/opt/ml/checkpoints"  # SageMaker spot checkpoint sync dir

# Gemma 4 (google/gemma-4-12B-it) with enable_thinking=False. A user query is ONE model turn: tool calls and tool
# results sit inside it, rendered `<|tool_call>call:NAME{k:v}<tool_call|><|tool_response>response:NAME{..}<tool_response|>`.
# The generation prompt starts the turn with an empty thought block, but the template omits that block when it
# re-renders the same turn as history, so a prompt ends in one of two ways and a whole-conversation render never
# contains the prompt of its first assistant turn:
#   first turn of the query:  ...<|turn>model\n<|channel>thought\n<channel|>            (generation prompt)
#   after a tool result:      ...<tool_response|>                                        (nothing is added)
# A model turn stops on <turn|> (final answer) or on <|tool_response> (after its calls); both are EOS ids in the
# checkpoint's generation_config (1, 106, 50), so vLLM stops there and the client supplies the tool result.
GEMMA_EMPTY_THOUGHT = "<|channel>thought\n<channel|>"
GEMMA_RESPONSE_PART = "<|turn>model\n" + GEMMA_EMPTY_THOUGHT
GEMMA_RESUME_PART = "<tool_response|>"
GEMMA_STOPS = ("<turn|>", "<|tool_response>")


@dataclass(frozen=True)
class TemplateSpec:
    """How one model family's chat template is rendered into training texts (config key `template`).

    per_query=False (Qwen3): one text per assistant turn. The Qwen3 template drops the think block from earlier
    assistant turns, so only the last turn of a text carries the response marker.
    per_query=True (Qwen3.5): one text per user query, covering every assistant turn that answers it. The Qwen3.5
    template renders every assistant turn after the last user query with the (empty) think block, exactly as vLLM
    renders that history at inference, so each of those turns carries the marker and is trained once; turns
    answering earlier queries render as plain history and stay masked.
    """

    response_part: str
    instruction_part: str
    per_query: bool
    # Gemma 4: one (prompt, completion) pair per assistant turn, loss on the completion tokens only (see GEMMA4). The
    # response/instruction markers cannot select the trained spans there (two different prompt endings, below), so
    # train_on_responses_only is not used and the rows arrive tokenized with their labels.
    completion_only: bool = False
    empty_think: str = ""  # completion_only: what the generation prompt adds that history renders omit
    resume_part: str = ""  # completion_only: how a prompt ends when it resumes after a tool result
    stops: tuple[str, ...] = ()  # completion_only: how a rendered completion must end
    # Chat template (file under hrc_slm/train/templates) that replaces the checkpoint's own before rendering and is saved
    # with the model, for a checkpoint whose shipped template renders the training data wrongly (MiniCPM5-2B).
    chat_template_file: str = ""


TEMPLATES: dict[str, TemplateSpec] = {
    "qwen3": TemplateSpec(QWEN_RESPONSE_PART, QWEN_INSTRUCTION_PART, per_query=False),
    # Same markers: the Qwen3.5 generation prompt with enable_thinking=False also ends with the empty think block,
    # and tool results are also wrapped in a user turn (<tool_response>). Tool calls are XML in the template
    # (<function=..><parameter=..>), rendered from the same OpenAI-style tool_calls in the SFT files.
    "qwen3_5": TemplateSpec(QWEN_RESPONSE_PART, QWEN_INSTRUCTION_PART, per_query=True),
    # Training text per assistant turn = the exact inference prompt (generation prompt included) + the turn's own
    # completion, tokenized separately so only the completion is labelled. Tool results and every earlier turn are
    # context only. The shared prefix is re-read once per turn (about 1.4x the rows of the per-query Qwen3.5 render).
    # MiniCPM5 (docs/plans/model-bakeoff.md): ChatML, XML calls `<function name=..><param name=..>`, and a generation prompt
    # with enable_thinking=False that ends in the same empty think block as Qwen3.5, so the same markers apply. Unlike
    # Qwen3.5 the template puts an empty think block on EVERY assistant turn of history, which is harmless here because
    # every SFT record is one user query (a second query would train the first one's turns twice; the count check in
    # render_turns raises). The 2B checkpoint ships an older template that prints a list argument as a Python repr
    # (ids=['t1']) where vLLM's parser and the newer 15B template use JSON, so the newer one is bundled.
    "minicpm5": TemplateSpec(
        QWEN_RESPONSE_PART, QWEN_INSTRUCTION_PART, per_query=True, chat_template_file="minicpm5.jinja"
    ),
    "gemma4": TemplateSpec(
        GEMMA_RESPONSE_PART,
        "<|turn>user\n",
        per_query=False,
        completion_only=True,
        empty_think=GEMMA_EMPTY_THOUGHT,
        resume_part=GEMMA_RESUME_PART,
        stops=GEMMA_STOPS,
    ),
}


def _bool(v: str | bool) -> bool:
    return v if isinstance(v, bool) else str(v).lower() in ("1", "true", "yes")


# name -> (type, default); config yaml overrides defaults, argv overrides yaml.
ARGS: dict[str, tuple[type | None, object]] = {
    "model_name": (str, "unsloth/Qwen3-8B"),
    "template": (str, "qwen3"),  # key of TEMPLATES
    "max_seq_length": (int, 4096),
    "load_in_4bit": (_bool, True),
    "load_in_16bit": (
        _bool,
        False,
    ),  # bf16 LoRA (Qwen3.5: Unsloth advises against QLoRA); passed only when true
    "r": (int, 16),
    "lora_alpha": (int, 16),
    "lora_dropout": (float, 0.0),
    "learning_rate": (float, 2e-4),
    "lr_scheduler_type": (str, "cosine"),
    "warmup_ratio": (float, 0.03),
    "epochs": (float, 1),
    "batch_size": (int, 2),
    "grad_accum": (int, 8),
    "eval_steps": (int, 200),
    "seed": (int, 3407),
    "bf16": (_bool, True),
    "packing": (_bool, False),
    "max_steps": (int, -1),
    # v2: if any turn of a conversation is over max_seq_length, drop the whole conversation instead of training
    # its early tool-call turns without the final answer (the v1 top_merchant damage, docs/dataset-audit.md).
    "drop_overlong_conversations": (_bool, False),
}


def parse_args(argv: list[str] | None = None, env: dict | None = None) -> argparse.Namespace:
    env = os.environ if env is None else env
    ap = argparse.ArgumentParser(prog="hrc_slm.train.train")
    ap.add_argument("--config", help="YAML with defaults, e.g. configs/qwen3-8b.yaml")
    ap.add_argument("--train-file", "--train_file", dest="train_file")
    ap.add_argument("--dev-file", "--dev_file", dest="dev_file")
    ap.add_argument("--model-dir", "--model_dir", dest="model_dir")
    ap.add_argument("--output-dir", "--output_dir", dest="output_dir")
    for name, (typ, default) in ARGS.items():
        flag = "--" + name
        ap.add_argument(flag, flag.replace("_", "-"), dest=name, type=typ, default=default)
    # parse_known_args: SageMaker adds sagemaker_* hyperparameters we do not use.
    pre, _ = ap.parse_known_args(argv)
    if pre.config:
        with open(pre.config, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        unknown = set(cfg) - set(ARGS)
        if unknown:
            raise SystemExit(f"unknown keys in {pre.config}: {sorted(unknown)}")
        ap.set_defaults(**cfg)
    a, _ = ap.parse_known_args(argv)
    a.train_file = a.train_file or env.get("SM_CHANNEL_TRAIN") or "data/sft/train.jsonl"
    a.dev_file = a.dev_file or env.get("SM_CHANNEL_DEV") or "data/sft/dev.jsonl"
    a.model_dir = a.model_dir or env.get("SM_MODEL_DIR") or "outputs/model"
    if not a.output_dir:
        a.output_dir = CHECKPOINT_DIR if Path(CHECKPOINT_DIR).is_dir() else "outputs/checkpoints"
    a.metrics_dir = env.get("SM_OUTPUT_DATA_DIR") or a.output_dir
    if a.template not in TEMPLATES:
        raise SystemExit(f"unknown template {a.template!r}; expected one of {sorted(TEMPLATES)}")
    a.train_file = resolve_data_file(a.train_file)
    a.dev_file = resolve_data_file(a.dev_file)
    return a


def resolve_data_file(path: str) -> str:
    """A SageMaker channel is a directory; use the jsonl inside it."""
    p = Path(path)
    if p.is_dir():
        files = sorted(p.glob("*.jsonl"))
        if not files:
            raise SystemExit(f"no .jsonl file in {p}")
        return str(files[0])
    return path


def load_records(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _text_tokenizer(tokenizer):
    """Unsloth can return a multimodal processor for Qwen3.5 (a VLM checkpoint); its text tokenizer renders and counts."""
    return getattr(tokenizer, "tokenizer", tokenizer)


def text_tokenizer_for_training(loaded):
    """The text tokenizer every trainer API needs, from what the loader returned (tokenizer or VL processor).

    Qwen3.5 loads as a VLM, so Unsloth returns a Qwen3VLProcessor, which lacks tokenizer methods such as
    convert_tokens_to_ids (used by train_on_responses_only and SFTTrainer). Training is text-only, so the trainer gets
    processor.tokenizer; the chat template is copied over if only the processor carries it, and a missing pad token
    falls back to EOS. The processor itself is still saved next to the weights (save_artifacts).
    """
    tok = _text_tokenizer(loaded)
    if (
        tok is not loaded
        and not getattr(tok, "chat_template", None)
        and getattr(loaded, "chat_template", None)
    ):
        tok.chat_template = loaded.chat_template
    if getattr(tok, "pad_token", "") is None:
        tok.pad_token = tok.eos_token
    return tok


def save_artifacts(model, loaded, tok, model_dir: Path) -> None:
    """Adapter and merged 16-bit model, each with the tokenizer files; for a VLM also the processor files (vLLM loads
    the checkpoint's processor config even when it serves the language model only)."""
    model.save_pretrained(str(model_dir / "adapter"))
    tok.save_pretrained(str(model_dir / "adapter"))
    model.save_pretrained_merged(str(model_dir / "merged"), tok, save_method="merged_16bit")
    if loaded is not tok:
        loaded.save_pretrained(str(model_dir / "adapter"))
        loaded.save_pretrained(str(model_dir / "merged"))


def _inference_shaped_messages(msgs: list[dict]) -> list[dict]:
    """Copies of msgs where each call has an id and each tool message the id and name of the call it answers (they pair
    up in order). The SFT files have neither; at inference the agent loop sends both, and the Gemma template prints the
    name in the result (`response:NAME{..}`): `unknown` without a name, and the LAST call's name for every result when
    ids are missing (None == None), so parallel calls would be mislabelled.

    A tool-call turn's text is blanked: the template renders it after the tool results and, when the history ends right
    after that turn, closes the model turn (`<turn|>`), so the prompt that follows the results would no longer be
    inside a model turn. 210 of the 6,746 tool-call turns in data/sft_v2 carry text; the model learns silent calls.
    """
    out = [dict(m) for m in msgs]
    pending: list[tuple[str, str]] = []
    for n, m in enumerate(out):
        if m["role"] == "assistant" and m.get("tool_calls"):
            m["content"] = ""
            m["tool_calls"] = [{"id": f"call_{n}_{k}", **c} for k, c in enumerate(m["tool_calls"])]
            pending = [(c["id"], c["function"]["name"]) for c in m["tool_calls"]]
        elif m["role"] == "tool" and pending and not m.get("name"):
            m["tool_call_id"], m["name"] = pending.pop(0)
    return out


def render_pairs(tokenizer, rec: dict, spec: TemplateSpec) -> list[tuple[str, str]]:
    """(prompt, completion) for every assistant turn of a completion_only template (Gemma 4).

    prompt is byte for byte what vLLM renders at inference (messages before the turn, add_generation_prompt=True,
    enable_thinking=False); completion is what the model must generate after it: the turn rendered inside its model
    turn, without the trailing newline the template adds after <turn|>.
    """
    tok = _text_tokenizer(tokenizer)
    msgs = _inference_shaped_messages(rec["messages"])
    kw = {"tools": rec.get("tools") or None, "tokenize": False, **CHAT_TEMPLATE_KWARGS}

    def mismatch() -> ValueError:
        return ValueError(
            f"chat template does not render as the Gemma markers expect ({spec.response_part!r} or "
            f"{spec.resume_part!r} before each completion, {spec.stops} after it)"
        )

    pairs = []
    for i, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        prompt = tok.apply_chat_template(msgs[:i], add_generation_prompt=True, **kw)
        full = tok.apply_chat_template(msgs[: i + 1], add_generation_prompt=False, **kw)
        if prompt.endswith(spec.response_part):
            stem = prompt[: -len(spec.empty_think)]  # history renders omit the empty thought block
        elif prompt.endswith(spec.resume_part):
            stem = prompt
        else:
            raise mismatch()
        if not full.startswith(stem):
            raise mismatch()
        completion = full[len(stem) :].removesuffix("\n")
        if not completion.endswith(spec.stops):
            raise mismatch()
        pairs.append((prompt, completion))
    return pairs


def render_turns(tokenizer, rec: dict, spec: TemplateSpec = TEMPLATES["qwen3"]) -> list[str]:
    """Training texts for one conversation, every trained turn rendered exactly as inference will see it.

    At inference vLLM renders messages[:i] with add_generation_prompt=True and enable_thinking=False, and the model
    continues from the end of that prompt. The Qwen3 template renders earlier assistant turns as plain history (no
    think block), so a whole conversation rendered once would train tool-call turns without the block they get at
    serving time. For Qwen3 each text is therefore the full render up to and including assistant turn i, which must
    start with that inference prompt; only turn i carries the response marker, so only it is trained. For per_query
    templates see TemplateSpec: each text ends at the last assistant turn answering one user query, and every
    assistant turn in it must sit right after its own inference prompt.
    """
    tok = _text_tokenizer(tokenizer)
    msgs = rec["messages"]
    tools = rec.get("tools") or None
    kw = {"tools": tools, "tokenize": False, **CHAT_TEMPLATE_KWARGS}

    def prompt_for(i: int) -> str:
        return tok.apply_chat_template(msgs[:i], add_generation_prompt=True, **kw)

    def render_upto(i: int) -> str:
        return tok.apply_chat_template(msgs[: i + 1], add_generation_prompt=False, **kw)

    def mismatch() -> ValueError:
        return ValueError(
            "chat template does not render as the response marker expects "
            f"({spec.response_part!r} with enable_thinking=False)"
        )

    if not spec.per_query:
        texts = []
        for i, m in enumerate(msgs):
            if m["role"] != "assistant":
                continue
            prompt, full = prompt_for(i), render_upto(i)
            if not prompt.endswith(spec.response_part) or not full.startswith(prompt):
                raise mismatch()
            texts.append(full)
        return texts

    groups: list[list[int]] = []  # assistant turn indices answering each user query
    for i, m in enumerate(msgs):
        if m["role"] == "user":
            groups.append([])
        elif m["role"] == "assistant" and groups:
            groups[-1].append(i)
    texts = []
    for turns in groups:
        if not turns:
            continue
        full = render_upto(turns[-1])
        for i in turns:
            prompt = prompt_for(i)
            if not prompt.endswith(spec.response_part) or not full.startswith(prompt):
                raise mismatch()
        if full.count(spec.response_part) != len(turns):  # an earlier query's turn would be trained twice
            raise mismatch()
        texts.append(full)
    return texts


def build_texts(
    tokenizer,
    records: list[dict],
    max_len: int,
    whole_conversation: bool = False,
    spec: TemplateSpec = TEMPLATES["qwen3"],
) -> tuple[list[dict], int]:
    """Render to {"text"} rows (one per assistant turn, or per user query); drop rows over max_len tokens (truncation
    would cut the answer).

    whole_conversation=True drops every turn of a conversation that has any over-long turn (counted as dropped).
    completion_only templates (Gemma 4) return tokenized rows {input_ids, attention_mask, labels} instead: the prompt
    (which carries the template's own <bos>, so no special tokens are added) is masked with -100.
    """
    tok = _text_tokenizer(tokenizer)
    rows, dropped = [], 0
    for rec in records:
        if spec.completion_only:
            items = []
            for prompt, completion in render_pairs(tokenizer, rec, spec):
                p = tok(prompt, add_special_tokens=False)["input_ids"]
                c = tok(completion, add_special_tokens=False)["input_ids"]
                items.append(
                    {
                        "input_ids": p + c,
                        "attention_mask": [1] * (len(p) + len(c)),
                        "labels": [-100] * len(p) + c,
                    }
                )
            fits = [len(r["input_ids"]) <= max_len for r in items]
        else:
            items = [{"text": t} for t in render_turns(tokenizer, rec, spec)]
            fits = [len(tok(r["text"], add_special_tokens=False)["input_ids"]) <= max_len for r in items]
        if whole_conversation and not all(fits):
            dropped += len(items)
            continue
        dropped += fits.count(False)
        rows += [r for r, ok in zip(items, fits, strict=True) if ok]
    return rows, dropped


def check_bos(tokenizer, rows: list[dict]) -> None:
    """Every row must start with exactly one BOS: the template prints <bos> itself, so a tokenizer that adds another
    (or none) trains a different sequence than vLLM prompts (it tokenizes the rendered prompt with no special tokens)."""
    bos = getattr(_text_tokenizer(tokenizer), "bos_token_id", None)
    if rows and bos is not None and (rows[0]["input_ids"][0] != bos or rows[0]["input_ids"][1] == bos):
        raise SystemExit(
            f"first training row does not start with exactly one BOS (id {bos}): {rows[0]['input_ids'][:4]}"
        )


def latest_checkpoint(output_dir: str) -> bool:
    return any(Path(output_dir).glob("checkpoint-*"))


def main(argv: list[str] | None = None) -> None:
    a = parse_args(argv)

    import unsloth  # noqa: F401  # must come before transformers / trl
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastLanguageModel, is_bfloat16_supported
    from unsloth.chat_templates import train_on_responses_only

    spec = TEMPLATES[a.template]
    load_kw = {"load_in_16bit": True} if a.load_in_16bit else {}
    model, loaded = FastLanguageModel.from_pretrained(
        model_name=a.model_name,
        max_seq_length=a.max_seq_length,
        load_in_4bit=a.load_in_4bit,
        dtype=None,
        **load_kw,
    )
    tokenizer = text_tokenizer_for_training(loaded)
    if spec.chat_template_file:
        tokenizer.chat_template = (Path(__file__).parent / "templates" / spec.chat_template_file).read_text(
            "utf-8"
        )
    model = FastLanguageModel.get_peft_model(
        model,
        r=a.r,
        lora_alpha=a.lora_alpha,
        lora_dropout=a.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=a.seed,
    )

    whole = a.drop_overlong_conversations
    train_rows, d1 = build_texts(tokenizer, load_records(a.train_file), a.max_seq_length, whole, spec)
    dev_rows, d2 = build_texts(tokenizer, load_records(a.dev_file), a.max_seq_length, whole, spec)
    print(f"train={len(train_rows)} dev={len(dev_rows)} dropped_too_long={d1 + d2}")
    if spec.completion_only:
        check_bos(tokenizer, train_rows)
        labelled = sum(x != -100 for r in train_rows for x in r["labels"])
        print(f"trainable_tokens={labelled} of {sum(len(r['input_ids']) for r in train_rows)}")

    use_bf16 = a.bf16 and is_bfloat16_supported()
    cfg = SFTConfig(
        output_dir=a.output_dir,
        **(
            {"dataset_kwargs": {"skip_prepare_dataset": True}}
            if spec.completion_only
            else {"dataset_text_field": "text"}
        ),
        max_seq_length=a.max_seq_length,
        packing=a.packing,
        per_device_train_batch_size=a.batch_size,
        per_device_eval_batch_size=a.batch_size,
        gradient_accumulation_steps=a.grad_accum,
        num_train_epochs=a.epochs,
        max_steps=a.max_steps,
        learning_rate=a.learning_rate,
        lr_scheduler_type=a.lr_scheduler_type,
        warmup_ratio=a.warmup_ratio,
        optim="adamw_8bit",
        weight_decay=0.01,
        bf16=use_bf16,
        fp16=not use_bf16,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=a.eval_steps,
        save_strategy="steps",
        save_steps=a.eval_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        seed=a.seed,
        report_to="none",
    )
    extra = {}
    if spec.completion_only:  # rows are pre-tokenized with their own labels; pad them, keep the labels
        from transformers import DataCollatorForSeq2Seq

        extra["data_collator"] = DataCollatorForSeq2Seq(tokenizer, padding=True)
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=Dataset.from_list(train_rows),
        eval_dataset=Dataset.from_list(dev_rows),
        args=cfg,
        **extra,
    )
    if not spec.completion_only:
        trainer = train_on_responses_only(
            trainer, instruction_part=spec.instruction_part, response_part=spec.response_part
        )
    trainer.train(resume_from_checkpoint=True if latest_checkpoint(a.output_dir) else None)

    save_artifacts(model, loaded, tokenizer, Path(a.model_dir))

    metrics_dir = Path(a.metrics_dir)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / "metrics.json").write_text(
        json.dumps(
            {
                "args": vars(a),
                "best_metric": trainer.state.best_metric,
                "log_history": trainer.state.log_history,
            },
            default=str,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
