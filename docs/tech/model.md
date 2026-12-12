# Model

## Base model

**Qwen3-8B** (`unsloth/Qwen3-8B`, bf16 weights), chosen by the operator on 2026-12-10 over Qwen2.5-7B-Instruct. Reasons: a
7B-class model keeps general world knowledge (what a merchant brand is), Qwen3 supports Hermes-style tool calls, and it
fits a 24 GB A10G in fp16 for serving. It is a hybrid thinking model; this project uses it **with thinking off**
everywhere.

## Chat template with thinking off

`hrc_slm/prompts.py` defines `CHAT_TEMPLATE_KWARGS = {"enable_thinking": False}`. Training, every serving client and the
HRC provider pass it, so every prompt ends with the generation prompt plus an empty think block:

```text
<|im_start|>assistant
<think>

</think>

```

The model answers right after it. Training and serving must render identically, which the trainer enforces:

- **One training text per assistant turn** (`train.render_turns`). At inference vLLM renders `messages[:i]` with
  `add_generation_prompt=True`; Qwen3's template renders earlier assistant turns as plain history without the think
  block. Rendering a whole conversation once would train tool-call turns in a form they never take at serving time, so
  each text is the render up to and including assistant turn i, and the code raises if that text does not start with
  the exact inference prompt.
- **Response-only loss** with Unsloth's `train_on_responses_only`: instruction marker `<|im_start|>user\n` (which also
  covers tool results, which Qwen3 wraps in a user turn), response marker `<|im_start|>assistant\n<think>\n\n</think>\n\n`.
  Only the last assistant turn of each text is trained.
- At serving time, the LMI endpoint turned out **not** to forward `chat_template_kwargs`, so served prompts lacked the
  empty think block and the model started reasoning. The fix is in the weights folder: `scripts/patch_chat_template.py`
  flips the template's default to thinking off in the merged model on S3, so serving matches training whatever the
  request carries ([deployment.md](deployment.md)). The client also strips any `<think>...</think>` it still sees and
  flags it (`thinking_stripped`).

## QLoRA recipe (`hrc_slm/train/train.py`)

Config keys are `train.py` argument names; YAML sets defaults and `--hp key=value` (SageMaker) or flags override.

| Setting | v2 value (`configs/qwen3-8b-v2.yaml`) | Note |
|---|---|---|
| Quantization | `load_in_4bit: true` | QLoRA: 4-bit base; bf16 training where the GPU supports it (A10G does) |
| LoRA | `r 16`, `lora_alpha 16`, `lora_dropout 0.0`, bias none | Targets q, k, v, o, gate, up, down projections |
| Optimizer | `adamw_8bit`, lr 2e-4, cosine, warmup 3%, weight decay 0.01 | |
| Batch | `batch_size 1` x `grad_accum 16` (effective 16) | Long agent texts |
| Epochs | 1 | |
| Context | `max_seq_length 16384` (= serving context) | v1 ran 8192 |
| Overlong | `drop_overlong_conversations: true` | Drop a whole conversation if any turn is too long |
| Eval / save | every 200 steps, keep 2, `load_best_model_at_end` on dev `eval_loss` | Checkpoint chosen on dev, never on test or golden |
| Packing | off | |
| Seed | 3407 | |

Outputs, in the model dir: `adapter/` (LoRA + tokenizer) and `merged/` (merged 16-bit HF model, what vLLM serves), plus
`metrics.json` with the args, best metric and log history. Unsloth is imported before transformers/TRL so its patches
apply; none of these heavy packages are imported by the rest of the repo.

## Training jobs (`hrc_slm/train/sagemaker_job.py`)

```bash
uv run --group aws python -m hrc_slm.train sagemaker --bucket BUCKET --role-arn ROLE --profile PROFILE \
  --region us-west-2 --job-name JOB --data-dir data/sft_v2 --hp config=configs/qwen3-8b-v2.yaml --max-runtime 36000
uv run --group aws python -m hrc_slm.train status JOB --profile PROFILE --region us-west-2
uv run --group aws python -m hrc_slm.train logs JOB --profile PROFILE --region us-west-2
```

The launcher uses boto3 only. It tars `hrc_slm/`, `configs/` and `requirements-train.txt`, uploads the source and the
`train`/`dev` channels to `s3://BUCKET/hrc-slm/`, and creates a training job on the AWS PyTorch DLC
(`pytorch-training:2.10.0-gpu-py313-cu130-ubuntu22.04-sagemaker`; `--image` overrides). It refuses an existing job
name. Output uses `CompressionType NONE`, so `s3://BUCKET/hrc-slm/models/JOB/output/model/{adapter,merged}/` are plain
files and serving points straight at `merged/`. Every job syncs checkpoints to S3
(`CheckpointConfig`), so a stopped job can be relaunched and resume; `--spot` adds managed spot training. Fallback without a training quota: a Studio JupyterLab
GPU space running `python -m hrc_slm.train train --config ...` (`hrc_slm/train/README.md`).

| Job | Data | Instance | Settings | Time | Cost |
|---|---|---|---|---|---|
| `hrc-slm-qwen3-8b-v1-od` | 12,000 categorization + 2,000 agent conversations | ml.g5.2xlarge on-demand, us-west-2 | 8,192 context, batch 1 x 16, 1 epoch, 1,046 steps (about 15 s/step) | about 4.3 h | about $6.5 |
| `hrc-slm-qwen3-8b-v2e` | 11,671 categorization + 4,127 agent conversations | ml.g5.2xlarge on-demand, us-west-2 | `configs/qwen3-8b-v2.yaml`, 1,397 steps (about 25 s/step), 20 h max runtime, S3 checkpoints | about 10.9 h | about $16.50 |

v1 first tried spot (`hrc-slm-qwen3-8b-v1`), which waited 26 minutes on capacity errors and was stopped at no cost;
us-east-1 had no g5 training capacity at the time. v2 took five launches: the first (`-v2`, 10 h limit, no checkpoints)
was stopped at step 389 because it would have hit its runtime limit before the merge (about $4.40 lost), two g6e
attempts (`-v2b`, `-v2c`) stalled on capacity and a third (`-v2d`) was stopped before it started, all at no charge;
`-v2e` on the v1 instance type finished (decision log 13, 14, 23, 25, 27). Every training job now syncs checkpoints to S3.

## Other candidates (slated, not trained)

- **Qwen3.5-9B** (thinking off), on the same v2 data: needs bf16 LoRA instead of QLoRA (likely a 48 GB GPU or shorter
  sequences), its XML tool-call template (SFT files re-rendered), the `qwen3_coder` vLLM parser and FP8 serving.
- **Qwen4-35B-A3B**, untuned, official weights only (FP8 on one ml.p5.4xlarge), as a reference arm on both agent sets,
  synthetic and golden. It becomes a fine-tune candidate only if it is already close to Claude untuned.
