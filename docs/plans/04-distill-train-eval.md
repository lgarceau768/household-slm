# Workstreams 4 to 7: eval, teacher, training

## Eval (`hrc_slm/eval/`)
- Arms: `claude:<model>` (Anthropic SDK via Bedrock Mantle, model IDs `anthropic.claude-*`, structured outputs for categorization, tools for the agent), `openai-compat:<url>` (vLLM/TGI/llama-server), `hf-local` (CPU smoke test only).
- Categorization metrics: exact category, exact category+subcategory, merchant_group normalized match, kind accuracy, invalid-output rate. Reported per split (synthetic test by brand, real golden).
- Agent metrics: tool-choice accuracy, argument exact-match, final-answer numeric match (±1% or $1), steps, invalid tool-call rate.
- Cost: measured tokens × price table (`hrc_slm/pricing.py`, from Anthropic's list prices on 2026-12-10), GPU $/hr × measured seconds for self-hosted. Latency p50/p95.
- Every run writes `results/<task>_<arm>_<runid>.json`. Never overwrite.
- Tests are offline: fake clients only.

## Teacher (`hrc_slm/teacher/`)
- Anthropic SDK (`AnthropicBedrockMantle`, operator's AWS profile) manual tool loop with `claude-sonnet-5-5` (Opus 5.5 for the hard slice), with `fallbacks: "default"`. A hard dollar cap from settings, with spend logged per call.
- Keep a trajectory only if its final answer passes the programmatic check. Store it in Qwen chat format with tool calls.
- Uses the Message Batches API (50% cheaper) where the loop allows (the first turn).

## Training (`hrc_slm/train/`)
- Unsloth QLoRA r=16 on the 7B base (Qwen2.5-7B-Instruct proposed). Mixed data: ~60k categorization rows (short) + agent trajectories. Response-only loss. Pinned chat template.
- Checkpoint chosen by dev loss plus dev accuracy, never by test or golden.
- Runs as `uv run python -m hrc_slm.train --config configs/qwen3-4b.yaml` on a CUDA box / SageMaker training job (`hrc_slm/train/sagemaker_job.py`). Unsloth and TRL are installed only there.
- Exports: LoRA adapter, merged fp16 (for vLLM/TGI), GGUF Q4_K_M (for llama.cpp).
