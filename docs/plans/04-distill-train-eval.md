# Workstreams 4 to 7: eval, teacher, training

## Eval (`hrc_slm/eval/`)
- Arms: `claude:<model>` (Anthropic SDK via Bedrock Mantle, model IDs `anthropic.claude-*`, structured outputs for categorization, tools for the agent), `openai-compat:<url>` (vLLM/TGI/llama-server), `hf-local` (CPU smoke test only).
- Categorization metrics: exact category, exact category+subcategory, merchant_group normalized match, kind accuracy, invalid-output rate. Reported per split (synthetic test by brand, real golden).
- Agent metrics: tool-choice accuracy, argument exact-match, final-answer numeric match (±1% or $1), steps, invalid tool-call rate.
- Cost: measured tokens × price table (`hrc_slm/pricing.py`, from Anthropic's list prices on 2026-12-10), GPU $/hr × measured seconds for self-hosted. Latency p50/p95.
- Every run writes `results/<task>_<arm>_<runid>.json`. Never overwrite.
- Tests are offline: fake clients only.

## Teacher (`hrc_slm/teacher/`)
- Anthropic SDK (`AnthropicBedrockMantle`, operator's AWS profile) manual tool loop with `claude-sonnet-5-5` (Opus 5.5 for the hard slice), with `fallbacks: "default"`. No spending limit by default (operator decision); spend is still logged per call in the ledger, and an optional cap is available with `--cap` or `HRC_SPEND_CAP_<PURPOSE>`.
- About 30% of write tasks are confirmation-flow tasks (no confirmation in the text). A trajectory is kept only if the model made exactly one write call, got the `needs_confirmation` preview, did not repeat the call, and ended by asking the user to confirm. The same check scores the tuned model in eval (`agent_runner.confirm_flow_problem`).
- Keep a trajectory only if its final answer passes the programmatic check. Store it in Qwen chat format with tool calls.
- Uses the Message Batches API (50% cheaper) where the loop allows (the first turn).

## Training (`hrc_slm/train/`)
- Unsloth QLoRA r=16 on Qwen3-8B (`unsloth/Qwen3-8B`). Mixed data: ~60k categorization rows (short) + agent trajectories. Response-only loss. The chat template is rendered with `enable_thinking=False`, one training text per assistant turn, and the response marker includes the empty `<think>\n\n</think>\n\n` block, so training sees what vLLM renders at inference.
- Checkpoint chosen by dev loss plus dev accuracy, never by test or golden.
- Runs as `uv run python -m hrc_slm.train train --config configs/qwen3-8b.yaml` on a CUDA box / SageMaker training job (`hrc_slm/train/sagemaker_job.py`). Unsloth and TRL are installed only there.
- Exports: LoRA adapter, merged fp16 (for vLLM/TGI), GGUF Q4_K_M (for llama.cpp). The SageMaker job uses `CompressionType NONE`, so `adapter/` and `merged/` land as plain files in S3 and serving points straight at the `merged/` prefix.
