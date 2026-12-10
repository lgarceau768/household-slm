# AWS and model facts used by this repo

Checked 2026-12-10 by web research; no repo code called AWS. Confidence is the researcher's. Items under "Unverified" must be checked by the operator before deploying or quoting.

## Container, serving (LMI / vLLM)

| Fact | Where used | Source | Confidence |
|---|---|---|---|
| Newest LMI image on AWS's list: `763104351884.dkr.ecr.<region>.amazonaws.com/djl-inference:0.40.0-lmi31.0.0-cu130` (DJLServing 0.40, LMI 31.0.0, vLLM 0.33.0). The list has no literal `latest` tag; no tag-level release page was opened. | `serve/sagemaker.py LMI_IMAGE_TAG` | https://aws.github.io/deep-learning-containers/reference/available_images/ | medium |
| Older tags exist: `0.38.0-lmi30.0.0-cu130` (also `-v1.0`, built 2026-10-14), `0.38.0-lmi29.0.0-cu130` (built 2026-09-21). Neither page states a vLLM version. | fallback tags | https://github.com/aws/deep-learning-containers/releases/tag/v1.0-djl-0.38.0-inf-lmi-30.0.0-cu130 , https://github.com/aws/deep-learning-containers/releases/tag/v1.0-djl-0.38.0-inf-lmi-29.0.0-cu130 | high |
| The DJL release-notes page lags (newest row V27, with an inconsistent vLLM column); prefer the AWS available-images page. | n/a | https://docs.djl.ai/master/docs/serving/serving/docs/lmi/release_notes.html | high |
| Tool calling env vars: `OPTION_ROLLING_BATCH=vllm`, `OPTION_ENABLE_AUTO_TOOL_CHOICE=true`, `OPTION_TOOL_CALL_PARSER=hermes`, optional `OPTION_CHAT_TEMPLATE`. Vllm backend only; the request uses OpenAI `messages`, `tools`, `tool_choice`. | `serve/sagemaker.py CONTAINER_ENV` | https://docs.djl.ai/master/docs/serving/serving/docs/lmi/user_guides/tool_calling.html | high |
| Backend mode: `OPTION_ROLLING_BATCH=vllm`; there is no `OPTION_ASYNC_MODE` (async is the default since V17). Model via `HF_MODEL_ID` / `option.model_id`; any vLLM engine arg passes through as `OPTION_<NAME>` (e.g. `OPTION_MAX_MODEL_LEN`). | `CONTAINER_ENV` | https://docs.djl.ai/master/docs/serving/serving/docs/lmi/user_guides/vllm_user_guide.html | high |
| `OPTION_ENABLE_REASONING=true` with `OPTION_REASONING_PARSER=deepseek_r1` made hermes tool calls land in `content` as raw text (Qwen3-1.7B on `0.33.0-lmi15.0.0-cu128-v1.3`); a maintainer suggested the `qwen3` parser, unconfirmed. We leave both unset. | `CONTAINER_ENV` (absent on purpose, test-pinned) | https://github.com/vllm-project/vllm/issues/19513 | medium |
| Alternative, not used: SageMaker vLLM DLC `vllm:0.34.0-gpu-py312-cu130-ubuntu24.04-sagemaker` with `SM_VLLM_ENABLE_AUTO_TOOL_CHOICE` / `SM_VLLM_TOOL_CALL_PARSER`; the only source (PR #6652) was closed unmerged 2026-10-01. | none | PR #6652 in aws/deep-learning-containers | low |

## Training

| Fact | Where used | Source | Confidence |
|---|---|---|---|
| `OutputDataConfig.CompressionType = NONE` (default GZIP) uploads model files uncompressed; SDK: `OutputDataConfig(compression_type="NONE")`. | `train/sagemaker_job.py` | https://docs.aws.amazon.com/sagemaker/latest/dg/model-train-storage-uncompressed.html | high |
| No py311/py312 CUDA 12.x PyTorch training GPU image is on the current list. Only current SageMaker GPU `pytorch-training` image: `pytorch-training:2.10.0-gpu-py313-cu130-ubuntu22.04-sagemaker`. | `sagemaker_job.DLC_TAG` | https://aws.github.io/deep-learning-containers/reference/available_images/ | high that it exists |
| HF training image `huggingface-pytorch-training:2.11.0-transformers5.13.1-cu130-amzn2023` (py312, cu130). | `sagemaker_job.DLC_ALTERNATIVE` | same page | medium |
| `unsloth/Qwen3-8B` (bf16) and `unsloth/Qwen3-8B-unsloth-bnb-4bit` exist. | `configs/qwen3-8b.yaml` | https://huggingface.co/unsloth/Qwen3-8B , https://huggingface.co/unsloth/Qwen3-8B-unsloth-bnb-4bit | high |
| Thinking off: pass `enable_thinking=False` to `apply_chat_template(..., add_generation_prompt=True)`; the prompt then ends with an empty `<think>\n\n</think>\n\n`. Unsloth recommends about 75% reasoning to 25% non-reasoning data to keep reasoning ability, which matters only for non-thinking-only training. | `prompts.CHAT_TEMPLATE_KWARGS`, `train/train.py` | https://unsloth.ai/docs/models/tutorials/qwen3-how-to-run-and-fine-tune | high |

## Prices (us-east-1, checked 2026-12-10)

| Fact | Where used | Source | Confidence |
|---|---|---|---|
| ml.g5.2xlarge $1.52/h (the "LLM hosting" rate in a pricing example; not confirmed as the real-time inference list price). | `pricing.GPU_HOURLY` | https://aws.amazon.com/sagemaker/ai/pricing/ | medium |
| EC2 on-demand reference (not SageMaker prices; SageMaker ml.* typically carries a markup, about 25% for g5.2xlarge): g5.xlarge $1.006, g5.2xlarge $1.212, g6.xlarge $0.805, g6e.xlarge $1.861. | comments only | https://instances.vantage.sh/aws/ec2/g5.xlarge?region=us-east-1 (and sibling pages) | low |
| Bedrock on-demand per 1M tokens, global endpoint: Opus 5.5 $4.00 in / $20.00 out; Sonnet 5.5 $2.00 / $10.00; Haiku 5.5 $0.10 / $0.50. Regional (geo): $4.40/$22.00, $2.20/$11.00, $0.11/$0.55 (Haiku above 100K tokens: $0.50/$2.50). | `pricing.CLAUDE_PRICES` | https://www.economize.cloud/blog/aws-bedrock-pricing/ , https://www.logeshwaran.org/2026/10/claude-opus-5-5-on-amazon-bedrock.html ; Opus and Sonnet also match https://platform.claude.com/docs/en/about-claude/pricing | medium-high (Opus, Sonnet), medium (Haiku) |
| The AWS Bedrock pricing page did not expose its tables; it notes a Sonnet 5.5 cache-read cut of 50% from 2026-10-07 (not modelled). | none | https://aws.amazon.com/bedrock/pricing/ | n/a |
| Model id: `anthropic.claude-opus-5-5`, called as `global.anthropic.claude-opus-5-5` or `us.anthropic.claude-opus-5-5`. | `eval/arms.py api_model` | researcher's notes | medium |

## Unverified: check before deploying

1. **chat_template_kwargs on LMI.** The LMI chat schema page documents only `messages` plus standard OpenAI fields and `tools` / `tool_choice` and does not mention `chat_template_kwargs` (https://docs.djl.ai/master/docs/serving/serving/docs/lmi/user_guides/chat_input_output_schema.html). Upstream vLLM accepts `chat_template_kwargs: {"enable_thinking": false}`. If LMI drops it, the endpoint answers with thinking on and serving no longer matches training. `python -m hrc_slm.serve invoke` warns when a reply contains a think block. Fallbacks: bake `enable_thinking=False` into a custom template via `OPTION_CHAT_TEMPLATE`, or add `/no_think` to the system message (that would change the prompt versus training, so retrain too).
2. **Qwen3-8B on LMI 31 / CUDA 13.** Only Qwen3 VL and Qwen3 Coder appear in first-party LMI notes. vLLM 0.33 is far above the 0.8.5 that added Qwen3, so support is very likely. Whether the g5 host driver runs a cu130 container is not confirmed.
3. **Unsloth on the training image.** Neither current image is a cu12x one: check Unsloth, torch 2.10 and bitsandbytes wheel compatibility with py313 / cu130 (or the HF image) before the long run. Alternatives: an older DLC tag, `pip install` on a base image, or your own container.
4. **train_on_responses_only markers.** Not stated in the Unsloth docs. The ChatML values `<|im_start|>user\n` and `<|im_start|>assistant\n` are general knowledge; the response marker here adds the empty think block (inferred from the template, not documented). Render one sample and check the label mask.
5. **GPU prices.** Only ml.g5.2xlarge ($1.52/h, medium) has an AWS source. ml.g5.xlarge, ml.g6.xlarge and ml.g6e.xlarge in `pricing.py` are pre-research figures (`GPU_HOURLY_UNVERIFIED`); the ml.g5.2xlarge training rate is also unverified.
6. **Bedrock Haiku 5.5 price** is from third-party pages only; the AWS price tables could not be read.
