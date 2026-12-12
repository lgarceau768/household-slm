# Candidate models: Qwen3.5-9B (LoRA) and Qwen4-35B-A3B (untuned reference)

Board item `qwen35-9b-pilot`; plan in [decision-log.md](../decision-log.md) entry 8 and [plan.md](../plan.md#second-candidate-qwen35-9b-slated-2026-12-11).
Both run **after the v2 eval**, one paid step at a time, by the main session. Numbers not measured yet are
placeholders (`{{...}}`). Everything below was checked on 2026-12-11 from the model cards, the vLLM recipes, the
AWS Deep Learning Containers list, read-only `aws ecr describe-images` on the DLC registry, the AWS Price List API
and `service-quotas` (read-only). No weights were downloaded and nothing paid was run.

**Region: training and serving run in us-west-2** (where v1/v2 found capacity; the commands below use it). The
quotas listed below are the same in us-east-1 and us-west-2; prices were read for us-east-1.

## What is implemented (offline, tested)

| Piece | Where | Test |
|---|---|---|
| Per-model serving profiles (image, env, default instance, startup budget); Qwen3-8B path unchanged | `hrc_slm/serve/sagemaker.py` `PROFILES`, `DeployConfig(model=..., image=..., account=...)` | `tests/test_candidates.py`, `tests/test_serve.py` |
| Reasoning-effort kwargs for an eval arm (`off`, `low`, ...) | `sagemaker.reasoning_kwargs`, `REASONING_MAX_TOKENS` | rendered through the real Qwen4 template |
| Qwen3.5 training render (`template: qwen3_5`, one text per user query, bf16 LoRA flag) | `hrc_slm/train/train.py` `TEMPLATES`, `configs/qwen3.5-9b.yaml` | tool-call conversation rendered with the real Qwen3.5 template and parsed back from its XML |

The SFT files (`data/sft_v2`) need **no re-render**: they hold OpenAI-style messages with dict arguments; the
model's own template turns them into XML tool calls at training time, exactly as vLLM does at serving time. The
two chat templates are vendored (unmodified, revision-pinned) in `tests/fixtures/chat_templates/` so tests stay
offline; `jinja2` was added to the dev group for that.

## Facts per model

| | Qwen3.5-9B | Qwen4-35B-A3B (FP8) |
|---|---|---|
| Architecture | dense 9.65B, VLM (`Qwen3_5ForConditionalGeneration`), Gated DeltaNet + full attention 3:1, 262k ctx | MoE 35B / 3B active + 20B n-gram table + 2B MTP, VLM, Gated DeltaNet + sparse attention 3:1, 1M ctx |
| Weights | bf16 19.3 GB | FP8: 39.7 GB on GPU + 20.5 GB n-gram table in host RAM (vLLM recipe) |
| Thinking control | `chat_template_kwargs {"enable_thinking": false}` (prompt ends `<think>\n\n</think>\n\n`, same as Qwen3) | `reasoning_effort` off/low/high/xhigh as a template kwarg (prompt gets a system turn "Reasoning effort is set to X."); `enable_thinking=false` = off; combining `enable_thinking=false` with another effort raises |
| Tool-call format | XML `<tool_call><function=..><parameter=..>`; tool results in a user turn `<tool_response>` | same XML; tool results in a `tool` role turn |
| vLLM | >= 0.17, parser `qwen3_coder`, `--language-model-only` for text | >= 0.36 (nightly / `vllm/vllm-openai:qwen4`), parsers `qwen4` (tool + reasoning), `--trust-remote-code`, `--kv-cache-dtype nvfp4` |
| Tokenizer | standard | reference tokenizer is remote code (tiktoken); `tokenizer-compat/` Jinja is for compatibility only |
| Unsloth | bf16 LoRA about 22 GB; QLoRA **not** recommended; transformers v5 | LoRA in BF16 (84 GB peak at 1k tokens), FP8 (57 GB), NF4 (42 GB); attention LoRA first |
| Sampling (card, non-thinking) | temp 0.7, top_p 0.8, top_k 20, presence 1.5 | same; thinking: temp 1.0, top_p 0.95 |

Serving images (DLC account 763104351884, checked by `aws ecr describe-images`): newest LMI is
`djl-inference:0.40.0-lmi31.0.0-cu130` (vLLM 0.33.0); newest vLLM DLC is `vllm:server-sagemaker-cuda-v2.10` /
`0.35.0-gpu-py314-cu132-ubuntu24.04-sagemaker` (vLLM 0.35.0); no 0.36 or qwen4 tag. So Qwen3.5 runs on the existing
LMI image, Qwen4 needs a bring-your-own image.

Prices (AWS Price List API, us-east-1, on-demand USD/h): ml.g5.2xlarge 1.515 (host and train), ml.g6e.xlarge
2.6054 host / 2.61 train, ml.g6e.2xlarge 2.8026 host / 2.80 train, ml.g6e.12xlarge 13.12 train, ml.p5.4xlarge
7.912 host. Quotas (us-east-1 and us-west-2): endpoint p5.4xlarge 1, g6e.xlarge 1, g6e.2xlarge 1, g5.2xlarge 2;
training g6e.xlarge 1, g6e.2xlarge 1, g6e.12xlarge 1, g5.2xlarge 1.

## Wiring still needed in files owned by other work (small)

1. ~~Eval arm reasoning option~~ **done**: `sagemaker:<endpoint>?reasoning=low` sends `reasoning_kwargs(effort)` as
   `chat_template_kwargs` (replacing `enable_thinking=false`), raises both lanes' `max_tokens` to `REASONING_MAX_TOKENS`
   (sampling otherwise unchanged) and names the arm `sagemaker:<endpoint>+reasoning-low`, the `arm` field of the result
   file. Default stays thinking off. `invoke` and `smoke` take `--reasoning` too.
2. ~~Serve CLI~~ **done**: `deploy --model {qwen3-8b,qwen3.5-9b,qwen4-35b-a3b} [--image URI | --account ID]`, `--model-s3`
   only for profiles that serve S3 weights, `--instance` defaults to the profile's; `smoke --model` picks the cost
   instance (deploy record first). Validation errors exit 2 before any AWS call. `teardown` needs only `--endpoint`.
3. **Prices** (`hrc_slm/pricing.py`): add `ml.p5.4xlarge: 7.912` and `ml.g6e.2xlarge: 2.8026`; `ml.g6e.xlarge` is 2.6054
   (verified, replaces 2.699). `cost_gpu` raises `KeyError` for an unknown instance, so the Qwen4 eval fails without this.
4. ~~Client XML fallback~~ **done**: for profiles whose vLLM tool parser is `qwen3_coder` or `qwen4` (the arm takes
   the profile from `?model=` or the deploy record), the client parses leftover XML tool calls in `content` strictly
   and all-or-nothing, typing values by the request's tool schemas. Any malformed block leaves the content as is, so it
   is graded as leaked markup / an invalid call. Qwen3-8B keeps the Hermes JSON fallback unchanged.

## A. Qwen3.5-9B (thinking off), LoRA on v2 data

Same data (`data/sft_v2`), same recipe as v2 except bf16 LoRA (no QLoRA) and the per-query render.

```bash
# A1. PAID smoke (about 30 steps; measure s/step, peak memory, label mask). ~15 min incl. startup, ~$1.
uv run --group aws python -m hrc_slm.train sagemaker --bucket BUCKET --role-arn ROLE --profile PROFILE \
  --region us-west-2 --instance ml.g6e.2xlarge --job-name hrc-slm-qwen35-9b-smoke --data-dir data/sft_v2 \
  --hp config=configs/qwen3.5-9b.yaml --hp max_steps=30 --max-runtime 3600
uv run --group aws python -m hrc_slm.train logs hrc-slm-qwen35-9b-smoke --profile PROFILE --region us-west-2
# A2. PAID full run (only after A1 passes the checklist)
uv run --group aws python -m hrc_slm.train sagemaker --bucket BUCKET --role-arn ROLE --profile PROFILE \
  --region us-west-2 --instance ml.g6e.2xlarge --job-name hrc-slm-qwen35-9b-v2 --data-dir data/sft_v2 \
  --hp config=configs/qwen3.5-9b.yaml --max-runtime 36000
# A3. PAID deploy + eval (endpoint name contains "tuned" for the cost script), then teardown
MERGED=s3://BUCKET/hrc-slm/models/hrc-slm-qwen35-9b-v2/output/model/merged/
uv run --group aws python -m hrc_slm.serve deploy --endpoint hrc-slm-tuned-qwen35 --model qwen3.5-9b \
  --model-s3 $MERGED --role-arn ROLE --profile PROFILE --region us-west-2 --max-instances 1
uv run --group aws python -m hrc_slm.serve smoke --endpoint hrc-slm-tuned-qwen35 --model qwen3.5-9b \
  --profile PROFILE --region us-west-2   # exit 0 = template, sampling and tool parsing work
uv run python -m hrc_slm.serve invoke "What is our grocery budget?" --endpoint hrc-slm-tuned-qwen35
# then the same eval commands as v2 (retrain-v2.md step 5 and the agent test/held-out runs) with
#   --arm sagemaker:hrc-slm-tuned-qwen35 ; finally:
uv run python -m hrc_slm.serve teardown --endpoint hrc-slm-tuned-qwen35
```

The training quota for ml.g6e.2xlarge is separate from the ml.g6e.xlarge one that v2b uses, so A1/A2 can start
while v2b runs (same L40S 48 GB GPU; g6e.xlarge is $0.19/h cheaper once free).

**Estimate.** Steps = training texts / 16 (logged as `train=`). The per-query render cuts agent texts from one per
assistant turn to one per user query, so expect fewer steps than v2 at a similar length per text. Time = A1 s/step
x steps: {{QWEN35_SPS}} s x {{QWEN35_STEPS}} steps. Rough range before measuring: 5 to 9 h, **$14 to $25** at $2.80/h.
Serving + eval on ml.g5.2xlarge: about 2.5 h, **about $4** (v1: 8k synthetic p50 1.2 s at concurrency 8; agent sets
about 8 s/task serial). Total **about $20 to $30**; suggested cap $35.

**Go/no-go (A1 log, before A2):**
- [ ] imports work on the training image (Unsloth + transformers v5 on torch 2.10 / py313 / cu130); otherwise
      `--image huggingface-pytorch-training:2.11.0-transformers5.13.1-cu130-amzn2023` (unverified too)
- [ ] `train=` / `dev=` counts printed, `dropped_too_long` a few dozen at most, no "response marker" ValueError
- [ ] one rendered sample's label mask covers only assistant turns of the last query (+ `<|im_end|>`)
- [ ] no OOM at 16k; if OOM: `--hp max_seq_length=12288` (new job name)
- [ ] s/step x steps fits `--max-runtime` 10 h and the cap; checkpoints appear in S3 every 200 steps
- [ ] after A2: `merged/` has `config.json` + tokenizer (Unsloth saves a VLM checkpoint; vision weights may be included,
      the endpoint skips them with `OPTION_LANGUAGE_MODEL_ONLY`)

**Go/no-go (A3 deploy):** endpoint InService; `invoke` returns no `<think>` warning; a tool question returns parsed
`tool_calls` (not XML in content). If the container rejects `OPTION_LANGUAGE_MODEL_ONLY`, remove it from
`QWEN35_ENV`; if it runs out of memory on the A10G, redeploy on ml.g6e.xlarge (`instance="ml.g6e.xlarge"`, $2.61/h).

**Risks.** Unsloth/transformers v5 on the DLC image; VLM checkpoint loaded through `FastLanguageModel` returns a
`Qwen3VLProcessor`, not a tokenizer (first smoke run, us-west-2, failed on `convert_tokens_to_ids`): `train.text_tokenizer_for_training`
now hands `processor.tokenizer` to rendering, label masking and the trainer, copies the chat template if only the
processor has it, sets a missing pad token to EOS, and `save_artifacts` also writes the processor files next to the
adapter and merged weights; Unsloth may still pick a vision data collator for a VLM model (watch the first steps); Gated DeltaNet Triton kernels compile slowly on
first use; only the 7 standard projections get LoRA (the linear-attention projections are frozen, as in Unsloth's
recipe); LMI has no first-party note for Qwen3.5 (vLLM 0.33 is far above the required 0.17).

## B. Qwen4-35B-A3B FP8, untuned reference arm (reasoning off and low)

Bring-your-own image: `vllm/vllm-openai:qwen4` (Docker Hub, index digest
`sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286`, pushed 2026-12-04, amd64 9.7 GB) plus an
entrypoint following the AWS vLLM DLC convention. vLLM itself serves SageMaker's `/ping` and `/invocations`
(`vllm/entrypoints/serve/sagemaker/api_router.py`); vLLM's own `examples/deployment/sagemaker-entrypoint.sh` passes
`--flag true` for boolean flags, which is why this one maps `true` to a bare flag.

```dockerfile
# deploy/byo-vllm-qwen4/Dockerfile (build context also holds sagemaker-entrypoint.sh)
FROM vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286
COPY --chmod=755 sagemaker-entrypoint.sh /usr/local/bin/sagemaker-entrypoint.sh
ENTRYPOINT ["/usr/local/bin/sagemaker-entrypoint.sh"]
```

```bash
#!/bin/bash
# sagemaker-entrypoint.sh: SageMaker runs "<image> serve"; serve on 8080 with SM_VLLM_<NAME> -> --<name> flags.
set -euo pipefail
args=()
while IFS='=' read -r key value; do
  [ "$key" = SM_VLLM_MODEL ] && continue
  flag="--$(echo "${key#SM_VLLM_}" | tr '[:upper:]_' '[:lower:]-')"
  if [ "$value" = true ]; then args+=("$flag"); elif [ "$value" != false ]; then args+=("$flag" "$value"); fi
done < <(env | grep '^SM_VLLM_')
exec vllm serve "${SM_VLLM_MODEL:-/opt/ml/model}" --host 0.0.0.0 --port 8080 "${args[@]}"
```

```bash
# B1. ECR repo + push (creates an AWS resource; ECR storage about $1/month for 10 GB). No RUN step, so no emulation.
ACCOUNT=$(aws sts get-caller-identity --query Account --output text --profile PROFILE)
aws ecr create-repository --repository-name hrc-slm-vllm --region us-west-2 --profile PROFILE \
  --tags Key=project,Value=hrc-slm
aws ecr get-login-password --region us-west-2 --profile PROFILE | \
  docker login --username AWS --password-stdin $ACCOUNT.dkr.ecr.us-west-2.amazonaws.com
# SageMaker rejects OCI image indexes: push a Docker v2 manifest, no provenance/SBOM attestations.
docker buildx build --platform linux/amd64 --provenance=false --sbom=false \
  --output type=image,name=$ACCOUNT.dkr.ecr.us-west-2.amazonaws.com/hrc-slm-vllm:qwen4,push=true,oci-mediatypes=false \
  deploy/byo-vllm-qwen4
# B2. PAID deploy on ml.p5.4xlarge ($7.912/h; weights pulled from the Hub at startup, revision pinned)
uv run --group aws python -m hrc_slm.serve deploy --endpoint hrc-slm-qwen4-ref --model qwen4-35b-a3b \
  --account $ACCOUNT --role-arn ROLE --profile PROFILE --region us-west-2 --max-instances 1
uv run --group aws python -m hrc_slm.serve smoke --endpoint hrc-slm-qwen4-ref --model qwen4-35b-a3b \
  --profile PROFILE --region us-west-2
uv run --group aws python -m hrc_slm.serve smoke --endpoint hrc-slm-qwen4-ref --model qwen4-35b-a3b \
  --reasoning low --profile PROFILE --region us-west-2
# B3. PAID evals: same rows as every other arm, two arms on one endpoint:
#   sagemaker:hrc-slm-qwen4-ref?instance=ml.p5.4xlarge              (reasoning off)
#   sagemaker:hrc-slm-qwen4-ref?instance=ml.p5.4xlarge&reasoning=low
#   synthetic 8k, golden (results/private), agent test, agent held-out. Then, in the same script:
uv run python -m hrc_slm.serve teardown --endpoint hrc-slm-qwen4-ref
```

The endpoint name must **not** contain "tuned" (it is an untuned reference). Do not set the Hub token or network
isolation: the container downloads about 60 GB from the Hub, which needs outbound internet (the default for an
endpoint without a VPC config).

**Estimate.** Startup 30 to 45 min (9.7 GB image, about 60 GB of weights, FlashInfer JIT on first start). Reasoning off:
synthetic 8k + golden about 0.5 h, agent sets about 1 to 1.5 h (3B active on an H100 should decode faster than the
8B on an A10G). Reasoning low: thinking tokens multiply generation, assume 2 to 3x. Total about 4 to 6 h, **$32 to $48**;
suggested cap $50 with a cost watcher and teardown in the same script. If the cap is tight, run low effort on the
agent sets and golden only. Measured: {{QWEN4_HOURS}} h, {{QWEN4_COST}}.

**Go/no-go:**
- [ ] v2 eval finished and its endpoint torn down (p5 is a separate quota, but one paid step at a time)
- [ ] image pushed; entrypoint checked with `bash -n` (it was dry-run offline: `SM_VLLM_*` env -> `vllm serve` flags)
- [ ] after B2: CloudWatch shows the model loaded with the pinned revision, `max_model_len 16384`, no NVFP4 KV error
      (fallback: `SM_VLLM_KV_CACHE_DTYPE=fp8` in `QWEN4_ENV`, redeploy)
- [ ] one `invoke` with reasoning off returns no reasoning text; one with low returns `reasoning_content` separate from
      `content`; one tool question returns parsed `tool_calls`
- [ ] eval arms report cost (pricing entry for ml.p5.4xlarge added)

**Risks.** vLLM 0.36 is unreleased (image built from nightly); NVFP4 KV cache on Hopper is per the recipe but untested
by us; `trust_remote_code` runs repo code (pinned to a reviewed revision, official repo only, decision 7); greedy
categorize at reasoning low may loop (card recommends temp 1.0 for thinking; we keep our lane sampling for a fair
comparison and the 4096 token cap bounds a loop); host RAM for the n-gram table (20.5 GB of 256 GiB) is fine.
Cost story: at $7.91/h the endpoint costs 5.2x a g5.2xlarge, so even if untuned Qwen4 matches Claude on the agent lane,
the self-hosted cost advantage needs high utilization; the cost curve should show the break-even.

**Decision after B3 (decision 8):** Qwen4 replaces Qwen3.5-9B as the fine-tune candidate only if untuned it is already
close to Claude on the agent lane. Fine-tuning it would need training on ml.g6e.12xlarge (4x L40S; p4d/p5 training
quota is 0) with FP8 or NF4 LoRA and Unsloth's layer offload; not prepared here.
