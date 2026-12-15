# MiniCPM5-15B-A2.5B untuned reference (replaces the Qwen4-35B-A3B reference)

Operator, 2026-12-14: "Can we not look at different models?" and D7 "Use MiniCPM5-15B-A2.5B as the reference instead". The Qwen4
reference never got GPU capacity (about 10 failures, [qwen4-reference.md](qwen4-reference.md)); this one is a 30 GB model that fits
a single L40S. Everything here was prepared offline on 2026-12-14 from the Hugging Face model card, `config.json`,
`chat_template.jinja`, the Hub API and the repo; no weights were downloaded and nothing paid was run. Items marked UNVERIFIED have
never touched a live container.

## Facts from the card and config

| | |
|---|---|
| Model | `openbmb/MiniCPM5-15B-A2.5B`, revision `060a32668a2363f99451509bac436c103e7c5268` (2026-12-14), not gated |
| Architecture | `MiniCPM5MoEForCausalLM` (`minicpm5_moe`), native in transformers 5.25+ and vLLM: no `trust_remote_code`. 28 layers (layer 0 dense, 27 MoE), 160 routed experts, 16 routed + 1 shared active, hidden 2048, 32 Q / 2 KV heads, head dim 128, vocab 130,560 |
| Size | 15.0B parameters bf16, 6 safetensors shards = **30.0 GB**; 2.5B active per token |
| Licence | Apache-2.0 |
| Context | 524,288 (we serve 16,384 like every other profile) |
| Tool calls | XML: `<function name="f"><param name="k">v</param></function>`, values with `<`, `&` or newlines in CDATA. Tool results come back in a user turn as `<tool_response>`. vLLM and SGLang: `--enable-auto-tool-choice --tool-call-parser minicpm5` |
| Thinking | on by default; `enable_thinking=false` in the template (our `CHAT_TEMPLATE_KWARGS`) ends the prompt in `<think>\n\n</think>\n\n`, the Qwen3.5 shape. Card pairs it with `--reasoning-parser qwen3`; we omit it (as for Qwen3.5 and Gemma) and add it only if a smoke reply shows think text in `content` |
| Vendor numbers | BFCL v4 65.1; tau3 Banking 27.6, Telecom 96.9, Airline 86.0, Retail 81.6 (vendor harness, not ours) |
| Runtimes named on the card | vLLM >= 0.35.0, SGLang main (PRs 52071/52072, no release), transformers >= 5.25.0, llama.cpp >= b12847, an MLX 4-bit repo for MLX-VLM |

## Which container

- **LMI 31 (`djl-inference:0.40.0-lmi31.0.0-cu130`) cannot serve it.** It carries vLLM 0.33 and the card's floor is 0.35.0.
- **The AWS vLLM DLC `vllm:0.35.0-gpu-py314-cu132-ubuntu24.04-sagemaker`** meets the floor and is the image the Gemma-4 profile
  already uses (`MINICPM5_DLC_REPO_TAG = GEMMA4_DLC_REPO_TAG`), same `SM_VLLM_<NAME>` env convention. UNVERIFIED: that this build
  ships the `minicpm5` parser and the model class, and that its entrypoint accepts a Hub id in `SM_VLLM_MODEL` (the Qwen4 entrypoint
  does; the DLC's was never exercised with one).
- **Fallback: bring your own** (`deploy/byo-vllm-*` pattern). Copy `deploy/byo-vllm-gemma4/Dockerfile`, change the `FROM` to a
  digest-pinned `vllm/vllm-openai` tag that is >= 0.35.0 (pick and pin the digest at build time; none was chosen here because
  none could be pulled offline), keep the shared entrypoint, and pass `--image`. Only do this if the smoke fails on the DLC.

## Memory fit

KV cache is tiny (28 layers x 2 KV heads x 128 x 2 (K,V) x 2 bytes = 28 KB per token, 0.46 GB for a full 16k sequence), so weights decide.

| Instance | GPU | Weights | Verdict | Hosting $/h |
|---|---|---|---|---|
| **ml.g6e.xlarge** (default, `minicpm5-15b-a2.5b`) | L40S 48 GB | bf16 30 GB | fits, about 13 GB for KV at 0.9 utilization | 2.6054 (verified, `pricing.py`) |
| ml.g6e.2xlarge (same GPU, more RAM) | L40S 48 GB | bf16 30 GB | fits; pool fallback | 2.8026 |
| ml.g5.2xlarge (`minicpm5-15b-a2.5b-fp8`) | A10G 24 GB | online FP8 about 15 GB, eager, 0.95 | probably fits; UNVERIFIED that fused-MoE takes online FP8 on Ampere (weight-only Marlin). A different model's score: label it | 1.52 |
| g7-class (for example `ml.g7e.*`, 96 GB Blackwell) | | bf16 | would fit; **no price in `hrc_slm/pricing.py`** and the DLC's Blackwell support is unchecked, so `cost_gpu` raises. Add a Price List API figure before putting one in the pool | not verified |

bf16 is the headline arm; do not mix FP8 into it.

## What is implemented (offline, `tests/test_bakeoff_models.py`)

- `PROFILES["minicpm5-15b-a2.5b"]` (ml.g6e.xlarge, bf16, Hub weights at the pinned revision, `needs_model_s3=False`, 3000 s startup budget),
  `"minicpm5-15b-a2.5b-fp8"` (ml.g5.2xlarge) in `hrc_slm/serve/sagemaker.py`. The client's XML text fallback is Qwen-shaped, so
  `tool_format_for` stays "hermes": this arm relies on vLLM's parser (a test pins that).
- No S3 model copy per region: the container downloads from the Hub, so a new region needs nothing staged.

## Run (PAID, needs the operator's go for each region attempt; one environment at a time)

```bash
# Pool in preference order. Add a g7 type only after its price is in pricing.py. Regions in order: us-west-2, us-east-1,
# us-east-2, ca-central-1 (Montreal came up on 2026-12-14; startup 12.3 min there with a staged model, expect 20 to 30 here).
REGION=us-west-2; EP=hrc-slm-minicpm5-ref
uv run --group aws python -m hrc_slm.serve deploy --endpoint $EP --model minicpm5-15b-a2.5b \
  --account ACCOUNT --role-arn ROLE_ARN --profile PROFILE --region $REGION --max-instances 1 \
  --instance-pool ml.g6e.xlarge,ml.g6e.2xlarge --provision-timeout 1800
jq .instance deploy/records/$EP.json          # which type came up (drives the price)
uv run --group aws python -m hrc_slm.serve smoke --endpoint $EP --model minicpm5-15b-a2.5b --profile PROFILE --region $REGION
# smoke must show tool_calls (parser works) and no think text in content; if think text: add SM_VLLM_REASONING_PARSER=qwen3.

ARM="sagemaker:$EP?model=minicpm5-15b-a2.5b&region=$REGION"      # instance comes from the deploy record
uv run --group aws python -m hrc_slm.eval categorize --arm "$ARM" --data data/synth/test.jsonl --runid full8k --concurrency 8
uv run --group aws python -m hrc_slm.eval categorize --arm "$ARM" --data data/private/golden.jsonl --out-dir results/private --runid golden2 --concurrency 8
uv run --group aws python -m hrc_slm.eval agent --arm "$ARM" --tasks data/agent/tasks_test.jsonl --concurrency 4 --runid test3
uv run --group aws python -m hrc_slm.eval agent --arm "$ARM" --tasks data/agent/tasks_test_heldout.jsonl --concurrency 4 --runid heldout1
# v3 pipeline + probes (own out-dir, next to the v2 rows), as scripts/runners/eval_pipeline_v3_qwen.sh and eval_probes_v3_dev.sh do:
uv run --group aws python -m hrc_slm.eval agent --arm "$ARM" --pipeline v3 --tasks data/agent/tasks_test.jsonl --out-dir results/v3 --runid test_v3 --concurrency 4

# TEARDOWN (same session; deletes endpoint, config, model). Then list what is still running.
uv run --group aws python -m hrc_slm.serve teardown --endpoint $EP --profile PROFILE --region $REGION
aws sagemaker list-endpoints --region $REGION --profile PROFILE
```

`scripts/runners/eval_ep.sh REGION ENDPOINT "DEPLOY_ARGS" "ARM"` wraps deploy, smoke, evals and a teardown trap with credential-expiry
cutoffs and is the safer way to run it unattended. Record the startup time in `deploy/startup-times.jsonl`.

## Cost estimate (extrapolated, not measured)

Startup 20 to 40 min (30 GB Hub download + load, no per-region copy) + the Qwen3.5 eval's 71 min scaled for 2.5B active on an L40S
(similar or faster decode) + about 15 min for the v3 and probe runs = **2 to 2.5 h x $2.6054 = $5 to $6.5**; $2.8026/h if the pool lands
on g6e.2xlarge. A capacity retry costs nothing until InService. Suggested cap **$10**. For comparison the Qwen4 reference was estimated at $52 to $113.

## Open risks

1. DLC 0.35.0 lacks the `minicpm5` parser or the model class (smoke catches it before any eval; fall back to BYO).
2. The v2 tool descriptions and system prompt were written for the Qwen-trained models; an untuned reference gets the same text, which is the point of a reference, but report it as such.
3. Same g6e capacity problem as 2026-12-14: pool plus four regions is the mitigation; g5.2xlarge FP8 is the last resort and a different model.
