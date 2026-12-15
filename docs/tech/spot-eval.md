# Spot eval: evaluate inside a training job

Offline evals (agent test, held-out, probes, golden, synthetic, Misata) can run inside a SageMaker **spot training job**
instead of a real-time endpoint (operator decision D12, 2026-12-15). SageMaker hosting has no spot and endpoint GPU
capacity is what blocked the 2026-12-14/15 evals; managed spot training got a GPU in about 5 minutes. Only our own
tuned models are in scope here (Claude / Bedrock baselines keep using `python -m hrc_slm.eval` directly). The live demo
still needs a real-time endpoint ([production.md](production.md)).

Code: `hrc_slm/eval/spot_eval.py` (launcher, runs on the Mac), `hrc_slm/eval/spot_eval_job.py` (runs in the container),
`tests/test_spot_eval.py` (offline).

## Run it

```bash
# 1. dry run: prints the CreateTrainingJob request and the worst-case cost; no AWS call
uv run python -m hrc_slm.eval.spot_eval launch --dry-run --region us-west-2 --bucket BUCKET \
  --model-s3 s3://BUCKET/hrc-slm/models/JOB/output/model/merged/ --name hrc-slm-tuned-qwen35-v31 \
  --sets agent_test,agent_heldout,probes_locked --instance ml.g7e.2xlarge --spot

# 2. smoke (first 5 tasks per set; files are named ..._limit5.json so they never pass for a full run)
AWS_PROFILE=llm_class uv run --group aws python -m hrc_slm.eval.spot_eval launch ... --limit 5 --sets agent_test

# 3. the real run: same command without --dry-run / --limit (needs HRC_SLM_ROLE_ARN or --role-arn)
# 4. poll, then pull the files into results/
uv run --group aws python -m hrc_slm.eval.spot_eval status --job JOB
uv run --group aws python -m hrc_slm.eval.spot_eval fetch --job JOB              # into results/; never overwrites
uv run --group aws python -m hrc_slm.eval.spot_eval fetch --job JOB --checkpoints   # failed or stopped job
```

- `--name` is the arm name: results are `agent_sagemaker-<name>_<runid>.json`, exactly the names and JSON an endpoint
  run writes, so the report scripts read them unchanged. Choose a name that is not taken (result files are never
  overwritten).
- Sets (`--sets`): `agent_test`, `agent_heldout`, `probes_dev`, `probes_locked`, `synth`, `golden`, `misata`. Run ids and
  folders are the recorded ones (`test_v3` and `test_heldout_v3` in `results/v3/`, `probes-v3-*-v3` in `results/`,
  `full8k`, `golden2` in `results/private/`, `misata1` in `results/external/`). Agent sets run pipeline v3, 8 steps,
  concurrency 4 (override with `--concurrency`).
- `golden` is real household data: the launcher refuses it (it would be stored in S3). Run golden against an endpoint as before.
- The model prefix must be in the job's region and bucket region. The launcher uploads the code tarball and only the
  data files the chosen sets need; `fetch` also saves `spot_eval_summary_<job>.json` (per-set status, seconds).
- Teardown: nothing to tear down. The job ends by itself; `--max-runtime` (default 7,200 s) is the hard cost cap, and
  with `--spot` the max wait is twice that. Clean the S3 inputs with
  `aws s3 rm --recursive s3://BUCKET/hrc-slm/eval-code/JOB/ ` (and `eval-data`, `eval-checkpoints`) when done.

## How it works

1. The launcher uploads `sourcedir.tar.gz` (`hrc_slm/` plus `scripts/patch_chat_template.py`) and the eval data, then calls
   `create_training_job` with three input channels: `model` (the merged model prefix), `code`, `evalsets`.
2. The container entrypoint (`ContainerEntrypoint`, bash) untars the code and runs `python3 -m hrc_slm.eval.spot_eval_job`.
3. The job writes the chat template with thinking defaulting to off (the same patch as `scripts/patch_chat_template.py`;
   it stops if the template has no Qwen3 thinking branch) and starts
   `vllm.entrypoints.openai.api_server` on 127.0.0.1:8080 with the **endpoint profile's settings**:
   `hrc_slm.serve.sagemaker.PROFILES[--model]` plus the per-instance overrides, translated (`OPTION_*` / `SM_VLLM_*` to
   flags): for `qwen3.5-9b` that is `--tool-call-parser qwen3_coder --enable-auto-tool-choice --dtype bfloat16
   --max-model-len 16384 --language-model-only --tensor-parallel-size 1`, plus `--enforce-eager` and 0.95 memory only
   on the 24 GB cards.
4. The eval runs through the **same arm and client as the endpoint runs**: `SageMakerArm` with `SageMakerChatClient`, whose
   transport is swapped (the existing `runtime=` seam) for `LocalRuntime`, which POSTs the identical JSON body to
   localhost. Sampling per lane, the 16k context guard, retries, XML tool-call normalization and the pipeline-v3 agent
   loop are therefore unchanged code, and the arm name keeps the `sagemaker:` prefix so file names match.
5. Results are written to `/opt/ml/checkpoints/results/` (synced to S3 while the job runs) and copied to
   `/opt/ml/model/results/` at the end. On a spot interruption the job restarts with the checkpoint restored and skips
   every set whose file is complete (an empty file from a cut-off agent run is deleted and the set re-run). A set that
   fails is recorded in the summary and the exit code is 1, but the other sets' files are kept.

`cost_usd` inside the result files is GPU seconds times the hourly price in `hrc_slm.pricing` (the same method as the
endpoint runs, so cost per 1k tasks stays comparable), not the spot bill. An instance missing from that table
(`ml.g7e.2xlarge`) is priced with `--price-per-hour`, defaulting to the spot price billed on the 9B v3 training job
($4.20/h).

## Which image, and why

| Option | Verdict |
|---|---|
| **AWS vLLM DLC** `vllm:0.35.0-gpu-py314-cu132-ubuntu24.04-sagemaker`, entrypoint overridden (chosen) | vLLM is already installed and is the image the gemma4 and minicpm5 profiles serve on, so no pip at startup. CUDA 13 matches the Blackwell g7e. Training jobs let `ContainerEntrypoint` / `ContainerArguments` replace the image's serving entrypoint, and the code arrives by an input channel, so no custom image or ECR push is needed. |
| LMI image `djl-inference:0.40.0-lmi31.0.0-cu130` (what the endpoints run) | Closest to the recorded endpoint results (vLLM 0.33), but it is built around DJLServing; starting bare vLLM from it is unproven. Keep as the fallback: `--image djl-inference:0.40.0-lmi31.0.0-cu130`. |
| Training DLC `pytorch-training:2.10.0-...` + `pip install vllm` | Needs a multi-GB pip install on every job and risks a torch/CUDA mismatch with torch 2.10 / cu130. Rejected. |
| Own image in ECR | Most controllable, but a build and push cycle for no gain over the DLC. Only if the DLC fails. |

**UNVERIFIED (no AWS call was possible when this was written):** that the vLLM DLC's `python3` and bash are on the PATH
in a training job, that it accepts the entrypoint override, that its CUDA 13.2 userland runs on the g7e/g6e host
driver, and that vLLM 0.35 loads Qwen3.5 with `--language-model-only`. The dry run and 25 offline tests check the
request, the flags, the transport, resume and fetch, not the container. Before trusting a number, run `--limit 5` once,
then run `agent_test` on the 9B v3 model and compare with the endpoint result
`results/v3/agent_sagemaker-hrc-slm-tuned-qwen35-v3_test_v3.json` (96.3%): a different vLLM build (0.35 here, 0.33 on
LMI) must not be a hidden variable in the v3.1 comparison.

## Cost per run (estimate)

Billed seconds = instance start to finish: model download (about 19 GB, File mode), vLLM load, the eval. Provisioning
before that is not billed; spot waiting is not billed.

| Item | Basis | Estimate |
|---|---|---|
| Fixed: download + vLLM load | 19 GB from S3 plus load and CUDA graph capture; no measurement yet | 10 to 15 min |
| Agent sets: `agent_test` 300, `agent_heldout` 300, `probes_locked` 110 tasks (710 tasks, `probes_dev` adds 40) | The recorded g5.2xlarge eager runs took p50 about 10 s per task at concurrency 4 (about 30 min for 710); CUDA graphs on L40S / Blackwell should be 2 to 3 times faster | 12 to 25 min |
| Categorize sets (`synth` 8,000, `golden` 1,237, `misata` 2,000) | Short replies (128 tokens max), concurrency 8 | 15 to 30 min together |

| Run | Billable time | On `ml.g7e.2xlarge` spot ($4.20/h) | On `ml.g6e.xlarge` ($2.61/h, little spot discount) |
|---|---|---|---|
| Agent sets only (the v3.1 re-run) | 25 to 40 min | **about $1.75 to $2.80** | about $1.10 to $1.75 |
| All seven sets | 40 to 70 min | about $2.80 to $4.90 | about $1.75 to $3.00 |
| Hard cap (`--max-runtime` 7,200 s) | 2 h | $8.40 | $5.22 |

For comparison, an endpoint eval was about 1.1 to 1.3 h on `ml.g5.2xlarge` at $1.52/h (about $1.70 to $2). So the dollar
saving is small for one model; the gain is that spot capacity was available when the endpoints were not, there is no
deploy/teardown to forget (no idle billing after a failed script), and the endpoint-hours of the 4-region fallback go
away. Replace these estimates with the billable seconds of the first real run (`status` prints
`BillableTimeInSeconds`) and put the measured number in [costs.md](costs.md).

## Secrets

None are used or passed: the job role is the existing SageMaker execution role, the container makes no AWS or
Bedrock call (it talks to localhost), and the job arguments hold only the arm name, serving profile, instance and set
names. The model and eval data come from the S3 input channels.
