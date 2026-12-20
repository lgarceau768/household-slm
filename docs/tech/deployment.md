# Deployment

The merged bf16 model (Qwen3.5-9B v3.1) is served from a SageMaker real-time endpoint on the AWS Large Model Inference (LMI, DJL Serving)
container with the vLLM backend. Ways to create it: `uv run hrc-demo up|status|down` (the demo endpoint `hrc-slm-demo`, multi-region InstancePools pool, v3.1 weights; `hrc_slm/demo_cli.py`), the boto3 CLI (`hrc_slm/serve/sagemaker.py`, used
for every eval) and Terraform (`infra/`). Step-by-step operator commands: [../RUNBOOK.md](../RUNBOOK.md) steps 8,
9 and 11. Sources and confidence for every AWS fact: [../aws-facts.md](../aws-facts.md).

> The demo runs as a full stack (CloudFront, ALB, Fargate, EFS in front of this endpoint, endpoint in any North-American region through InstancePools): [production.md](production.md). This page covers the endpoint itself. The current model is Qwen3.5-9B v3.1 (`--model qwen3.5-9b`, vLLM `qwen3_coder` parser, bf16, eager mode, 0.95 GPU memory utilization); the profile table below shows both profiles, and the recorded 2026-12-20 endpoint is `deploy/records/hrc-slm-demo.json`. The `qwen3-8b` profile (hermes parser, fp16) is the history of v1 and v2 and is still the CLI's default `--model`, so always pass `--model qwen3.5-9b`.

## What gets created

| Piece | Value | Source |
|---|---|---|
| Image | `763104351884.dkr.ecr.<region>.amazonaws.com/djl-inference:0.40.0-lmi31.0.0-cu130` (DJL 0.40, LMI 31, vLLM 0.33) | `LMI_IMAGE_TAG` |
| Model data | the training job's `.../output/model/merged/` prefix, `S3DataType S3Prefix`, `CompressionType None` (no tarball, no re-upload) | `model_request` |
| Container env, Qwen3.5-9B (current) | `HF_MODEL_ID=/opt/ml/model`, `OPTION_ROLLING_BATCH=vllm`, `OPTION_MAX_MODEL_LEN=16384`, `OPTION_ENABLE_AUTO_TOOL_CHOICE=true`, `OPTION_TOOL_CALL_PARSER=qwen3_coder`, `OPTION_DTYPE=bf16`, `TENSOR_PARALLEL_DEGREE=1`, `OPTION_LANGUAGE_MODEL_ONLY=true` (the recorded endpoint also sets `OPTION_ENFORCE_EAGER=true`, `OPTION_GPU_MEMORY_UTILIZATION=0.95`) | `QWEN35_ENV` |
| Container env, Qwen3-8B (history) | the same with `OPTION_TOOL_CALL_PARSER=hermes` and `OPTION_DTYPE=fp16` | `CONTAINER_ENV` |
| Instance | `ml.g5.2xlarge` (1 x A10G 24 GB), 1 initial instance; `hrc-demo up` uses an InstancePools list (g5.2xlarge, g6.2xlarge, g5.4xlarge, g6e.xlarge, g6e.2xlarge) across North-American regions | `DEFAULT_INSTANCE`, [production.md](production.md) |
| Timeouts | 1,800 s model download and container startup health check | `DeployConfig` |
| Autoscaling (default mode) | target tracking on `SageMakerVariantInvocationsPerInstance` = 10, 1 to `--max-instances` (CLI default 2, Terraform default 1), scale-in cooldown 600 s, scale-out 120 s | `configure_autoscaling` |
| Alarms | `<ep>-5xx-errors` (any 5XX in 5 min), `<ep>-latency-p95` (ModelLatency p95 > 30 s for 15 min), `<ep>-no-invocations` (none for 3 h: it is billing while idle); optional SNS via `--alarm-sns` | `put_alarms` |
| Data capture | never configured (bodies contain household data) | |
| Tags | `project=hrc-slm` on every resource | |
| Deploy record | `deploy/records/<endpoint>.json` (image, env, names, scaling, alarms) | `write_record` |

Names derive from the endpoint: `<ep>-model`, `<ep>-config`, `<ep>-ic`, and the alarm names above.

**Why 16k context.** Agent prompts grow with tool results. One prompt of 8,293 tokens hit the earlier 8,192 limit and
LMI's rolling batch never recovered (every later request failed). 16,384 fit Qwen3-8B fp16 on one A10G (about 2.4 GB KV
cache per full-length sequence); Qwen3.5-9B bf16 needed eager vLLM at 0.95 utilization to fit the 24 GB A10G, and the client refuses prompts that would not fit ([api.md](api.md)).

**Why no reasoning parser.** `OPTION_ENABLE_REASONING` / `OPTION_REASONING_PARSER` stay unset (a test pins this): with a
reasoning parser, tool calls were reported landing in `content` as raw text. Thinking is off anyway: LMI does
not forward `chat_template_kwargs`, so `scripts/patch_chat_template.py` makes the merged model's own chat template
default to thinking off (it keeps the originals as `*.orig`; `enable_thinking=true` still turns thinking on).

### Scale-to-zero mode (`--scale-to-zero`, boto3 only)

An inference-component endpoint: `ManagedInstanceScaling` 0 to `--max-instances`, least-outstanding-requests routing, an
inference component `<ep>-ic` (1 GPU, 16 GB minimum memory, 1 copy), target tracking on concurrent requests per copy = 4,
and a step policy driven by an alarm on `NoCapacityInvocationFailures` to scale from 0 to 1 copy. When idle the GPU is
released; the first request after that fails until a copy is back (minutes), so callers retry. Address it as
`sagemaker:<ep>@<ep>-ic` in the eval. Not used for the evals so far.

## Boto3 CLI

```bash
# the demo endpoint: tries the regions in order, copies the model where missing, records the region it landed in
uv run hrc-demo up        # about 13 minutes; $1.52 to $2.80 an hour while up
uv run hrc-demo status
uv run hrc-demo down      # always, in the same session

# the same thing by hand (an evaluation endpoint for v3.1)
MERGED=s3://BUCKET/hrc-slm/models/hrc-slm-qwen35-9b-v31s/output/model/merged/
uv run python scripts/patch_chat_template.py $MERGED      # thinking off by default in the served template (required)
uv run python -m hrc_slm.serve package --model-dir $MERGED --endpoint hrc-slm-tuned-v31   # checks config.json is there
uv run python -m hrc_slm.serve deploy --model qwen3.5-9b --endpoint hrc-slm-tuned-v31 --model-s3 $MERGED --role-arn ROLE --max-instances 1
uv run python -m hrc_slm.serve status --endpoint hrc-slm-tuned-v31
uv run python -m hrc_slm.serve smoke --model qwen3.5-9b --endpoint hrc-slm-tuned-v31   # one categorize + one agent task; exit 0 = pipeline OK
uv run python -m hrc_slm.serve invoke "How much did we spend on groceries last month?" --endpoint hrc-slm-tuned-v31
uv run python -m hrc_slm.serve teardown --endpoint hrc-slm-tuned-v31
```

Every subcommand takes `--endpoint` (default `hrc-slm-qwen3-8b`, a legacy name; `hrc-demo` uses `hrc-slm-demo`), `--profile` and `--region` (argument, then
`AWS_REGION`, then us-east-1). `deploy` also takes `--instance`, `--role-arn` (or env
`HRC_SLM_SAGEMAKER_ROLE_ARN` / `HRC_SLM_ROLE_ARN`), `--scale-to-zero`, `--alarm-sns`, `--max-instances`, `--no-wait`.
`package --model-dir <local dir> --s3-prefix s3://...` uploads a local merged model instead.

- `deploy` **refuses to touch an existing endpoint**, checks that the S3 prefix holds `config.json`, waits for
  InService, then adds autoscaling and alarms and writes the record. Expect 10-25 minutes; the v1 eval endpoint sat in
  Creating for about 25 minutes.
- Use `--max-instances 1` for evals: concurrent eval load otherwise scales out to a second GPU that bills until scale-in.
- Keep "tuned" in the endpoint name: `scripts/cost_curve.py --selfhosted tuned` finds the self-hosted arm by substring.
- `teardown` deletes scaling policies and targets, alarms, the inference component (waiting for it), endpoint, config
  and model, ignoring pieces that are already gone. S3 artifacts remain.

The execution role (trust `sagemaker.amazonaws.com`; read only the merged prefix, pull the LMI image, write logs, put
metrics; no S3 write) is described in `deploy/iam/execution-role.md`. The code never creates roles except through
Terraform.

## Terraform (`infra/`)

Creates the same default-mode resources with the same names, plus the IAM role, the caller invoke policy and an optional
AWS Budgets alarm. `tests/test_infra.py` fails if the container env, image tag, instance type or max-instances default
drift from `sagemaker.py`.

```bash
cd infra && export AWS_PROFILE=llm_class
cp terraform.tfvars.example terraform.tfvars      # gitignored
terraform init && terraform plan
terraform apply                                   # IAM (+ budget) only: create_endpoint defaults to false
terraform apply -var create_endpoint=true         # billable endpoint
terraform destroy                                 # or apply -var create_endpoint=false to keep IAM
```

Defaults: region us-west-2 (where the artifact bucket and training capacity are), `endpoint_name` `hrc-slm-qwen3-8b` (legacy name),
`max_instances` 1, `model_s3_key` pointing at the v3.1 merged model (`hrc-slm-qwen35-9b-v31s`), container env chosen by `model_profile` (default `qwen3.5-9b`: `qwen3_coder` parser, bf16, eager vLLM; `qwen3-8b` selects the old hermes / fp16 env; `tests/test_infra.py` pins both to `sagemaker.py`). The multi-region InstancePools endpoint is created by `hrc-demo`, not by this Terraform. Never manage the
same endpoint name with both Terraform and the boto3 CLI; tear down with the tool that created it. State is local and
gitignored (`backend.tf.example` for remote state).

## Cost watch and teardown discipline

```bash
AWS_PROFILE=llm_class uv run --group aws python scripts/aws_cost_watch.py [--json]
```

Read-only. Lists every live billable resource in us-east-1 and us-west-2 (endpoints with recent invocations, in-progress
training jobs, Studio apps, notebook instances, inference components, S3 bytes under `hrc-slm/`) with an hourly-burn
estimate. `uv run final-llm status` shows the same burn line on the project board.

Rule: an endpoint costs about $1.52/hour (about $1,100/month) whether used or not, so every deploy is torn down in the
same session, in the same script as the eval where possible, and the cost watch is checked back at $0/h afterwards.
Confirm with `serve status` (`"exists": false`) and `aws sagemaker list-endpoints`.

## HRC

HRC calls the endpoint behind `LLM_PROVIDER=sagemaker` (`SAGEMAKER_ENDPOINT`, optional
`SAGEMAKER_INFERENCE_COMPONENT`, `AWS_REGION`), on a local HRC branch: [../hrc-integration.md](../hrc-integration.md).
