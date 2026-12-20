# Production deployment on AWS

How the demo runs for real: the household-report-card (HRC) app on AWS, calling the tuned model on a SageMaker endpoint
that can come up in any North-American region. Everything is Terraform in `infra/` plus one CLI, `hrc-demo`. Operator
runbook with every command: [../../infra/README.md](../../infra/README.md); decisions: [../decision-log.md](../decision-log.md),
"2026-12-14 (HRC app on AWS)"; the endpoint itself (container, env, autoscaling): [deployment.md](deployment.md).

## Topology

```mermaid
flowchart LR
  U[Browser] -->|HTTPS, basic auth| CF[CloudFront<br/>*.cloudfront.net, PriceClass_100<br/>viewer-request function: basic auth]
  CF -->|HTTP + X-Origin-Verify| ALB[ALB :80<br/>SG: CloudFront origin-facing prefix list<br/>403 without the secret header]
  ALB --> ECS[ECS Fargate ARM64, 0.5 vCPU / 1 GB<br/>HRC app, desired count 1]
  ECS --> EFS[(EFS access point /data<br/>SQLite)]
  ECS -->|SigV4 InvokeEndpoint<br/>task role: one endpoint| SM[SageMaker endpoint<br/>Qwen3.5-9B merged, LMI + vLLM<br/>region = app_sagemaker_region]
  OP[operator: uv run hrc-demo up / down / status] -.-> SM
```

| Layer | What and why | File |
|---|---|---|
| CloudFront | HTTPS on the default `*.cloudfront.net` name (no domain or certificate needed). A viewer-request CloudFront Function checks HTTP basic auth; only the SHA-256 of the expected header is in the function, the password is a Terraform `random_password` (`terraform output -raw app_basic_auth_password`). The viewer's Authorization header is not forwarded to the origin (origin-request policy whitelists only Content-Type, Accept, Accept-Language, Origin, Referer, X-Requested-With, Sec-Fetch-Site; the app's CSRF check needs those). | `app_cdn.tf` |
| ALB | Ingress only from CloudFront's managed origin-facing prefix list, and it forwards only requests that carry the secret `X-Origin-Verify` header (anything else gets 403). Idle timeout 300 s; CloudFront read timeout 60 s. The origin hop is HTTP, so the header crosses AWS's network in cleartext; the documented fix is CloudFront VPC origins (not done). | `app_alb.tf`, `app_cdn.tf` |
| ECS Fargate | One ARM64 task (0.5 vCPU, 1 GB), service desired count 1, min healthy 0 / max 100 (one SQLite writer), Container Insights on, 14-day log group. Env: `LLM_PROVIDER=sagemaker`, `SAGEMAKER_ENDPOINT`, `AWS_REGION` (= `app_sagemaker_region`), `SYNC_ON_BOOT=0`. No secrets, no Anthropic key. | `app_ecs.tf` |
| EFS | Encrypted, TLS-only policy, NFS only from the task security group, access point uid 1000 at `/hrc`. Holds the SQLite database; removed on teardown (the synthetic seed is rebuilt). | `app_efs.tf` |
| ECR | Repo with scan on push, last 5 images. The image is built for linux/arm64 from a throwaway worktree of the HRC branch (`scripts/push_hrc_image.sh`); a one-line Dockerfile patch copies `seed/demo` (`docs/plans/hrc-dockerfile-seed.patch`). | `app_ecr.tf` |
| IAM | Task role: `sagemaker:InvokeEndpoint` on one endpoint and the EFS access point. Execution role: pull one repo, write one log group. | `app_iam.tf` |
| Network | Default VPC and subnets (no VPC created, no NAT gateway: tasks get a public IP and security groups are the boundary). | `app_network.tf` |
| Alarms | ALB target 5XX, unhealthy targets, running tasks < 1. | `app_alarms.tf` |

An IP allowlist was tried first and failed (the operator's network egresses through a proxy with a changing IP), which is why
CloudFront plus basic auth replaced it ([../worklog.md](../worklog.md), 2026-12-14 23:20). Only the synthetic demo household is loaded;
no real data, bank connections or secrets are on AWS. Verified in a real browser on 2026-12-14: 401 without the password, the ALB
unreachable directly, the page loads, Ask runs against the Montreal endpoint (worklog "CloudFront front door").

Terraform state is local (`infra/terraform.tfstate`, gitignored); everything is behind `create_app` (default false) and
`create_endpoint` (default false). `terraform destroy`, or `terraform apply -var create_app=false`, removes the app.

## The endpoint in any North-American region

The merged model lives in S3 as uncompressed files, so a region needs only its own copy of the prefix (copied to us-east-1,
us-east-2 and ca-central-1 buckets next to us-west-2; North America only, an operator decision for latency, worklog "GPU
capacity hunt"). On 2026-12-14 the endpoint hit `InsufficientInstanceCapacity` (no charge) on single instance types and on
multi-type pools in us-west-2 and us-east-1, so `hrc-demo up` uses SageMaker **InstancePools** (`hrc_slm/demo_cli.py`, `hrc_slm/serve/sagemaker.py`):

- One production variant with up to 5 instance pools tried by ascending priority when SageMaker hits an insufficient-capacity error:
  `ml.g5.2xlarge` (A10G 24 GB, $1.52/h), `ml.g6.2xlarge`, `ml.g5.4xlarge`, `ml.g6e.xlarge` (L40S 48 GB, $2.6054/h), `ml.g6e.2xlarge` ($2.8026/h).
  The 24 GB types come first (cheapest), the 48 GB L40S types last.
- Each pool has its own SageMaker model (`<endpoint>-model`, `-model-p2` ... `-model-p5`) because the container environment differs per instance type.
  `VariantInstanceProvisionTimeoutInSeconds` bounds the capacity wait (300 to 3,600 s; the deploy waits that long beyond the normal timeout).
- Teardown deletes every pool model. The type that actually came up is read back from the variant (`CurrentInstanceCount > 0`) and written to
  `deploy/records/<endpoint>.json`, which the cost code uses for the price (it never guesses an unrecorded pool). Pools are not supported together with scale-to-zero.

Result: **ca-central-1 (Montreal) came up on `ml.g6e.xlarge` in 12.3 minutes** on 2026-12-14, with the Qwen3.5-9B v2c weights; smoke passed and one
agent call took 2.0 s (`deploy/startup-times.jsonl`, `deploy/records/hrc-slm-demo-ca-central-1.json`). The app reaches a cross-region endpoint through `app_sagemaker_region`.

## Endpoint lifecycle

```bash
export AWS_PROFILE=llm_class
uv run hrc-demo status                      # absent (not billing) | status, instance, uptime, cost so far
uv run hrc-demo up                          # deploy via InstancePools, wait InService, run the smoke check, log startup time
uv run hrc-demo up --region ca-central-1 --endpoint hrc-slm-demo-ca-central-1 \
    --model-s3 s3://sagemaker-<region>-<account>/hrc-slm/models/hrc-slm-qwen35-9b-v2c/output/model/merged/
uv run hrc-demo down                        # delete scaling, alarms, every pool model, config, endpoint; confirms it is gone
```

Defaults: endpoint `hrc-slm-demo`, model profile `qwen3.5-9b`, the v3.1 merged weights (`hrc-slm-qwen35-9b-v31s`, D11 and D13). `up` tries us-west-2, ca-central-1, us-east-2, us-east-1 in order (InstancePools in each, model copied into the region's `sagemaker-<region>-<account>` bucket when missing), records the region in `deploy/records/<endpoint>.json` so `status` and `down` find it, and prints the `terraform apply -var app_sagemaker_endpoint=... -var app_sagemaker_region=...` command to point the app at it (it never runs terraform). `--region R` pins one region. `up` refuses an existing endpoint in any region. A notice that
**the endpoint must be on for categorize and Ask to work** is at the top of the root README and infra/README (operator request, decisions.md 2026-12-14).

**Startup time log.** Each `hrc-demo up` appends one JSON line to `deploy/startup-times.jsonl`: timestamp, endpoint, region (manual rows), model, instance,
`in_service_min`, `ready_min` (after the smoke check) and `smoke_ok`. Only one row exists so far, Montreal 12.3 min InService (written by hand;
`ready_min` is null). Start the endpoint at least that long before a demo; a g6e capacity hunt can add retries. Earlier v1 deploys sat in Creating about 25 minutes ([deployment.md](deployment.md)).

**Overnight guard.** `scripts/runners/watchdog.sh` tears down every `hrc-slm` endpoint in four regions an hour before the credentials expire;
`scripts/aws_cost_watch.py` lists what is still billing.

## Cost of the running system

| Item | Rate | Source |
|---|---|---|
| Endpoint, `ml.g5.2xlarge` | $1.52/h while it exists | [../aws-facts.md](../aws-facts.md), `hrc_slm/pricing.py` |
| Endpoint, `ml.g6e.xlarge` (Montreal) | $2.6054/h (about 12.3 min startup before InService, no charge before that on a capacity failure) | `hrc_slm/pricing.py`; [../plans/minicpm5-reference.md](../plans/minicpm5-reference.md) |
| App (Fargate, ALB, EFS, ECR, alarms, logs), 24/7 | about $50 to $55 per month, about $1.70/day; estimate, confidence medium | [../../infra/README.md](../../infra/README.md#app-cost-us-west-2-running-247-prorate-by-hours) |
| Project total as of 2026-12-15 01:33 | about $165: Bedrock $111.21 (spend ledger), SageMaker training $39.26, eval endpoints $7.57 (Cost Explorer), app and S3 the rest | [../worklog.md](../worklog.md) "Costs" |

Method for the per-call and break-even figures: [costs.md](costs.md).

## Production evidence

Committed files a reader can open to check that the endpoint and app ran on AWS (the account ID is replaced by `<account-id>`; role ARNs and instance types are as recorded):

| File | What it proves |
|---|---|
| `deploy/startup-times.jsonl` | One row per `hrc-demo up`: 2026-12-14 Montreal on `ml.g6e.xlarge` in 12.3 min, and 2026-12-20 us-east-2 on `ml.g5.2xlarge` with the v3.1 weights, InService in 13.7 min, smoke passed. |
| `deploy/records/hrc-slm-demo.json` | The 2026-12-20 endpoint as created: five-pool InstancePools variant, v3.1 model prefix, `qwen3_coder` tool parser, bf16, eager vLLM, 16,384 context. |
| `deploy/records/hrc-slm-demo-ca-central-1.json` | The 2026-12-14 Montreal endpoint (pool fallback after capacity errors elsewhere). |
| `deploy/records/hrc-slm-qwen35-9b-v31s.json` | The temporary us-east-2 endpoint the v3.1 agent and categorization evaluations ran on. |
| `deploy/records/hrc-slm-tuned-qwen35-v3.json`, `hrc-slm-tuned-qwen35-4b-v3.json`, `hrc-slm-tuned-qwen35.json`, `hrc-slm-tuned-v2.json`, `hrc-slm-tuned.json` | The evaluation endpoints of the earlier models (v3 9B and 4B, the first Qwen3.5, v2, v1): region, instance and container settings of every run whose results are in `results/`. |
| `results/demo/demo_20261220T103600.json` | A live side-by-side run on 2026-12-20 against the deployed endpoint, synthetic household (seed 200006): tuned model 5/5 categorizations and 4/4 agent tasks, Haiku + JSON 5/5 and 2/4, Sonnet + JSON 4/5 and 4/4, with latency and cost per arm. |

## Local option: no AWS at all

HRC's sagemaker provider also accepts `LLM_BASE_URL` (an OpenAI-compatible server such as mlx-lm or llama-server on the presenter's Mac), see
[api.md](api.md#hrc-app-contract). The Mac fallback is scripted (`scripts/mac_fallback.sh`) but **not measured**: the 18 GB model download from the
current network stalled and MLX aborted on an MPICH conflict ([../plans/mac-fallback.md](../plans/mac-fallback.md)). No tokens/s or 4-bit quality has been measured.
