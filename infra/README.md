# infra/: Terraform for the production deployment

Infrastructure as code for the SageMaker serving path. It creates the same resources as the boto3 code in
`hrc_slm/serve/sagemaker.py` (default variant mode) and the IAM documented in `deploy/iam/`:

| File | What |
|---|---|
| `iam.tf` | SageMaker execution role (read only the merged-model prefix, pull the LMI image, write logs, put metrics) and the least-privilege caller policy (`sagemaker:InvokeEndpoint` on one endpoint). The artifact bucket is a data source: it already exists and is never managed here. |
| `sagemaker.tf` | Model (LMI `djl-inference:0.40.0-lmi31.0.0-cu130`, vLLM, uncompressed S3 prefix, `OPTION_MAX_MODEL_LEN=16384`), endpoint config (`ml.g5.2xlarge`, 1 instance, 1800 s startup timeouts, no data capture), endpoint, and target-tracking autoscaling 1..`max_instances` (default 1). |
| `alarms.tf` | CloudWatch alarms: 5XX errors, ModelLatency p95 > 30 s, no invocations for 3 h. Optional SNS action. |
| `budget.tf` | Optional AWS Budgets monthly cost alarm (80% actual, 100% forecast). Off by default. |
| `outputs.tf` | Endpoint name, execution role ARN, invoke policy ARN, model URI, image URI. |

The scale-to-zero inference-component mode is boto3-only. `tests/test_infra.py` fails if the container env, image tag,
instance type or max-instances default here drift from `sagemaker.py`.

## Prerequisites

- Terraform >= 1.10 (`brew install terraform`), AWS provider ~> 6.0 (downloaded by `init`, about 1 GB on disk).
- AWS profile `llm_class` with rights to manage IAM, SageMaker, Application Auto Scaling, CloudWatch and Budgets.
- The merged model already in `s3://sagemaker-us-west-2-<account-id>/<model_s3_key>` (the training job writes it;
  see docs/RUNBOOK.md).
- Quota for `ml.g5.2xlarge for endpoint usage` >= 1 in us-west-2 (only when `create_endpoint = true`).

## Usage

```bash
cd infra
export AWS_PROFILE=llm_class
cp terraform.tfvars.example terraform.tfvars   # edit; gitignored
terraform init
terraform plan                                  # read-only
terraform apply                                 # IAM (+ budget) only while create_endpoint = false
terraform apply -var create_endpoint=true       # billable endpoint
terraform destroy                               # or: terraform apply -var create_endpoint=false to keep IAM
```

State is local (`terraform.tfstate`, gitignored). For shared state copy `backend.tf.example` to `backend.tf` and run
`terraform init -migrate-state`.

## Cost

| Item | Cost |
|---|---|
| Endpoint, 1 x ml.g5.2xlarge | about $1.52/hour (about $36/day, $1,100/month) while it exists, idle or not. Price source and confidence: docs/aws-facts.md (medium). Each extra autoscaled instance adds the same. |
| IAM role, policy, alarms, budget | effectively free (3 alarms about $0.30/month; the first two budgets are free). |
| S3 model artifacts (about 16 GB fp16) | about $0.40/month, not managed here. |

**Rule: if you apply with `create_endpoint = true`, run `terraform destroy` (or apply with `create_endpoint = false`)
in the same working session.** The no-invocations alarm is a reminder, not a shutdown. `scripts/aws_cost_watch.py` lists
what is still billing.

## Relation to the boto3 path

- **Terraform** owns the persistent pieces: the execution role, the caller invoke policy and the budget. Their ARNs come
  from `terraform output`; pass `execution_role_arn` to `python -m hrc_slm.serve deploy --role-arn ...`.
- **The endpoint** (model, config, endpoint, autoscaling, alarms) can be created by either Terraform
  (`create_endpoint = true`) or `python -m hrc_slm.serve deploy` / `teardown`. Both use the same names
  (`<endpoint>-model`, `<endpoint>-config`, `<endpoint>-5xx-errors`, ...).
- **Never both at once for the same endpoint name.** Terraform would fail on name conflicts, or a boto3 teardown would
  delete resources Terraform still has in state. If the boto3 path deployed `hrc-slm-tuned`, keep Terraform's
  `endpoint_name` different or `create_endpoint = false`, and tear down with the tool that created it.
- Region: the boto3 CLI defaults to `AWS_REGION`, then us-east-1; Terraform defaults to us-west-2, where the artifact
  bucket is. `deploy/iam/invoke-policy.json` still shows us-east-1; the Terraform policy uses `var.region`.

## HRC web app on AWS (`create_app`)

> **The HRC app on AWS needs the model endpoint turned on for categorize/Ask to work:** `uv run hrc-demo up` (about $1.52/h), and `uv run hrc-demo down` after.

The household-report-card app runs next to the endpoint, fully in Terraform (`app_*.tf`), all behind `create_app`
(default `false`). It needs only the endpoint's *name*: it does not depend on `create_endpoint`, so a boto3-deployed
endpoint works. Decisions: docs/decision-log.md, "2026-12-14 (HRC app on AWS)".

```
CIDRs in app_allowed_cidrs --> ALB :80 (:443 with a cert) --> Fargate task (ARM64, 0.5 vCPU / 1 GB, :8080)
                                                              |-- EFS access point -> /data (SQLite)
                                                              `-- sagemaker:InvokeEndpoint on ONE endpoint
```

| File | What |
|---|---|
| `app_network.tf` | Default VPC and its default subnets (data sources). No VPC created, no NAT gateway (about $33/month): tasks get a public IP; security groups are the boundary. |
| `app_ecr.tf` | ECR repo (scan on push, keep last 5 images, force-delete on destroy). |
| `app_efs.tf` | Encrypted EFS, mount target per subnet, access point (uid 1000, `/hrc`), TLS-only policy, NFS only from the task SG. |
| `app_alb.tf` | ALB (idle timeout 300 s), target group (`/api/health`), HTTP listener, optional HTTPS listener + redirect. Ingress only from `app_allowed_cidrs`. |
| `app_ecs.tf` | Cluster (Container Insights on), ARM64 task definition, service (desired 1, min healthy 0 / max 100: one SQLite writer), 14-day log group. |
| `app_iam.tf` | Execution role (pull the one repo, write the one log group); task role (invoke one endpoint, mount one access point). |
| `app_alarms.tf` | ALB target 5XX, unhealthy targets, running tasks < 1 (same `alarm_sns_topic_arn` as the endpoint alarms). |

Access control: the app has no login of its own (it trusts a Tailscale header that does not exist here), so the ALB
security group is the gate. `app_allowed_cidrs` defaults to empty (nobody), and `0.0.0.0/0` is rejected unless
`app_allow_public = true`. HTTP is the default; set `acm_certificate_arn` for HTTPS. Only the synthetic demo household
is ever loaded. No secrets are needed or stored (no Anthropic key, no bank connections).

### Runbook (operator, in order)

```bash
export AWS_PROFILE=llm_class
cd infra
MYIP=$(curl -s https://checkip.amazonaws.com)

# 1. Create the stack with no running task (the image is not pushed yet).
terraform apply -var create_app=true -var app_desired_count=0 \
  -var "app_allowed_cidrs=[\"$MYIP/32\"]" -var app_sagemaker_endpoint=<endpoint-name>

# 2. Build HRC for linux/arm64 from a throwaway worktree and push it to ECR (prints the HRC sha).
cd .. && scripts/push_hrc_image.sh feature/llm-provider-sagemaker      # PUSH=0 for a local-only build

# 3. Seed the synthetic household into the empty EFS volume (one-off run-task; refuses a non-empty DB).
scripts/seed_hrc_demo.sh

# 4. Start the app on that image.
cd infra && terraform apply -var create_app=true -var app_desired_count=1 -var app_image_tag=<sha> \
  -var "app_allowed_cidrs=[\"$MYIP/32\"]" -var app_sagemaker_endpoint=<endpoint-name>
terraform output app_url          # open it; the target needs about a minute to turn healthy

# 5. Demo: bring the endpoint up (docs/demo.md), press Refresh (categorizes the held-back merchants live) and use Ask.
#    With the endpoint down the app still loads; model calls fail until it is up.

# Pause and resume (keeps the database, image, web address and password; no task or ALB billing while paused).
#    Set app_paused = true (off) or false (on) in terraform.tfvars, then: terraform apply   (about 4 minutes to pause)

# 6. Teardown, same session.
terraform apply -var create_app=false         # or: terraform destroy
```

Put the same `-var` values in `terraform.tfvars` instead of repeating them. Teardown removes the EFS volume (the demo
data is rebuilt by step 3) and the ECR images. Add `-var acm_certificate_arn=<arn>` for HTTPS and point a DNS name at
the ALB yourself. Logs: `aws logs tail /ecs/hrc-app --follow`. Do not run two writers: `app_desired_count` is capped at 1.

The upstream Dockerfile does not copy `seed/demo`, so the seed command has no fixture inside the image.
`docs/plans/hrc-dockerfile-seed.patch` (one `COPY` line, proposed for HRC) is applied by `push_hrc_image.sh` to its
throwaway worktree only; the HRC checkout is never touched.

### App cost (us-west-2, running 24/7; prorate by hours)

| Item | Rate | About / month |
|---|---|---|
| Fargate ARM64, 0.5 vCPU + 1 GB | $0.0324/vCPU-h + $0.00356/GB-h (us-east-1 figures; ARM, Fargate pricing page) = $0.0198/h | $14 |
| ALB | $0.0225/h + $0.008/LCU-h, about 1 LCU at demo traffic (ELB pricing page) | $16 + $6 |
| Public IPv4 (2 ALB addresses + 1 task) | $0.005/h each (VPC pricing page) | $11 |
| EFS Standard, under 1 GB | about $0.30/GB-month (not confirmed: the pricing page text had no rate) | under $1 |
| ECR, under 1 GB | $0.10/GB-month (ECR pricing page) | under $1 |
| CloudWatch: 3 alarms, logs, Container Insights | $0.10/alarm, $0.50/GB ingested (CloudWatch pricing page); Insights is per metric ($0.30 standard, $0.07 enhanced for ECS), count not verified | about $2 to $5 |
| **Total** | | **about $50 to $55 (about $1.70/day)** |

Prices on those pages were us-east-1 unless noted (Fargate, ELB, CloudWatch); us-west-2 is usually equal or slightly
higher, so treat the total as an estimate (confidence: medium). The app is about 1/20 of the endpoint's $1.52/hour while
both run. **Run the teardown the same day as the demo.**
