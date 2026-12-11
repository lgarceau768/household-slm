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
- The merged model already in `s3://sagemaker-us-west-2-175921209830/<model_s3_key>` (the training job writes it;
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
