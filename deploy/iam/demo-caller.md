# Demo caller: invoke-only access for HRC

HRC (and anything else that calls the model during the demo) runs as an identity that can do exactly one thing:
**sagemaker:InvokeEndpoint on the demo endpoint**. No describe, list, create, delete, S3, Bedrock or IAM. Same idea as
[invoke-policy.json](invoke-policy.json) and the Terraform `aws_iam_policy.invoke` (infra/iam.tf), pinned to the demo
endpoint name and region and covering the scale-to-zero inference component.

| File | What |
|---|---|
| [demo-invoke-policy.json](demo-invoke-policy.json) | Allow `sagemaker:InvokeEndpoint` on `endpoint/hrc-slm-tuned-demo` and `inference-component/hrc-slm-tuned-demo-ic` in us-west-2. Replace `ACCOUNT_ID`. |
| [demo-caller-trust.json](demo-caller-trust.json) | Trust policy for the role: principals of this account that are themselves allowed `sts:AssumeRole` on it (the operator's profile). |

The policy is identity-agnostic: attach it to whatever runs HRC. On the laptop that is the role below, assumed through
a CLI profile; when HRC itself moves to AWS (board item hrc-aws-deploy) the same policy attaches to the app's task,
instance or service role and HRC needs no code or config change (the AWS SDK default credential chain picks the role
up; `SAGEMAKER_ENDPOINT`, `SAGEMAKER_INFERENCE_COMPONENT` and `AWS_REGION` stay env vars).

## Create it (main session; IAM is free, nothing billable)

```bash
export AWS_PROFILE=llm_class
ACCT=$(aws sts get-caller-identity --query Account --output text)
sed "s/ACCOUNT_ID/$ACCT/" deploy/iam/demo-invoke-policy.json > /tmp/demo-invoke-policy.json
sed "s/ACCOUNT_ID/$ACCT/" deploy/iam/demo-caller-trust.json  > /tmp/demo-caller-trust.json
aws iam create-policy --policy-name hrc-slm-tuned-demo-invoke --policy-document file:///tmp/demo-invoke-policy.json \
  --tags Key=project,Value=hrc-slm
aws iam create-role --role-name hrc-slm-demo-caller --assume-role-policy-document file:///tmp/demo-caller-trust.json \
  --max-session-duration 3600 --tags Key=project,Value=hrc-slm
aws iam attach-role-policy --role-name hrc-slm-demo-caller \
  --policy-arn arn:aws:iam::$ACCT:policy/hrc-slm-tuned-demo-invoke
```

Then add a profile to `~/.aws/config` (the operator's own file, not the repo):

```ini
[profile hrc-demo-invoker]
role_arn = arn:aws:iam::ACCOUNT_ID:role/hrc-slm-demo-caller
source_profile = llm_class
region = us-west-2
```

Check (both are worth showing on screen):

```bash
AWS_PROFILE=hrc-demo-invoker aws sts get-caller-identity                    # assumed-role/hrc-slm-demo-caller/...
AWS_PROFILE=hrc-demo-invoker aws sagemaker list-endpoints --region us-west-2  # AccessDenied: invoke-only
```

If the endpoint is deployed under another name, change both ARNs (and the role keeps working). In variant mode (no
`--scale-to-zero`) the inference-component ARN is simply unused.

## Remove it

```bash
aws iam detach-role-policy --role-name hrc-slm-demo-caller --policy-arn arn:aws:iam::$ACCT:policy/hrc-slm-tuned-demo-invoke
aws iam delete-role --role-name hrc-slm-demo-caller
aws iam delete-policy --policy-arn arn:aws:iam::$ACCT:policy/hrc-slm-tuned-demo-invoke
```
