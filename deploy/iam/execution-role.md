# SageMaker execution role for hrc-slm

Pass this role with `--role-arn` (or env `HRC_SLM_SAGEMAKER_ROLE_ARN`). SageMaker assumes it to pull
the container, read the model, and write logs. The code never creates roles: create it once by hand.

## Trust policy

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {"Effect": "Allow", "Principal": {"Service": "sagemaker.amazonaws.com"}, "Action": "sts:AssumeRole"}
  ]
}
```

## Permissions (least privilege)

| Purpose | Actions | Resource |
|---|---|---|
| Read the merged model | `s3:GetObject` | `arn:aws:s3:::BUCKET/PREFIX/merged/*` |
| List the model prefix | `s3:ListBucket` (condition `s3:prefix` = `PREFIX/merged/*`) | `arn:aws:s3:::BUCKET` |
| Pull the LMI container | `ecr:GetAuthorizationToken` (resource `*`); `ecr:BatchCheckLayerAvailability`, `ecr:GetDownloadUrlForLayer`, `ecr:BatchGetImage` | `arn:aws:ecr:REGION:763104351884:repository/djl-inference` |
| Container logs | `logs:CreateLogGroup`, `logs:CreateLogStream`, `logs:PutLogEvents`, `logs:DescribeLogStreams` | `arn:aws:logs:REGION:ACCOUNT_ID:log-group:/aws/sagemaker/*` |
| Metrics | `cloudwatch:PutMetricData` | `*` |

Nothing grants write access to S3: the endpoint only reads the model. Data capture is never enabled,
so no S3 write permission for request/response bodies is needed (they hold household data).

## Who runs what

- **Deployer** (the operator's profile): `sagemaker:Create/Delete/Describe*` on Model, EndpointConfig,
  Endpoint, InferenceComponent; `application-autoscaling:*` on scalable targets and policies;
  `cloudwatch:PutMetricAlarm`, `DeleteAlarms`; `s3:PutObject` on the model prefix (for `package`);
  and `iam:PassRole` on the execution role only (condition `iam:PassedToService = sagemaker.amazonaws.com`).
- **Callers** (HRC host, eval runs): only [invoke-policy.json](invoke-policy.json). Replace `ACCOUNT_ID`
  and, if you change `--endpoint`, the endpoint name and region.
