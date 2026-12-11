output "endpoint_name" {
  description = "Endpoint name (created here only when create_endpoint = true)."
  value       = var.endpoint_name
}

output "endpoint_created_by_terraform" {
  value = var.create_endpoint
}

output "execution_role_arn" {
  description = "Pass to python -m hrc_slm.serve deploy --role-arn when the boto3 path creates the endpoint."
  value       = aws_iam_role.execution.arn
}

output "invoke_policy_arn" {
  description = "Attach to callers (HRC host, eval runs)."
  value       = aws_iam_policy.invoke.arn
}

output "model_s3_uri" {
  value = "s3://${data.aws_s3_bucket.artifacts.bucket}/${var.model_s3_key}"
}

output "image_uri" {
  value = local.image_uri
}
