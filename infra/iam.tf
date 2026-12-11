# Mirrors deploy/iam/execution-role.md and deploy/iam/invoke-policy.json.

data "aws_s3_bucket" "artifacts" {
  bucket = var.artifact_bucket
}

locals {
  account_id   = data.aws_caller_identity.current.account_id
  partition    = data.aws_partition.current.partition
  endpoint_arn = "arn:${local.partition}:sagemaker:${var.region}:${local.account_id}:endpoint/${var.endpoint_name}"
}

data "aws_iam_policy_document" "sagemaker_trust" {
  statement {
    effect  = "Allow"
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["sagemaker.amazonaws.com"]
    }
  }
}

data "aws_iam_policy_document" "execution" {
  statement {
    sid       = "ReadMergedModel"
    actions   = ["s3:GetObject"]
    resources = ["${data.aws_s3_bucket.artifacts.arn}/${var.model_s3_key}*"]
  }

  statement {
    sid       = "ListModelPrefix"
    actions   = ["s3:ListBucket"]
    resources = [data.aws_s3_bucket.artifacts.arn]
    condition {
      test     = "StringLike"
      variable = "s3:prefix"
      values   = ["${var.model_s3_key}*"]
    }
  }

  statement {
    sid       = "EcrAuth"
    actions   = ["ecr:GetAuthorizationToken"]
    resources = ["*"]
  }

  statement {
    sid = "PullLmiImage"
    actions = [
      "ecr:BatchCheckLayerAvailability",
      "ecr:GetDownloadUrlForLayer",
      "ecr:BatchGetImage",
    ]
    resources = ["arn:${local.partition}:ecr:${var.region}:${var.dlc_account}:repository/djl-inference"]
  }

  statement {
    sid = "ContainerLogs"
    actions = [
      "logs:CreateLogGroup",
      "logs:CreateLogStream",
      "logs:PutLogEvents",
      "logs:DescribeLogStreams",
    ]
    resources = ["arn:${local.partition}:logs:${var.region}:${local.account_id}:log-group:/aws/sagemaker/*"]
  }

  statement {
    sid       = "Metrics"
    actions   = ["cloudwatch:PutMetricData"]
    resources = ["*"]
  }
}

resource "aws_iam_role" "execution" {
  name               = var.execution_role_name
  description        = "SageMaker execution role for the hrc-slm endpoint: read the merged model, pull LMI, write logs"
  assume_role_policy = data.aws_iam_policy_document.sagemaker_trust.json
}

resource "aws_iam_role_policy" "execution" {
  name   = "hrc-slm-execution"
  role   = aws_iam_role.execution.id
  policy = data.aws_iam_policy_document.execution.json
}

# Least-privilege policy for callers (HRC host, eval runs): invoke this one endpoint, nothing else.
data "aws_iam_policy_document" "invoke" {
  statement {
    sid       = "InvokeHrcSlmEndpointOnly"
    actions   = ["sagemaker:InvokeEndpoint"]
    resources = [local.endpoint_arn]
  }
}

resource "aws_iam_policy" "invoke" {
  name        = "${var.endpoint_name}-invoke"
  description = "Invoke only the ${var.endpoint_name} SageMaker endpoint"
  policy      = data.aws_iam_policy_document.invoke.json
}
