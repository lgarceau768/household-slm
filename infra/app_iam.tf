data "aws_iam_policy_document" "ecs_tasks_trust" {
  count = local.app_enabled
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["ecs-tasks.amazonaws.com"]
    }
    condition {
      test     = "StringEquals"
      variable = "aws:SourceAccount"
      values   = [local.account_id]
    }
  }
}

# Execution role (used by ECS itself): pull the one repo, write the one log group.
resource "aws_iam_role" "app_execution" {
  count              = local.app_enabled
  name               = "${var.app_name}-execution"
  description        = "ECS execution role for the HRC app: pull its image, write its logs"
  assume_role_policy = data.aws_iam_policy_document.ecs_tasks_trust[0].json
}

data "aws_iam_policy_document" "app_execution" {
  count = local.app_enabled
  statement {
    sid       = "EcrAuth"
    actions   = ["ecr:GetAuthorizationToken"]
    resources = ["*"]
  }
  statement {
    sid = "PullAppImage"
    actions = [
      "ecr:BatchCheckLayerAvailability",
      "ecr:GetDownloadUrlForLayer",
      "ecr:BatchGetImage",
    ]
    resources = [aws_ecr_repository.app[0].arn]
  }
  statement {
    sid       = "WriteAppLogs"
    actions   = ["logs:CreateLogStream", "logs:PutLogEvents"]
    resources = ["${aws_cloudwatch_log_group.app[0].arn}:*"]
  }
}

resource "aws_iam_role_policy" "app_execution" {
  count  = local.app_enabled
  name   = "${var.app_name}-execution"
  role   = aws_iam_role.app_execution[0].id
  policy = data.aws_iam_policy_document.app_execution[0].json
}

# Task role (used by the app): invoke exactly one endpoint, mount its one EFS access point. Mirrors
# data.aws_iam_policy_document.invoke in iam.tf, but for var.app_sagemaker_endpoint.
resource "aws_iam_role" "app_task" {
  count              = local.app_enabled
  name               = "${var.app_name}-task"
  description        = "HRC app task role: sagemaker:InvokeEndpoint on one endpoint, EFS access point mount"
  assume_role_policy = data.aws_iam_policy_document.ecs_tasks_trust[0].json
}

data "aws_iam_policy_document" "app_task" {
  count = local.app_enabled
  statement {
    sid       = "InvokeAppEndpointOnly"
    actions   = ["sagemaker:InvokeEndpoint"]
    resources = [local.app_endpoint_arn]
  }
  statement {
    sid       = "MountDataVolume"
    actions   = ["elasticfilesystem:ClientMount", "elasticfilesystem:ClientWrite"]
    resources = [aws_efs_file_system.data[0].arn]
    condition {
      test     = "StringEquals"
      variable = "elasticfilesystem:AccessPointArn"
      values   = [aws_efs_access_point.data[0].arn]
    }
  }
}

resource "aws_iam_role_policy" "app_task" {
  count  = local.app_enabled
  name   = "${var.app_name}-task"
  role   = aws_iam_role.app_task[0].id
  policy = data.aws_iam_policy_document.app_task[0].json
}
