# Mirrors put_alarms() in hrc_slm/serve/sagemaker.py.

locals {
  alarm_dimensions = {
    EndpointName = var.endpoint_name
    VariantName  = local.variant
  }
  alarm_actions = var.alarm_sns_topic_arn == null ? [] : [var.alarm_sns_topic_arn]
}

resource "aws_cloudwatch_metric_alarm" "errors_5xx" {
  count               = var.create_endpoint ? 1 : 0
  alarm_name          = local.names.alarm_5xx
  alarm_description   = "Endpoint returned 5XX errors"
  namespace           = "AWS/SageMaker"
  metric_name         = "Invocation5XXErrors"
  dimensions          = local.alarm_dimensions
  statistic           = "Sum"
  period              = 300
  evaluation_periods  = 1
  threshold           = 1
  comparison_operator = "GreaterThanOrEqualToThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = local.alarm_actions
  depends_on          = [aws_sagemaker_endpoint.this]
}

resource "aws_cloudwatch_metric_alarm" "latency_p95" {
  count               = var.create_endpoint ? 1 : 0
  alarm_name          = local.names.alarm_latency
  alarm_description   = "Model latency p95 above 30s (ModelLatency is in microseconds)"
  namespace           = "AWS/SageMaker"
  metric_name         = "ModelLatency"
  dimensions          = local.alarm_dimensions
  extended_statistic  = "p95"
  period              = 300
  evaluation_periods  = 3
  threshold           = 30000000
  comparison_operator = "GreaterThanThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = local.alarm_actions
  depends_on          = [aws_sagemaker_endpoint.this]
}

resource "aws_cloudwatch_metric_alarm" "idle" {
  count               = var.create_endpoint ? 1 : 0
  alarm_name          = local.names.alarm_idle
  alarm_description   = "Info: no invocations for 3 hours. The endpoint is billing while idle."
  namespace           = "AWS/SageMaker"
  metric_name         = "Invocations"
  dimensions          = local.alarm_dimensions
  statistic           = "Sum"
  period              = 3600
  evaluation_periods  = 3
  threshold           = 1
  comparison_operator = "LessThanThreshold"
  treat_missing_data  = "breaching"
  alarm_actions       = local.alarm_actions
  depends_on          = [aws_sagemaker_endpoint.this]
}
