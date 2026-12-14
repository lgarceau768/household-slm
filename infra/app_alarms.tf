# Reuses local.alarm_actions (var.alarm_sns_topic_arn) from alarms.tf.

resource "aws_cloudwatch_metric_alarm" "app_alb_5xx" {
  count               = local.app_enabled
  alarm_name          = "${var.app_name}-alb-5xx"
  alarm_description   = "The HRC app returned 5XX responses through the ALB"
  namespace           = "AWS/ApplicationELB"
  metric_name         = "HTTPCode_Target_5XX_Count"
  dimensions          = { LoadBalancer = aws_lb.app[0].arn_suffix }
  statistic           = "Sum"
  period              = 300
  evaluation_periods  = 1
  threshold           = 1
  comparison_operator = "GreaterThanOrEqualToThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = local.alarm_actions
}

resource "aws_cloudwatch_metric_alarm" "app_unhealthy_targets" {
  count               = local.app_enabled
  alarm_name          = "${var.app_name}-unhealthy-targets"
  alarm_description   = "The ALB marks an HRC target unhealthy (/api/health failing)"
  namespace           = "AWS/ApplicationELB"
  metric_name         = "UnHealthyHostCount"
  dimensions          = { LoadBalancer = aws_lb.app[0].arn_suffix, TargetGroup = aws_lb_target_group.app[0].arn_suffix }
  statistic           = "Maximum"
  period              = 60
  evaluation_periods  = 3
  threshold           = 1
  comparison_operator = "GreaterThanOrEqualToThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = local.alarm_actions
}

resource "aws_cloudwatch_metric_alarm" "app_running_tasks" {
  count               = local.app_enabled
  alarm_name          = "${var.app_name}-running-tasks"
  alarm_description   = "Fewer than 1 HRC task running (also fires while app_desired_count = 0 during seeding)"
  namespace           = "ECS/ContainerInsights"
  metric_name         = "RunningTaskCount"
  dimensions          = { ClusterName = aws_ecs_cluster.app[0].name, ServiceName = aws_ecs_service.app[0].name }
  statistic           = "Minimum"
  period              = 60
  evaluation_periods  = 3
  threshold           = 1
  comparison_operator = "LessThanThreshold"
  treat_missing_data  = "breaching"
  alarm_actions       = local.alarm_actions
}
