# Optional account-wide monthly cost alarm (AWS Budgets is global; the provider region does not matter).

resource "aws_budgets_budget" "monthly" {
  count        = var.budget_enabled ? 1 : 0
  name         = "hrc-slm-monthly"
  budget_type  = "COST"
  limit_amount = format("%.2f", var.budget_limit_usd)
  limit_unit   = "USD"
  time_unit    = "MONTHLY"

  notification {
    comparison_operator        = "GREATER_THAN"
    threshold                  = 80
    threshold_type             = "PERCENTAGE"
    notification_type          = "ACTUAL"
    subscriber_email_addresses = var.budget_emails
    subscriber_sns_topic_arns  = var.budget_sns_topic_arn == null ? [] : [var.budget_sns_topic_arn]
  }

  notification {
    comparison_operator        = "GREATER_THAN"
    threshold                  = 100
    threshold_type             = "PERCENTAGE"
    notification_type          = "FORECASTED"
    subscriber_email_addresses = var.budget_emails
    subscriber_sns_topic_arns  = var.budget_sns_topic_arn == null ? [] : [var.budget_sns_topic_arn]
  }

  lifecycle {
    precondition {
      condition     = length(var.budget_emails) > 0 || var.budget_sns_topic_arn != null
      error_message = "budget_enabled needs budget_emails or budget_sns_topic_arn."
    }
  }
}
