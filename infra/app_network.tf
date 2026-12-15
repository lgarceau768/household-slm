# The default VPC and its default subnets (one per AZ, public). No VPC is created: a NAT gateway (about $33/month) is
# not needed because tasks get a public IP to reach ECR, CloudWatch Logs and SageMaker Runtime, and the security groups
# (not subnet privacy) are the boundary. Only the ALB accepts inbound traffic, and only from var.app_allowed_cidrs.

data "aws_vpc" "default" {
  count   = var.create_app ? 1 : 0
  default = true
}

data "aws_subnets" "default" {
  count = var.create_app ? 1 : 0
  filter {
    name   = "vpc-id"
    values = [data.aws_vpc.default[0].id]
  }
  filter {
    name   = "default-for-az"
    values = ["true"]
  }
}

locals {
  app_enabled          = var.create_app ? 1 : 0
  app_live             = var.create_app && !var.app_paused ? 1 : 0 # the parts that bill by the hour
  app_vpc_id           = one(data.aws_vpc.default[*].id)
  app_subnet_ids       = var.create_app ? sort(data.aws_subnets.default[0].ids) : []
  app_endpoint         = coalesce(var.app_sagemaker_endpoint, var.endpoint_name)
  app_endpoint_arn     = "arn:${local.partition}:sagemaker:${local.app_sagemaker_region}:${local.account_id}:endpoint/${local.app_endpoint}"
  app_https            = var.acm_certificate_arn != null
  app_sagemaker_region = coalesce(var.app_sagemaker_region, var.region)
}
