output "app_url" {
  description = "Where to open the HRC app (null while create_app = false or app_paused = true)."
  value       = local.app_live == 1 ? "${local.app_https ? "https" : "http"}://${aws_lb.app[0].dns_name}" : null
}

output "app_ecr_repository_url" {
  description = "Push target for scripts/push_hrc_image.sh."
  value       = one(aws_ecr_repository.app[*].repository_url)
}

output "app_ecs_cluster" {
  value = one(aws_ecs_cluster.app[*].name)
}

output "app_ecs_service" {
  value = one(aws_ecs_service.app[*].name)
}

output "app_task_definition" {
  description = "Task definition family (run-task uses its latest active revision)."
  value       = one(aws_ecs_task_definition.app[*].family)
}

output "app_task_subnets" {
  description = "Subnets for scripts/seed_hrc_demo.sh."
  value       = var.create_app ? local.app_subnet_ids : null
}

output "app_task_security_group" {
  value = one(aws_security_group.task[*].id)
}

output "app_log_group" {
  value = one(aws_cloudwatch_log_group.app[*].name)
}

output "app_sagemaker_endpoint" {
  description = "The one endpoint the app is configured for and allowed to invoke."
  value       = var.create_app ? local.app_endpoint : null
}
