locals {
  app_image = var.create_app ? "${aws_ecr_repository.app[0].repository_url}:${var.app_image_tag}" : null
}

resource "aws_cloudwatch_log_group" "app" {
  count             = local.app_enabled
  name              = "/ecs/${var.app_name}"
  retention_in_days = var.app_log_retention_days
}

resource "aws_security_group" "task" {
  count       = local.app_enabled
  name        = "${var.app_name}-task"
  description = "HRC task: 8080 from the ALB only"
  vpc_id      = local.app_vpc_id
}

resource "aws_vpc_security_group_ingress_rule" "task_from_alb" {
  count                        = local.app_enabled
  security_group_id            = aws_security_group.task[0].id
  referenced_security_group_id = aws_security_group.alb[0].id
  ip_protocol                  = "tcp"
  from_port                    = 8080
  to_port                      = 8080
  description                  = "HRC app from the ALB"
}

# The task reaches ECR, CloudWatch Logs, SageMaker Runtime (HTTPS) and the EFS mount targets.
resource "aws_vpc_security_group_egress_rule" "task_https" {
  count             = local.app_enabled
  security_group_id = aws_security_group.task[0].id
  cidr_ipv4         = "0.0.0.0/0"
  ip_protocol       = "tcp"
  from_port         = 443
  to_port           = 443
  description       = "AWS APIs and ECR"
}

resource "aws_vpc_security_group_egress_rule" "task_nfs" {
  count                        = local.app_enabled
  security_group_id            = aws_security_group.task[0].id
  referenced_security_group_id = aws_security_group.efs[0].id
  ip_protocol                  = "tcp"
  from_port                    = 2049
  to_port                      = 2049
  description                  = "EFS"
}

resource "aws_ecs_cluster" "app" {
  count = local.app_enabled
  name  = var.app_name

  setting {
    name  = "containerInsights" # feeds the running-task-count alarm
    value = "enabled"
  }
}

resource "aws_ecs_task_definition" "app" {
  count                    = local.app_enabled
  family                   = var.app_name
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = var.app_cpu
  memory                   = var.app_memory
  execution_role_arn       = aws_iam_role.app_execution[0].arn
  task_role_arn            = aws_iam_role.app_task[0].arn

  runtime_platform {
    operating_system_family = "LINUX"
    cpu_architecture        = "ARM64"
  }

  volume {
    name = "data"
    efs_volume_configuration {
      file_system_id     = aws_efs_file_system.data[0].id
      transit_encryption = "ENABLED"
      authorization_config {
        access_point_id = aws_efs_access_point.data[0].id
        iam             = "ENABLED"
      }
    }
  }

  # No secrets: the demo needs none (ANTHROPIC_API_KEY, Teller/SimpleFIN and ntfy stay unset). If one is needed later,
  # add a "secrets" entry with an SSM SecureString ARN, never an environment value.
  container_definitions = jsonencode([{
    name      = "hrc"
    image     = local.app_image
    essential = true
    portMappings = [{
      containerPort = 8080
      protocol      = "tcp"
    }]
    environment = [
      { name = "NODE_ENV", value = "production" },
      { name = "PORT", value = "8080" },
      { name = "DATA_DIR", value = "/data" },
      { name = "LLM_PROVIDER", value = "sagemaker" },
      { name = "SAGEMAKER_ENDPOINT", value = local.app_endpoint },
      { name = "AWS_REGION", value = local.app_sagemaker_region },
      # The demo household has merchants held back for a live categorize: let the presenter press Refresh.
      { name = "SYNC_ON_BOOT", value = "0" },
    ]
    mountPoints = [{
      sourceVolume  = "data"
      containerPath = "/data"
      readOnly      = false
    }]
    healthCheck = {
      command     = ["CMD-SHELL", "wget -qO- http://127.0.0.1:8080/api/health || exit 1"]
      interval    = 30
      timeout     = 5
      retries     = 3
      startPeriod = 30
    }
    logConfiguration = {
      logDriver = "awslogs"
      options = {
        "awslogs-group"         = aws_cloudwatch_log_group.app[0].name
        "awslogs-region"        = var.region
        "awslogs-stream-prefix" = "hrc"
      }
    }
  }])
}

resource "aws_ecs_service" "app" {
  count           = local.app_enabled
  name            = var.app_name
  cluster         = aws_ecs_cluster.app[0].id
  task_definition = aws_ecs_task_definition.app[0].arn
  desired_count   = var.app_paused ? 0 : var.app_desired_count
  launch_type     = "FARGATE"

  # One SQLite writer: stop the old task before starting the new one (brief downtime on deploy).
  deployment_minimum_healthy_percent = 0
  deployment_maximum_percent         = 100

  deployment_circuit_breaker {
    enable   = true
    rollback = false
  }

  network_configuration {
    subnets          = local.app_subnet_ids
    security_groups  = [aws_security_group.task[0].id]
    assign_public_ip = true # default subnets are public; no NAT gateway
  }

  load_balancer {
    target_group_arn = aws_lb_target_group.app[0].arn
    container_name   = "hrc"
    container_port   = 8080
  }

  depends_on = [aws_lb_listener.http, aws_efs_mount_target.data]
}
