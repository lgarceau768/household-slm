locals {
  app_cidrs_v4 = [for c in var.app_allowed_cidrs : c if !strcontains(c, ":")]
  app_cidrs_v6 = [for c in var.app_allowed_cidrs : c if strcontains(c, ":")]
}

resource "aws_security_group" "alb" {
  count       = local.app_enabled
  name        = "${var.app_name}-alb"
  description = "HRC ALB: only var.app_allowed_cidrs"
  vpc_id      = local.app_vpc_id

  lifecycle {
    precondition {
      condition     = var.app_cdn || length(var.app_allowed_cidrs) > 0
      error_message = "Set app_allowed_cidrs (for example your public IP as x.x.x.x/32). With an empty list nobody could reach the app."
    }
  }
}

resource "aws_vpc_security_group_ingress_rule" "alb_http_v4" {
  for_each          = var.create_app ? toset(local.app_cidrs_v4) : toset([])
  security_group_id = aws_security_group.alb[0].id
  cidr_ipv4         = each.value
  ip_protocol       = "tcp"
  from_port         = 80
  to_port           = 80
  description       = "HTTP"
}

resource "aws_vpc_security_group_ingress_rule" "alb_http_v6" {
  for_each          = var.create_app ? toset(local.app_cidrs_v6) : toset([])
  security_group_id = aws_security_group.alb[0].id
  cidr_ipv6         = each.value
  ip_protocol       = "tcp"
  from_port         = 80
  to_port           = 80
  description       = "HTTP"
}

resource "aws_vpc_security_group_ingress_rule" "alb_https_v4" {
  for_each          = var.create_app && local.app_https ? toset(local.app_cidrs_v4) : toset([])
  security_group_id = aws_security_group.alb[0].id
  cidr_ipv4         = each.value
  ip_protocol       = "tcp"
  from_port         = 443
  to_port           = 443
  description       = "HTTPS"
}

resource "aws_vpc_security_group_ingress_rule" "alb_https_v6" {
  for_each          = var.create_app && local.app_https ? toset(local.app_cidrs_v6) : toset([])
  security_group_id = aws_security_group.alb[0].id
  cidr_ipv6         = each.value
  ip_protocol       = "tcp"
  from_port         = 443
  to_port           = 443
  description       = "HTTPS"
}

resource "aws_vpc_security_group_egress_rule" "alb_to_task" {
  count                        = local.app_enabled
  security_group_id            = aws_security_group.alb[0].id
  referenced_security_group_id = aws_security_group.task[0].id
  ip_protocol                  = "tcp"
  from_port                    = 8080
  to_port                      = 8080
  description                  = "To the HRC task"
}

resource "aws_lb" "app" {
  count                      = local.app_live
  name                       = var.app_name
  load_balancer_type         = "application"
  internal                   = false
  security_groups            = [aws_security_group.alb[0].id]
  subnets                    = local.app_subnet_ids
  idle_timeout               = 300 # the Ask agent loop can make up to 8 model calls
  drop_invalid_header_fields = true
  enable_deletion_protection = false # teardown is part of the runbook
}

resource "aws_lb_target_group" "app" {
  count                = local.app_enabled
  name                 = var.app_name
  port                 = 8080
  protocol             = "HTTP"
  target_type          = "ip"
  vpc_id               = local.app_vpc_id
  deregistration_delay = 30

  health_check {
    path                = "/api/health"
    matcher             = "200"
    interval            = 30
    timeout             = 5
    healthy_threshold   = 2
    unhealthy_threshold = 3
  }
}

resource "aws_lb_listener" "http" {
  count             = local.app_live
  load_balancer_arn = aws_lb.app[0].arn
  port              = 80
  protocol          = "HTTP"

  dynamic "default_action" {
    for_each = local.app_https || var.app_cdn ? [] : [1]
    content {
      type             = "forward"
      target_group_arn = aws_lb_target_group.app[0].arn
    }
  }

  # Behind CloudFront: only requests with the secret origin header are forwarded (app_cdn.tf); the rest get 403.
  dynamic "default_action" {
    for_each = var.app_cdn && !local.app_https ? [1] : []
    content {
      type = "fixed-response"
      fixed_response {
        content_type = "text/plain"
        message_body = "Forbidden"
        status_code  = "403"
      }
    }
  }

  dynamic "default_action" {
    for_each = local.app_https ? [1] : []
    content {
      type = "redirect"
      redirect {
        port        = "443"
        protocol    = "HTTPS"
        status_code = "HTTP_301"
      }
    }
  }
}

resource "aws_lb_listener" "https" {
  count             = var.create_app && !var.app_paused && local.app_https ? 1 : 0
  load_balancer_arn = aws_lb.app[0].arn
  port              = 443
  protocol          = "HTTPS"
  ssl_policy        = "ELBSecurityPolicy-TLS13-1-2-2021-06"
  certificate_arn   = var.acm_certificate_arn

  default_action {
    type             = "forward"
    target_group_arn = aws_lb_target_group.app[0].arn
  }
}
