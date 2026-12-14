# CloudFront in front of the ALB: HTTPS on *.cloudfront.net with no domain, and a basic-auth prompt instead of an IP
# allowlist. Added 2026-12-14: the presenter's network (Zscaler) exits from a different IP on almost every request,
# so app_allowed_cidrs could not keep the demo reachable. The ALB then accepts only CloudFront's origin-facing
# prefix list, and forwards only requests that carry the secret origin header (anything else gets 403).

variable "app_cdn" {
  description = "Serve the app through CloudFront with HTTPS and basic auth (see app_cdn.tf). Replaces the IP allowlist as the access control."
  type        = bool
  default     = false
}

variable "app_basic_auth_user" {
  description = "Basic-auth user name for the CloudFront front door; the password is generated (output app_basic_auth_password)."
  type        = string
  default     = "demo"
}

locals {
  app_cdn_enabled = var.create_app && var.app_cdn ? 1 : 0
}

resource "random_password" "app_origin_secret" {
  count   = local.app_cdn_enabled
  length  = 40
  special = false
}

resource "random_password" "app_basic_auth" {
  count   = local.app_cdn_enabled
  length  = 20
  special = false
}

data "aws_ec2_managed_prefix_list" "cloudfront_origin" {
  count = local.app_cdn_enabled
  name  = "com.amazonaws.global.cloudfront.origin-facing"
}

resource "aws_vpc_security_group_ingress_rule" "alb_from_cloudfront" {
  count             = local.app_cdn_enabled
  security_group_id = aws_security_group.alb[0].id
  prefix_list_id    = data.aws_ec2_managed_prefix_list.cloudfront_origin[0].id
  ip_protocol       = "tcp"
  from_port         = 80
  to_port           = 80
  description       = "HTTP from CloudFront only"
}

resource "aws_lb_listener_rule" "from_cloudfront" {
  count        = local.app_cdn_enabled
  listener_arn = aws_lb_listener.http[0].arn
  priority     = 10

  condition {
    http_header {
      http_header_name = "X-Origin-Verify"
      values           = [random_password.app_origin_secret[0].result]
    }
  }

  action {
    type             = "forward"
    target_group_arn = aws_lb_target_group.app[0].arn
  }
}

resource "aws_cloudfront_function" "basic_auth" {
  count   = local.app_cdn_enabled
  name    = "${var.app_name}-basic-auth"
  runtime = "cloudfront-js-2.0"
  comment = "Basic auth for the HRC demo"
  publish = true
  code    = <<-EOT
    function handler(event) {
      var h = event.request.headers.authorization;
      if (h && h.value === "Basic ${base64encode("${var.app_basic_auth_user}:${random_password.app_basic_auth[0].result}")}") {
        return event.request;
      }
      return {
        statusCode: 401,
        statusDescription: "Unauthorized",
        headers: { "www-authenticate": { value: "Basic realm=\"HRC demo\"" } }
      };
    }
  EOT
}

resource "aws_cloudfront_distribution" "app" {
  count       = local.app_cdn_enabled
  enabled     = true
  comment     = "HRC demo app"
  price_class = "PriceClass_100"

  origin {
    origin_id   = "alb"
    domain_name = aws_lb.app[0].dns_name
    custom_origin_config {
      http_port                = 80
      https_port               = 443
      origin_protocol_policy   = "http-only"
      origin_ssl_protocols     = ["TLSv1.2"]
      origin_read_timeout      = 60
      origin_keepalive_timeout = 5
    }
    custom_header {
      name  = "X-Origin-Verify"
      value = random_password.app_origin_secret[0].result
    }
  }

  default_cache_behavior {
    target_origin_id         = "alb"
    viewer_protocol_policy   = "redirect-to-https"
    allowed_methods          = ["GET", "HEAD", "OPTIONS", "PUT", "POST", "PATCH", "DELETE"]
    cached_methods           = ["GET", "HEAD"]
    cache_policy_id          = "4135ea2d-6df8-44a3-9df3-4b5a84be39ad" # Managed-CachingDisabled
    origin_request_policy_id = "b689b0a8-53d0-40ab-baf2-68738e2966ac" # Managed-AllViewerExceptHostHeader
    compress                 = true

    function_association {
      event_type   = "viewer-request"
      function_arn = aws_cloudfront_function.basic_auth[0].arn
    }
  }

  restrictions {
    geo_restriction {
      restriction_type = "none"
    }
  }

  viewer_certificate {
    cloudfront_default_certificate = true
  }
}

output "app_cdn_url" {
  description = "HTTPS URL of the app behind CloudFront (null unless app_cdn)."
  value       = local.app_cdn_enabled == 1 ? "https://${aws_cloudfront_distribution.app[0].domain_name}" : null
}

output "app_basic_auth_user" {
  value = local.app_cdn_enabled == 1 ? var.app_basic_auth_user : null
}

output "app_basic_auth_password" {
  description = "terraform output -raw app_basic_auth_password"
  value       = one(random_password.app_basic_auth[*].result)
  sensitive   = true
}
