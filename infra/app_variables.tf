# HRC web app on ECS Fargate. Everything here is behind var.create_app (default false).

variable "create_app" {
  description = "Create the HRC web app stack (ECR, ECS Fargate, EFS, ALB, IAM, alarms). Billable while it exists; off by default."
  type        = bool
  default     = false
}

variable "app_name" {
  description = "Name prefix for the app resources."
  type        = string
  default     = "hrc-app"
}

variable "app_sagemaker_region" {
  description = "Region of the endpoint the app invokes. Null uses var.region. Set it when GPU capacity forces the endpoint into another region (2026-12-14: us-west-2 had none); keep it in North America for latency."
  type        = string
  default     = null
}

variable "app_sagemaker_endpoint" {
  description = "Endpoint the app may invoke (and the SAGEMAKER_ENDPOINT it is configured with). Null uses var.endpoint_name. The endpoint may be deployed by the boto3 path: the app only needs its name."
  type        = string
  default     = null

  validation {
    condition     = var.app_sagemaker_endpoint == null ? true : can(regex("^[A-Za-z0-9](-*[A-Za-z0-9]){0,62}$", var.app_sagemaker_endpoint))
    error_message = "app_sagemaker_endpoint must be one literal SageMaker endpoint name (letters, digits, hyphens; no wildcards)."
  }
}

variable "app_allowed_cidrs" {
  description = "CIDR blocks allowed to reach the ALB (for example [\"203.0.113.7/32\"], your IP plus the presenter's). The app has no login of its own, so this list is the access control. Empty means nobody can connect."
  type        = list(string)
  default     = []

  validation {
    condition     = alltrue([for c in var.app_allowed_cidrs : can(cidrnetmask(c)) || can(cidrhost(c, 0))])
    error_message = "Every entry must be a valid CIDR block."
  }

  validation {
    condition     = var.app_allow_public || !anytrue([for c in var.app_allowed_cidrs : contains(["0.0.0.0/0", "::/0"], c)])
    error_message = "0.0.0.0/0 and ::/0 expose the app to the world. Set app_allow_public = true to do that on purpose."
  }
}

variable "app_allow_public" {
  description = "Permit 0.0.0.0/0 or ::/0 in app_allowed_cidrs. The app trusts a Tailscale header and has no other login: only for a synthetic-data demo."
  type        = bool
  default     = false
}

variable "acm_certificate_arn" {
  description = "Optional ACM certificate in var.region. Adds an HTTPS listener (TLS 1.2+) and turns the HTTP listener into a redirect. Null keeps plain HTTP."
  type        = string
  default     = null
}

variable "app_image_tag" {
  description = "Image tag in the ECR repo. scripts/push_hrc_image.sh pushes the HRC commit sha and latest; pin the sha for a reproducible deploy."
  type        = string
  default     = "latest"
}

variable "app_desired_count" {
  description = "Running tasks. Keep at most 1: SQLite on EFS allows a single writer. Use 0 for the first apply (before the image is pushed) and while seeding."
  type        = number
  default     = 1

  validation {
    condition     = var.app_desired_count >= 0 && var.app_desired_count <= 1
    error_message = "app_desired_count must be 0 or 1 (single SQLite writer)."
  }
}

variable "app_paused" {
  description = "Turn the app off without losing it: no running task, no ALB, CloudFront disabled. Keeps the EFS database, image, CloudFront address and basic-auth password. Set back to false and apply to resume."
  type        = bool
  default     = false
}

variable "app_cpu" {
  description = "Fargate task CPU units (512 = 0.5 vCPU)."
  type        = number
  default     = 512
}

variable "app_memory" {
  description = "Fargate task memory, MiB (1024 = 1 GB)."
  type        = number
  default     = 1024
}

variable "app_log_retention_days" {
  description = "CloudWatch Logs retention for the app."
  type        = number
  default     = 14
}
