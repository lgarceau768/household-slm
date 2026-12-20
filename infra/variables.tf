variable "region" {
  description = "AWS region for every regional resource."
  type        = string
  default     = "us-west-2"
}

variable "endpoint_name" {
  description = "SageMaker endpoint name. Model, config and alarm names derive from it exactly as hrc_slm/serve/sagemaker.py names() does."
  type        = string
  default     = "hrc-slm-qwen3-8b"
}

variable "create_endpoint" {
  description = "Create the billable endpoint (model, endpoint config, endpoint, autoscaling, alarms). Off by default so plan/apply only manages IAM and the budget. Never enable it for an endpoint name the boto3 path has deployed."
  type        = bool
  default     = false
}

variable "artifact_bucket" {
  description = "Existing S3 bucket holding the model artifacts (read through a data source, never managed here)."
  type        = string
  default     = "sagemaker-us-west-2-175921209830"
}

variable "model_s3_key" {
  description = "Key prefix (no bucket, trailing slash) of the uncompressed merged HF model. The execution role may read only this prefix."
  type        = string
  default     = "hrc-slm/models/hrc-slm-qwen35-9b-v31s/output/model/merged/"

  validation {
    condition     = endswith(var.model_s3_key, "/") && !startswith(var.model_s3_key, "/") && !startswith(var.model_s3_key, "s3://")
    error_message = "model_s3_key is a key prefix such as hrc-slm/models/JOB/output/model/merged/ (no s3://, no leading slash, trailing slash)."
  }
}

variable "execution_role_name" {
  description = "Name of the SageMaker execution role created here."
  type        = string
  default     = "hrc-slm-sagemaker-execution"
}

variable "dlc_account" {
  description = "AWS Deep Learning Containers registry account (DLC_ACCOUNT in sagemaker.py)."
  type        = string
  default     = "763104351884"
}

variable "lmi_image_tag" {
  description = "LMI (DJL + vLLM) image tag; keep equal to LMI_IMAGE_TAG in sagemaker.py."
  type        = string
  default     = "0.40.0-lmi31.0.0-cu130"
}

variable "instance_type" {
  description = "Endpoint instance type (DEFAULT_INSTANCE in sagemaker.py)."
  type        = string
  default     = "ml.g5.2xlarge"
}

variable "model_profile" {
  description = "Serving profile of hrc_slm/serve/sagemaker.py: qwen3.5-9b (v3.1, qwen3_coder tool parser, bf16) or qwen3-8b (history, hermes, fp16). The model in model_s3_key must match."
  type        = string
  default     = "qwen3.5-9b"

  validation {
    condition     = contains(["qwen3.5-9b", "qwen3-8b"], var.model_profile)
    error_message = "model_profile must be qwen3.5-9b or qwen3-8b."
  }
}

variable "max_instances" {
  description = "Autoscaling maximum instance count. 1 keeps cost bounded (use 1 for evals)."
  type        = number
  default     = 1

  validation {
    condition     = var.max_instances >= 1
    error_message = "max_instances must be at least 1."
  }
}

variable "startup_timeout_s" {
  description = "Model download and container startup health check timeout, seconds."
  type        = number
  default     = 1800
}

variable "alarm_sns_topic_arn" {
  description = "Optional SNS topic notified by the endpoint alarms."
  type        = string
  default     = null
}

variable "budget_enabled" {
  description = "Create a monthly AWS Budgets cost alarm."
  type        = bool
  default     = false
}

variable "budget_limit_usd" {
  description = "Monthly budget amount in USD."
  type        = number
  default     = 100
}

variable "budget_emails" {
  description = "Emails notified by the budget (at 80% actual and 100% forecast)."
  type        = list(string)
  default     = []
}

variable "budget_sns_topic_arn" {
  description = "Optional SNS topic notified by the budget."
  type        = string
  default     = null
}
