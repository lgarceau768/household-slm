# Mirrors hrc_slm/serve/sagemaker.py default (variant) mode: model_request(), endpoint_config_request(),
# configure_autoscaling(). The scale-to-zero inference-component mode stays boto3-only.
# Data capture is never configured: request/response bodies contain household data.

locals {
  variant = "AllTraffic"
  names = {
    model         = "${var.endpoint_name}-model"
    config        = "${var.endpoint_name}-config"
    alarm_5xx     = "${var.endpoint_name}-5xx-errors"
    alarm_latency = "${var.endpoint_name}-latency-p95"
    alarm_idle    = "${var.endpoint_name}-no-invocations"
  }
  image_uri = "${var.dlc_account}.dkr.ecr.${var.region}.amazonaws.com/djl-inference:${var.lmi_image_tag}"

  # Must equal the serving profiles in hrc_slm/serve/sagemaker.py (tests/test_infra.py enforces it).
  # Qwen3.5-9B (the served model, v3.1) emits XML tool calls, so it needs the qwen3_coder parser, not hermes. This is
  # QWEN35_ENV plus the ml.g5.2xlarge override in DLC_INSTANCE_OVERRIDES (eager vLLM, 0.95 GPU memory).
  container_env_qwen35 = {
    HF_MODEL_ID                    = "/opt/ml/model"
    OPTION_ROLLING_BATCH           = "vllm"
    OPTION_MAX_MODEL_LEN           = "16384"
    OPTION_ENABLE_AUTO_TOOL_CHOICE = "true"
    OPTION_TOOL_CALL_PARSER        = "qwen3_coder"
    OPTION_DTYPE                   = "bf16"
    TENSOR_PARALLEL_DEGREE         = "1"
    OPTION_LANGUAGE_MODEL_ONLY     = "true"
    OPTION_ENFORCE_EAGER           = "true"
    OPTION_GPU_MEMORY_UTILIZATION  = "0.95"
  }

  # History: the Qwen3-8B profile (CONTAINER_ENV in sagemaker.py), Hermes JSON tool calls.
  container_env_qwen3 = {
    HF_MODEL_ID                    = "/opt/ml/model"
    OPTION_ROLLING_BATCH           = "vllm"
    OPTION_MAX_MODEL_LEN           = "16384"
    OPTION_ENABLE_AUTO_TOOL_CHOICE = "true"
    OPTION_TOOL_CALL_PARSER        = "hermes"
    OPTION_DTYPE                   = "fp16"
    TENSOR_PARALLEL_DEGREE         = "1"
  }

  container_env = var.model_profile == "qwen3.5-9b" ? local.container_env_qwen35 : local.container_env_qwen3
}

resource "aws_sagemaker_model" "this" {
  count              = var.create_endpoint ? 1 : 0
  name               = local.names.model
  execution_role_arn = aws_iam_role.execution.arn

  primary_container {
    image       = local.image_uri
    environment = local.container_env

    model_data_source {
      s3_data_source {
        s3_uri           = "s3://${data.aws_s3_bucket.artifacts.bucket}/${var.model_s3_key}"
        s3_data_type     = "S3Prefix"
        compression_type = "None"
      }
    }
  }

  # The role policy must exist before SageMaker tries to read the model.
  depends_on = [aws_iam_role_policy.execution]
}

resource "aws_sagemaker_endpoint_configuration" "this" {
  count = var.create_endpoint ? 1 : 0
  name  = local.names.config

  production_variants {
    variant_name                                      = local.variant
    model_name                                        = aws_sagemaker_model.this[0].name
    instance_type                                     = var.instance_type
    initial_instance_count                            = 1
    model_data_download_timeout_in_seconds            = var.startup_timeout_s
    container_startup_health_check_timeout_in_seconds = var.startup_timeout_s
  }
}

resource "aws_sagemaker_endpoint" "this" {
  count                = var.create_endpoint ? 1 : 0
  name                 = var.endpoint_name
  endpoint_config_name = aws_sagemaker_endpoint_configuration.this[0].name
}

resource "aws_appautoscaling_target" "variant" {
  count              = var.create_endpoint ? 1 : 0
  service_namespace  = "sagemaker"
  resource_id        = "endpoint/${aws_sagemaker_endpoint.this[0].name}/variant/${local.variant}"
  scalable_dimension = "sagemaker:variant:DesiredInstanceCount"
  min_capacity       = 1
  max_capacity       = var.max_instances
}

resource "aws_appautoscaling_policy" "invocations" {
  count              = var.create_endpoint ? 1 : 0
  name               = "${var.endpoint_name}-invocations-target"
  policy_type        = "TargetTrackingScaling"
  service_namespace  = aws_appautoscaling_target.variant[0].service_namespace
  resource_id        = aws_appautoscaling_target.variant[0].resource_id
  scalable_dimension = aws_appautoscaling_target.variant[0].scalable_dimension

  target_tracking_scaling_policy_configuration {
    target_value       = 10.0
    scale_in_cooldown  = 600
    scale_out_cooldown = 120

    predefined_metric_specification {
      predefined_metric_type = "SageMakerVariantInvocationsPerInstance"
    }
  }
}
