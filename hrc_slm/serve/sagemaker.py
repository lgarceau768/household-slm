"""Production-like SageMaker serving with boto3 only (no sagemaker SDK).

Flow: package (merged fp16 model -> uncompressed S3 prefix) -> deploy (Model + EndpointConfig +
Endpoint [+ InferenceComponent], autoscaling, alarms, deploy record) -> status -> teardown.

Container: AWS Large Model Inference (DJL) with the vLLM backend, pinned in LMI_IMAGE_TAG below.
Tag checked 2026-12-10 against https://aws.github.io/deep-learning-containers/reference/available_images/ (see
docs/aws-facts.md). Tool calling env vars are from the LMI tool-calling guide:
https://docs.djl.ai/master/docs/serving/serving/docs/lmi/user_guides/tool_calling.html

Qwen3 is served with thinking off: the client sends chat_template_kwargs {"enable_thinking": false} in every request
body (hrc_slm.prompts.CHAT_TEMPLATE_KWARGS), the same setting training renders with. UNVERIFIED that LMI forwards
chat_template_kwargs to vLLM (its chat schema page does not mention it): test one request after deploying
(`python -m hrc_slm.serve invoke` warns if the reply contained a think block).

Modes
- default: plain variant endpoint, 1 instance, endpoint autoscaling 1..2 on invocations per instance.
- --scale-to-zero: inference-component endpoint (ManagedInstanceScaling 0..2, copies 0..2). When idle
  the GPU instance is released; the first request after that fails with a NoCapacity error until the
  step-scaling policy (alarm on NoCapacityInvocationFailures) brings a copy back (minutes). Callers
  must retry. This path uses newer APIs; if a call is rejected, fall back to the default mode.

Privacy: data capture is never configured (request/response bodies contain household data).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from hrc_slm.serve import sampling
from hrc_slm.serve.aws import is_not_found, make_session

PROJECT_TAG = {"Key": "project", "Value": "hrc-slm"}
VARIANT = "AllTraffic"
DEFAULT_INSTANCE = "ml.g5.2xlarge"

# AWS Deep Learning Containers account for most commercial regions; override for others.
DLC_ACCOUNT = "763104351884"
# Newest tag on AWS's list: DJLServing 0.40, LMI 31.0.0, vLLM 0.33.0 (confidence medium: no tag-level release
# page was opened, and the list has no literal "latest"). Older tags confirmed to exist: 0.38.0-lmi30.0.0-cu130
# and 0.38.0-lmi29.0.0-cu130. UNVERIFIED: Qwen3-8B on LMI (only Qwen3 VL / Coder are in first-party notes; vLLM
# 0.33 is far above the 0.8.5 that added Qwen3, so support is very likely) and CUDA 13.0 on the g5 host driver.
LMI_IMAGE_TAG = "0.40.0-lmi31.0.0-cu130"

# Do NOT set OPTION_ENABLE_REASONING / OPTION_REASONING_PARSER: with the deepseek_r1 reasoning parser, hermes tool
# calls landed in `content` as raw text (https://github.com/vllm-project/vllm/issues/19513). Thinking is off anyway.
CONTAINER_ENV = {
    "HF_MODEL_ID": "/opt/ml/model",
    "OPTION_ROLLING_BATCH": "vllm",
    "OPTION_MAX_MODEL_LEN": str(sampling.MAX_CONTEXT_TOKENS),
    "OPTION_ENABLE_AUTO_TOOL_CHOICE": "true",
    "OPTION_TOOL_CALL_PARSER": "hermes",
    "OPTION_DTYPE": "fp16",
    "TENSOR_PARALLEL_DEGREE": "1",
}

RECORD_DIR = Path(__file__).resolve().parents[2] / "deploy" / "records"


def lmi_image_uri(region: str) -> str:
    return f"{DLC_ACCOUNT}.dkr.ecr.{region}.amazonaws.com/djl-inference:{LMI_IMAGE_TAG}"


def names(endpoint: str) -> dict[str, str]:
    return {
        "model": f"{endpoint}-model",
        "config": f"{endpoint}-config",
        "component": f"{endpoint}-ic",
        "alarm_5xx": f"{endpoint}-5xx-errors",
        "alarm_latency": f"{endpoint}-latency-p95",
        "alarm_idle": f"{endpoint}-no-invocations",
        "alarm_scale_from_zero": f"{endpoint}-scale-from-zero",
    }


def parse_s3_uri(uri: str) -> tuple[str, str]:
    if not uri.startswith("s3://"):
        raise ValueError(f"not an s3 uri: {uri!r}")
    bucket, _, key = uri[5:].partition("/")
    if not bucket:
        raise ValueError(f"missing bucket in {uri!r}")
    return bucket, key


def as_prefix(uri: str) -> str:
    return uri if uri.endswith("/") else uri + "/"


@dataclass
class Clients:
    sagemaker: object
    s3: object
    cloudwatch: object
    autoscaling: object
    sleep: Callable[[float], None] = time.sleep


def make_clients(profile: str | None = None, region: str | None = None) -> Clients:
    s = make_session(profile, region)
    return Clients(
        s.client("sagemaker"), s.client("s3"), s.client("cloudwatch"), s.client("application-autoscaling")
    )


@dataclass
class DeployConfig:
    endpoint: str
    model_s3: str
    role_arn: str
    region: str
    instance: str = DEFAULT_INSTANCE
    scale_to_zero: bool = False
    alarm_sns: str | None = None
    max_instances: int = 2
    startup_timeout_s: int = 1800
    wait_timeout_s: int = 3600
    record_dir: Path = field(default_factory=lambda: RECORD_DIR)


# ---------------------------------------------------------------- package


def package(c: Clients, source: str, dest_s3: str | None = None) -> str:
    """Return an S3 prefix holding the merged model files (uncompressed).

    source is either an s3:// prefix (validated and returned) or a local directory, which is uploaded
    file by file to dest_s3. vLLM needs config.json and the tokenizer next to the weights.
    """
    if source.startswith("s3://"):
        prefix = as_prefix(source)
        check_model_prefix(c, prefix)
        return prefix
    src = Path(source)
    if not src.is_dir():
        raise FileNotFoundError(f"model dir not found: {source}")
    if not (src / "config.json").exists():
        raise ValueError(f"{source} has no config.json: is this a merged HF model directory?")
    if not dest_s3:
        raise ValueError("uploading a local model dir needs --s3-prefix s3://bucket/path/")
    bucket, key = parse_s3_uri(as_prefix(dest_s3))
    for f in sorted(p for p in src.rglob("*") if p.is_file()):
        c.s3.upload_file(str(f), bucket, key + f.relative_to(src).as_posix())
    return as_prefix(dest_s3)


def check_model_prefix(c: Clients, prefix: str) -> None:
    bucket, key = parse_s3_uri(prefix)
    resp = c.s3.list_objects_v2(Bucket=bucket, Prefix=key + "config.json", MaxKeys=1)
    if not resp.get("Contents"):
        raise ValueError(f"{prefix} has no config.json: expected an uncompressed merged HF model")


# ---------------------------------------------------------------- deploy


def endpoint_exists(c: Clients, endpoint: str) -> bool:
    try:
        c.sagemaker.describe_endpoint(EndpointName=endpoint)
        return True
    except Exception as e:
        if is_not_found(e):
            return False
        raise


def model_request(cfg: DeployConfig) -> dict:
    n = names(cfg.endpoint)
    return {
        "ModelName": n["model"],
        "ExecutionRoleArn": cfg.role_arn,
        "PrimaryContainer": {
            "Image": lmi_image_uri(cfg.region),
            "ModelDataSource": {
                "S3DataSource": {
                    "S3Uri": as_prefix(cfg.model_s3),
                    "S3DataType": "S3Prefix",
                    "CompressionType": "None",
                }
            },
            "Environment": dict(CONTAINER_ENV),
        },
        "Tags": [PROJECT_TAG],
    }


def endpoint_config_request(cfg: DeployConfig) -> dict:
    n = names(cfg.endpoint)
    variant: dict = {
        "VariantName": VARIANT,
        "InstanceType": cfg.instance,
        "InitialInstanceCount": 1,
        "ModelDataDownloadTimeoutInSeconds": cfg.startup_timeout_s,
        "ContainerStartupHealthCheckTimeoutInSeconds": cfg.startup_timeout_s,
    }
    req: dict = {"EndpointConfigName": n["config"], "ProductionVariants": [variant], "Tags": [PROJECT_TAG]}
    # No DataCaptureConfig on purpose: bodies contain household data.
    if cfg.scale_to_zero:
        variant["ManagedInstanceScaling"] = {
            "Status": "ENABLED",
            "MinInstanceCount": 0,
            "MaxInstanceCount": cfg.max_instances,
        }
        variant["RoutingConfig"] = {"RoutingStrategy": "LEAST_OUTSTANDING_REQUESTS"}
        req["ExecutionRoleArn"] = cfg.role_arn
    else:
        variant["ModelName"] = n["model"]
    return req


def inference_component_request(cfg: DeployConfig) -> dict:
    n = names(cfg.endpoint)
    return {
        "InferenceComponentName": n["component"],
        "EndpointName": cfg.endpoint,
        "VariantName": VARIANT,
        "Specification": {
            "ModelName": n["model"],
            "ComputeResourceRequirements": {
                "NumberOfAcceleratorDevicesRequired": 1,
                "MinMemoryRequiredInMb": 16384,
            },
        },
        "RuntimeConfig": {"CopyCount": 1},
        "Tags": [PROJECT_TAG],
    }


def _wait(describe: Callable[[], dict], status_key: str, what: str, c: Clients, timeout_s: int) -> None:
    deadline = time.monotonic() + timeout_s
    while True:
        d = describe()
        status = d[status_key]
        if status == "InService":
            return
        if status == "Failed":
            raise RuntimeError(f"{what} failed: {d.get('FailureReason', 'unknown reason')}")
        if time.monotonic() > deadline:
            raise TimeoutError(f"{what} still {status} after {timeout_s}s")
        c.sleep(30)


def deploy(c: Clients, cfg: DeployConfig, wait: bool = True) -> dict:
    """Create everything and return the deploy record. Refuses to touch an existing endpoint."""
    if endpoint_exists(c, cfg.endpoint):
        raise RuntimeError(f"endpoint {cfg.endpoint!r} already exists; run teardown first")
    check_model_prefix(c, as_prefix(cfg.model_s3))
    n = names(cfg.endpoint)
    sm = c.sagemaker

    sm.create_model(**model_request(cfg))
    sm.create_endpoint_config(**endpoint_config_request(cfg))
    sm.create_endpoint(EndpointName=cfg.endpoint, EndpointConfigName=n["config"], Tags=[PROJECT_TAG])
    if wait:
        _wait(
            lambda: sm.describe_endpoint(EndpointName=cfg.endpoint),
            "EndpointStatus",
            "endpoint",
            c,
            cfg.wait_timeout_s,
        )
    if cfg.scale_to_zero:
        sm.create_inference_component(**inference_component_request(cfg))
        if wait:
            _wait(
                lambda: sm.describe_inference_component(InferenceComponentName=n["component"]),
                "InferenceComponentStatus",
                "inference component",
                c,
                cfg.wait_timeout_s,
            )
    scaling = configure_autoscaling(c, cfg)
    alarms = put_alarms(c, cfg)
    record = write_record(cfg, scaling, alarms)
    return record


def configure_autoscaling(c: Clients, cfg: DeployConfig) -> dict:
    n = names(cfg.endpoint)
    aas = c.autoscaling
    if not cfg.scale_to_zero:
        rid = f"endpoint/{cfg.endpoint}/variant/{VARIANT}"
        dim = "sagemaker:variant:DesiredInstanceCount"
        aas.register_scalable_target(
            ServiceNamespace="sagemaker",
            ResourceId=rid,
            ScalableDimension=dim,
            MinCapacity=1,
            MaxCapacity=cfg.max_instances,
        )
        aas.put_scaling_policy(
            PolicyName=f"{cfg.endpoint}-invocations-target",
            ServiceNamespace="sagemaker",
            ResourceId=rid,
            ScalableDimension=dim,
            PolicyType="TargetTrackingScaling",
            TargetTrackingScalingPolicyConfiguration={
                "TargetValue": 10.0,
                "PredefinedMetricSpecification": {
                    "PredefinedMetricType": "SageMakerVariantInvocationsPerInstance"
                },
                "ScaleInCooldown": 600,
                "ScaleOutCooldown": 120,
            },
        )
        return {"resource_id": rid, "min": 1, "max": cfg.max_instances}

    rid = f"inference-component/{n['component']}"
    dim = "sagemaker:inference-component:DesiredCopyCount"
    aas.register_scalable_target(
        ServiceNamespace="sagemaker",
        ResourceId=rid,
        ScalableDimension=dim,
        MinCapacity=0,
        MaxCapacity=cfg.max_instances,
    )
    aas.put_scaling_policy(
        PolicyName=f"{cfg.endpoint}-concurrency-target",
        ServiceNamespace="sagemaker",
        ResourceId=rid,
        ScalableDimension=dim,
        PolicyType="TargetTrackingScaling",
        TargetTrackingScalingPolicyConfiguration={
            "TargetValue": 4.0,
            "PredefinedMetricSpecification": {
                "PredefinedMetricType": "SageMakerInferenceComponentConcurrentRequestsPerCopyHighResolution"
            },
            "ScaleInCooldown": 300,
            "ScaleOutCooldown": 60,
        },
    )
    # Scale from zero: target tracking cannot act at 0 copies, so a step policy fires on the
    # NoCapacityInvocationFailures metric that SageMaker emits when a request finds no copy.
    step = aas.put_scaling_policy(
        PolicyName=f"{cfg.endpoint}-scale-from-zero",
        ServiceNamespace="sagemaker",
        ResourceId=rid,
        ScalableDimension=dim,
        PolicyType="StepScaling",
        StepScalingPolicyConfiguration={
            "AdjustmentType": "ChangeInCapacity",
            "MetricAggregationType": "Maximum",
            "Cooldown": 60,
            "StepAdjustments": [{"MetricIntervalLowerBound": 0, "ScalingAdjustment": 1}],
        },
    )
    c.cloudwatch.put_metric_alarm(
        AlarmName=n["alarm_scale_from_zero"],
        AlarmDescription="Request hit zero capacity: scale the inference component from 0 to 1 copy",
        Namespace="AWS/SageMaker",
        MetricName="NoCapacityInvocationFailures",
        Dimensions=[{"Name": "InferenceComponentName", "Value": n["component"]}],
        Statistic="Maximum",
        Period=60,
        EvaluationPeriods=1,
        Threshold=1,
        ComparisonOperator="GreaterThanOrEqualToThreshold",
        TreatMissingData="notBreaching",
        AlarmActions=[step["PolicyARN"]],
        Tags=[PROJECT_TAG],
    )
    return {"resource_id": rid, "min": 0, "max": cfg.max_instances, "scale_from_zero": True}


def put_alarms(c: Clients, cfg: DeployConfig) -> list[str]:
    n = names(cfg.endpoint)
    dims = [{"Name": "EndpointName", "Value": cfg.endpoint}, {"Name": "VariantName", "Value": VARIANT}]
    actions = [cfg.alarm_sns] if cfg.alarm_sns else []
    base = {
        "Namespace": "AWS/SageMaker",
        "Dimensions": dims,
        "AlarmActions": actions,
        "Tags": [PROJECT_TAG],
    }
    cw = c.cloudwatch
    cw.put_metric_alarm(
        AlarmName=n["alarm_5xx"],
        AlarmDescription="Endpoint returned 5XX errors",
        MetricName="Invocation5XXErrors",
        Statistic="Sum",
        Period=300,
        EvaluationPeriods=1,
        Threshold=1,
        ComparisonOperator="GreaterThanOrEqualToThreshold",
        TreatMissingData="notBreaching",
        **base,
    )
    cw.put_metric_alarm(
        AlarmName=n["alarm_latency"],
        AlarmDescription="Model latency p95 above 30s (ModelLatency is in microseconds)",
        MetricName="ModelLatency",
        ExtendedStatistic="p95",
        Period=300,
        EvaluationPeriods=3,
        Threshold=30_000_000,
        ComparisonOperator="GreaterThanThreshold",
        TreatMissingData="notBreaching",
        **base,
    )
    cw.put_metric_alarm(
        AlarmName=n["alarm_idle"],
        AlarmDescription="Info: no invocations for 3 hours. The endpoint is billing while idle.",
        MetricName="Invocations",
        Statistic="Sum",
        Period=3600,
        EvaluationPeriods=3,
        Threshold=1,
        ComparisonOperator="LessThanThreshold",
        TreatMissingData="breaching",
        **base,
    )
    return [n["alarm_5xx"], n["alarm_latency"], n["alarm_idle"]]


def write_record(cfg: DeployConfig, scaling: dict, alarms: list[str]) -> dict:
    record = {
        "endpoint": cfg.endpoint,
        "region": cfg.region,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "instance": cfg.instance,
        "mode": "inference-component-scale-to-zero" if cfg.scale_to_zero else "variant",
        "model_s3": as_prefix(cfg.model_s3),
        "image": lmi_image_uri(cfg.region),
        "environment": dict(CONTAINER_ENV),
        "names": names(cfg.endpoint),
        "inference_component": names(cfg.endpoint)["component"] if cfg.scale_to_zero else None,
        "scaling": scaling,
        "alarms": alarms,
        "alarm_sns_configured": bool(cfg.alarm_sns),
        "data_capture": False,
        "tags": {"project": "hrc-slm"},
    }
    cfg.record_dir.mkdir(parents=True, exist_ok=True)
    (cfg.record_dir / f"{cfg.endpoint}.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


# ---------------------------------------------------------------- status / teardown


def status(c: Clients, endpoint: str) -> dict:
    n = names(endpoint)
    out: dict = {"endpoint": endpoint, "exists": False}
    try:
        d = c.sagemaker.describe_endpoint(EndpointName=endpoint)
    except Exception as e:
        if is_not_found(e):
            return out
        raise
    out.update(exists=True, status=d["EndpointStatus"], failure_reason=d.get("FailureReason"))
    try:
        ic = c.sagemaker.describe_inference_component(InferenceComponentName=n["component"])
        out["inference_component"] = {
            "status": ic["InferenceComponentStatus"],
            "copies": (ic.get("RuntimeConfig") or {}).get("CurrentCopyCount"),
        }
    except Exception as e:
        if not is_not_found(e):
            raise
    return out


def _ignore_missing(fn: Callable, **kw) -> bool:
    try:
        fn(**kw)
        return True
    except Exception as e:
        if is_not_found(e):
            return False
        raise


def teardown(c: Clients, endpoint: str, timeout_s: int = 1800) -> list[str]:
    """Delete scaling policies/targets, inference component, endpoint, config, model and alarms."""
    n = names(endpoint)
    done: list[str] = []
    aas = c.autoscaling
    targets = [
        (f"endpoint/{endpoint}/variant/{VARIANT}", "sagemaker:variant:DesiredInstanceCount"),
        (f"inference-component/{n['component']}", "sagemaker:inference-component:DesiredCopyCount"),
    ]
    for rid, dim in targets:
        try:
            pols = aas.describe_scaling_policies(ServiceNamespace="sagemaker", ResourceId=rid)
        except Exception as e:
            if not is_not_found(e):
                raise
            pols = {}
        for p in pols.get("ScalingPolicies", []):
            aas.delete_scaling_policy(
                PolicyName=p["PolicyName"],
                ServiceNamespace="sagemaker",
                ResourceId=rid,
                ScalableDimension=dim,
            )
            done.append(f"scaling-policy:{p['PolicyName']}")
        if _ignore_missing(
            aas.deregister_scalable_target,
            ServiceNamespace="sagemaker",
            ResourceId=rid,
            ScalableDimension=dim,
        ):
            done.append(f"scalable-target:{rid}")
    alarm_names = [v for k, v in n.items() if k.startswith("alarm_")]
    c.cloudwatch.delete_alarms(AlarmNames=alarm_names)
    done.append("alarms")

    sm = c.sagemaker
    if _ignore_missing(sm.delete_inference_component, InferenceComponentName=n["component"]):
        deadline = time.monotonic() + timeout_s
        while True:
            try:
                sm.describe_inference_component(InferenceComponentName=n["component"])
            except Exception as e:
                if is_not_found(e):
                    break
                raise
            if time.monotonic() > deadline:
                raise TimeoutError("inference component still deleting")
            c.sleep(15)
        done.append(f"inference-component:{n['component']}")
    for label, fn, kw in (
        ("endpoint", sm.delete_endpoint, {"EndpointName": endpoint}),
        ("endpoint-config", sm.delete_endpoint_config, {"EndpointConfigName": n["config"]}),
        ("model", sm.delete_model, {"ModelName": n["model"]}),
    ):
        if _ignore_missing(fn, **kw):
            done.append(label)
    return done
