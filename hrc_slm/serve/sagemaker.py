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
MAX_INSTANCE_POOLS = 5  # InstancePools allows 1..5 entries
DEFAULT_PROVISION_TIMEOUT_S = 1200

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

# Qwen3.5-9B (tuned, thinking off) on the same LMI image: vLLM 0.33 is above the 0.17 the vLLM Qwen3.5 recipe
# requires (https://recipes.vllm.ai/Qwen/Qwen3.5-9B). Qwen3.5 emits XML tool calls, parsed by qwen3_coder (model
# card). bf16 because the checkpoint and the LoRA are bf16. OPTION_LANGUAGE_MODEL_ONLY maps to vLLM's
# --language-model-only (skip the vision encoder, more KV cache); UNVERIFIED that LMI passes it through: drop it if
# the container rejects it. No reasoning parser, as for Qwen3 (thinking is off).
QWEN35_ENV = {
    "HF_MODEL_ID": "/opt/ml/model",
    "OPTION_ROLLING_BATCH": "vllm",
    "OPTION_MAX_MODEL_LEN": str(sampling.MAX_CONTEXT_TOKENS),
    "OPTION_ENABLE_AUTO_TOOL_CHOICE": "true",
    "OPTION_TOOL_CALL_PARSER": "qwen3_coder",
    "OPTION_DTYPE": "bf16",
    "TENSOR_PARALLEL_DEGREE": "1",
    "OPTION_LANGUAGE_MODEL_ONLY": "true",
}

# Qwen4-35B-A3B (untuned reference arm) needs vLLM >= 0.36 (https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B, checked
# 2026-12-11); the newest AWS images are LMI 31 (vLLM 0.33) and the vLLM DLC 0.35.0, so it runs on a bring-your-own
# image: vllm/vllm-openai:qwen4 plus an entrypoint that serves on 8080 and turns SM_VLLM_<NAME>=value into
# --<name> value ("true" = bare flag), the AWS vLLM DLC convention. Build steps: docs/plans/candidates.md.
# Weights come from the Hugging Face Hub at startup, pinned to a revision (trust_remote_code runs the repo's code).
# Flags follow the recipe's H100 text-only command; the qwen4 reasoning parser is needed because <think> is a
# control token: without it, low-effort reasoning text would land in content with no tags to strip.
QWEN4_FP8_REVISION = "96ea0a8503cae69ab63ba4710bce595e50d2998e"  # Qwen/Qwen4-35B-A3B-FP8, 2026-12-08
QWEN4_ENV = {
    "SM_VLLM_MODEL": "Qwen/Qwen4-35B-A3B-FP8",
    "SM_VLLM_REVISION": QWEN4_FP8_REVISION,
    "SM_VLLM_CODE_REVISION": QWEN4_FP8_REVISION,
    "SM_VLLM_TOKENIZER_REVISION": QWEN4_FP8_REVISION,
    "SM_VLLM_TRUST_REMOTE_CODE": "true",
    "SM_VLLM_MAX_MODEL_LEN": str(sampling.MAX_CONTEXT_TOKENS),
    "SM_VLLM_ENABLE_AUTO_TOOL_CHOICE": "true",
    "SM_VLLM_TOOL_CALL_PARSER": "qwen4",
    "SM_VLLM_REASONING_PARSER": "qwen4",
    "SM_VLLM_LANGUAGE_MODEL_ONLY": "true",
    "SM_VLLM_KV_CACHE_DTYPE": "nvfp4",
    "SM_VLLM_ATTENTION_CONFIG": '{"indexer_kv_dtype": "fp8"}',
    "SM_VLLM_ENABLE_PREFIX_CACHING": "true",
    "SM_VLLM_DISABLE_FLASHINFER_AUTOTUNE": "true",
    "VLLM_ENGINE_READY_TIMEOUT_S": "3600",  # first start JIT-compiles FlashInfer kernels (recipe known issue)
}
BYO_VLLM_REPO_TAG = "hrc-slm-vllm:qwen4"  # in the operator's own ECR (account resolved by the caller)

# Gemma-4-12B-it (tuned, thinking off). 11.95B dense, bf16 = 24 GB: does not fit the 24 GB A10G, so the default is
# ml.g6e.xlarge (L40S 48 GB). Architecture `Gemma4UnifiedForConditionalGeneration` (encoder-free): vLLM's recipe
# (https://recipes.vllm.ai/google/gemma-4-12B-it) needs a build with that class and names the `gemma4-unified` image,
# the vLLM docs list it as supported and the 0.35.0 release notes mention it, but LMI 31 (vLLM 0.33) shows no sign
# of it. So this profile runs on the AWS vLLM DLC 0.35.0 (SM_VLLM_<NAME> env convention, same as the Qwen4 entry
# point); if that image rejects the model, `--image` points at the bring-your-own fallback
# (deploy/byo-vllm-gemma4, docs/plans/gemma4-run.md). UNVERIFIED: the 0.35.0 DLC tag (listed by
# `aws ecr describe-images` on 2026-12-11) loads this architecture, and CUDA 13.2 on the g6e host driver.
# Tool calls: parser gemma4 (`<|tool_call>call:NAME{..}`). No reasoning parser: thinking is off, as for Qwen3/3.5; add
# SM_VLLM_REASONING_PARSER=gemma4 only if a smoke reply shows "thought" text in content. No --chat-template flag:
# the model dir's own template is the one trained with (vLLM's examples/tool_chat_template_gemma4.jinja is an older
# copy). Vision and audio are off (text-only lanes). UNVERIFIED that the DLC passes SM_VLLM_LIMIT_MM_PER_PROMPT.
GEMMA4_DLC_REPO_TAG = "vllm:0.35.0-gpu-py314-cu132-ubuntu24.04-sagemaker"
GEMMA4_ENV = {
    "SM_VLLM_MODEL": "/opt/ml/model",
    "SM_VLLM_MAX_MODEL_LEN": str(sampling.MAX_CONTEXT_TOKENS),
    "SM_VLLM_DTYPE": "bfloat16",
    "SM_VLLM_ENABLE_AUTO_TOOL_CHOICE": "true",
    "SM_VLLM_TOOL_CALL_PARSER": "gemma4",
    "SM_VLLM_LIMIT_MM_PER_PROMPT": '{"image": 0, "audio": 0, "video": 0}',
}
# Same weights, FP8 online quantization (12 GB) so it fits the 22 GiB the A10G leaves vLLM; eager and 0.95 memory
# for the same reason as Qwen3.5 on that card (cudagraph profiling OOM). The tuned bf16 model is what the training
# produced, so an FP8 score is a different model's score: label it as such.
GEMMA4_FP8_ENV = {
    **GEMMA4_ENV,
    "SM_VLLM_QUANTIZATION": "fp8",
    "SM_VLLM_ENFORCE_EAGER": "true",
    "SM_VLLM_GPU_MEMORY_UTILIZATION": "0.95",
}

# MiniCPM5 (docs/plans/minicpm5-reference.md, docs/plans/model-bakeoff.md). Tool calls are XML
# (`<function name="f"><param name="k">v</param></function>`), parsed by vLLM's `minicpm5` tool parser, which the model
# cards list from vLLM 0.35.0: the AWS vLLM DLC 0.35.0 (not LMI 31, vLLM 0.33). UNVERIFIED on a live container: that the
# DLC ships the parser and loads `MiniCPM5MoEForCausalLM` (native class, no trust_remote_code). Thinking is on by
# default; the template's enable_thinking=false (CHAT_TEMPLATE_KWARGS) ends the prompt in an empty think block, as Qwen3.5.
# No reasoning parser, as for Qwen3.5/Gemma (the cards use `qwen3`; add SM_VLLM_REASONING_PARSER=qwen3 only if a smoke reply
# shows think text in content).
MINICPM5_DLC_REPO_TAG = GEMMA4_DLC_REPO_TAG
MINICPM5_REVISION = "060a32668a2363f99451509bac436c103e7c5268"  # openbmb/MiniCPM5-15B-A2.5B, 2026-12-14
MINICPM5_ENV = {
    "SM_VLLM_MODEL": "/opt/ml/model",
    "SM_VLLM_MAX_MODEL_LEN": str(sampling.MAX_CONTEXT_TOKENS),
    "SM_VLLM_DTYPE": "bfloat16",
    "SM_VLLM_ENABLE_AUTO_TOOL_CHOICE": "true",
    "SM_VLLM_TOOL_CALL_PARSER": "minicpm5",
}
# Untuned 15B-A2.5B reference: the container pulls the weights (30 GB bf16, pinned revision) from the Hub at startup, as
# the Qwen4 reference does. 30 GB fits the 48 GB L40S with about 13 GB left for KV cache (28 KB per token).
MINICPM5_REF_ENV = {
    **MINICPM5_ENV,
    "SM_VLLM_MODEL": "openbmb/MiniCPM5-15B-A2.5B",
    "SM_VLLM_REVISION": MINICPM5_REVISION,
    "SM_VLLM_TOKENIZER_REVISION": MINICPM5_REVISION,
}
# FP8 online quantization (15 GB) for the 24 GB A10G, eager and 0.95 memory as for Qwen3.5 there. UNVERIFIED that vLLM's
# fused-MoE path takes online FP8 on Ampere (weight-only Marlin); an FP8 score is a different model's score.
MINICPM5_REF_FP8_ENV = {
    **MINICPM5_REF_ENV,
    "SM_VLLM_QUANTIZATION": "fp8",
    "SM_VLLM_ENFORCE_EAGER": "true",
    "SM_VLLM_GPU_MEMORY_UTILIZATION": "0.95",
}

# Reasoning effort for an eval arm, sent as chat_template_kwargs. "off" is {"enable_thinking": False}, which every
# Qwen template here accepts (Qwen4: same as reasoning_effort="off"). The other levels are Qwen4-only and must not be
# combined with enable_thinking=False: the Qwen4 template raises on that conflict. Thinking tokens count against
# max_tokens, so a thinking arm needs REASONING_MAX_TOKENS instead of the lane's 128 / 1024.
REASONING_EFFORTS = ("off", "low", "high", "xhigh")
REASONING_MAX_TOKENS = 4096


def reasoning_kwargs(effort: str | None) -> dict:
    if effort in (None, "off"):
        return {"enable_thinking": False}
    if effort not in REASONING_EFFORTS:
        raise ValueError(f"unknown reasoning effort {effort!r}; expected one of {REASONING_EFFORTS}")
    return {"reasoning_effort": effort}


@dataclass(frozen=True)
class ServeProfile:
    """What differs per served model: container image, container env, default instance, startup budget."""

    name: str
    environment: dict[str, str]
    default_instance: str
    image_repo_tag: str = f"djl-inference:{LMI_IMAGE_TAG}"
    dlc_image: bool = True  # False: image_repo_tag lives in the caller's own ECR (bring-your-own container)
    needs_model_s3: bool = True  # False: the container pulls the weights itself (environment names them)
    startup_timeout_s: int = 1800
    ic_min_memory_mb: int = 16384  # inference-component host memory reservation (scale-to-zero mode)


PROFILES: dict[str, ServeProfile] = {
    "qwen3-8b": ServeProfile("qwen3-8b", CONTAINER_ENV, "ml.g5.2xlarge"),
    # 9.65B bf16 = 19.3 GB: fits the 24 GB A10G per the vLLM recipe, but tight; ml.g6e.xlarge (L40S 48 GB) is the
    # fallback (docs/plans/candidates.md).
    "qwen3.5-9b": ServeProfile("qwen3.5-9b", QWEN35_ENV, "ml.g5.2xlarge"),
    "gemma4-12b": ServeProfile(
        "gemma4-12b", GEMMA4_ENV, "ml.g6e.xlarge", image_repo_tag=GEMMA4_DLC_REPO_TAG, startup_timeout_s=2400
    ),
    "gemma4-12b-fp8": ServeProfile(
        "gemma4-12b-fp8",
        GEMMA4_FP8_ENV,
        "ml.g5.2xlarge",
        image_repo_tag=GEMMA4_DLC_REPO_TAG,
        startup_timeout_s=2400,
    ),
    # Untuned reference, weights from the Hub (needs_model_s3=False): 30 GB bf16 download + load, hence the long budget.
    "minicpm5-15b-a2.5b": ServeProfile(
        "minicpm5-15b-a2.5b",
        MINICPM5_REF_ENV,
        "ml.g6e.xlarge",
        image_repo_tag=MINICPM5_DLC_REPO_TAG,
        needs_model_s3=False,
        startup_timeout_s=3000,
    ),
    "minicpm5-15b-a2.5b-fp8": ServeProfile(
        "minicpm5-15b-a2.5b-fp8",
        MINICPM5_REF_FP8_ENV,
        "ml.g5.2xlarge",
        image_repo_tag=MINICPM5_DLC_REPO_TAG,
        needs_model_s3=False,
        startup_timeout_s=3000,
    ),
    # A tuned MiniCPM5-2B (merged bf16, 5 GB, Llama architecture) from S3: fits the A10G with room for the 16k context.
    "minicpm5-2b": ServeProfile(
        "minicpm5-2b",
        MINICPM5_ENV,
        "ml.g5.2xlarge",
        image_repo_tag=MINICPM5_DLC_REPO_TAG,
        startup_timeout_s=2400,
    ),
    # 39.7 GB GPU-resident FP8 weights plus a 20.5 GB n-gram table in host RAM (recipe): one H100 80 GB, 256 GiB RAM.
    "qwen4-35b-a3b": ServeProfile(
        "qwen4-35b-a3b",
        QWEN4_ENV,
        "ml.p5.4xlarge",
        image_repo_tag=BYO_VLLM_REPO_TAG,
        dlc_image=False,
        needs_model_s3=False,
        startup_timeout_s=3600,  # image pull + about 60 GB of weights from the Hub + kernel compile
        ic_min_memory_mb=65536,
    ),
}
DEFAULT_PROFILE = "qwen3-8b"

RECORD_DIR = Path(__file__).resolve().parents[2] / "deploy" / "records"


def lmi_image_uri(region: str) -> str:
    return f"{DLC_ACCOUNT}.dkr.ecr.{region}.amazonaws.com/djl-inference:{LMI_IMAGE_TAG}"


def image_uri(profile: ServeProfile, region: str, account: str | None = None) -> str:
    """The profile's image: an AWS DLC, or (bring-your-own) the same repo:tag in `account`'s ECR."""
    if profile.dlc_image:
        return f"{DLC_ACCOUNT}.dkr.ecr.{region}.amazonaws.com/{profile.image_repo_tag}"
    if not account:
        raise ValueError(
            f"{profile.name} runs on a bring-your-own image ({profile.image_repo_tag}): pass the full image URI "
            "or the AWS account id that holds it"
        )
    return f"{account}.dkr.ecr.{region}.amazonaws.com/{profile.image_repo_tag}"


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
    model_s3: str | None  # None only for profiles that pull their own weights (needs_model_s3=False)
    role_arn: str
    region: str
    instance: str | None = None  # None: the profile's default instance
    scale_to_zero: bool = False
    alarm_sns: str | None = None
    max_instances: int = 2
    startup_timeout_s: int | None = None  # None: the profile's budget
    wait_timeout_s: int = 3600
    record_dir: Path = field(default_factory=lambda: RECORD_DIR)
    model: str = DEFAULT_PROFILE  # key of PROFILES
    image: str | None = (
        None  # full image URI override (required for a bring-your-own profile without account)
    )
    account: str | None = None  # AWS account holding a bring-your-own image
    # Capacity fallback: instance types in priority order (SageMaker ProductionVariant.InstancePools). Mutually
    # exclusive with `instance` and --scale-to-zero. Empty: the single `instance_type`.
    instance_pool: tuple[str, ...] = ()
    provision_timeout_s: int = DEFAULT_PROVISION_TIMEOUT_S  # per-variant capacity wait, 300..3600

    @property
    def profile(self) -> ServeProfile:
        if self.model not in PROFILES:
            raise ValueError(f"unknown model profile {self.model!r}; expected one of {sorted(PROFILES)}")
        return PROFILES[self.model]

    @property
    def instance_type(self) -> str:
        return self.instance or self.profile.default_instance

    @property
    def pool_model_names(self) -> list[str]:
        """One SageMaker model per pool (container env differs per instance); the first is the plain model name."""
        base = names(self.endpoint)["model"]
        return [base if i == 0 else f"{base}-p{i + 1}" for i in range(len(self.instance_pool))]

    def validate_pool(self) -> None:
        if not self.instance_pool:
            return
        if self.instance:
            raise ValueError("--instance and --instance-pool are mutually exclusive")
        if self.scale_to_zero:
            raise ValueError(
                "--instance-pool is not supported with --scale-to-zero: InstancePools was only checked against "
                "plain variant endpoints (UNVERIFIED with inference components)"
            )
        if len(self.instance_pool) > MAX_INSTANCE_POOLS or len(set(self.instance_pool)) != len(
            self.instance_pool
        ):
            raise ValueError(f"--instance-pool needs 1..{MAX_INSTANCE_POOLS} distinct instance types")
        if not 300 <= self.provision_timeout_s <= 3600:
            raise ValueError("provision timeout must be 300..3600 seconds")

    @property
    def startup_timeout(self) -> int:
        return self.startup_timeout_s or self.profile.startup_timeout_s

    @property
    def image_uri(self) -> str:
        return self.image or image_uri(self.profile, self.region, self.account)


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


# Multi-GPU L40S instances for the bring-your-own vLLM profile (Qwen4): shard with tensor parallelism, and use an
# fp8 KV cache because NVFP4 KV needs Hopper/Blackwell (L40S is Ada). Fallback when ml.p5.4xlarge has no capacity.
BYO_INSTANCE_OVERRIDES = {
    "ml.g6e.12xlarge": {"SM_VLLM_TENSOR_PARALLEL_SIZE": "4", "SM_VLLM_KV_CACHE_DTYPE": "fp8"},
    "ml.g6e.24xlarge": {"SM_VLLM_TENSOR_PARALLEL_SIZE": "4", "SM_VLLM_KV_CACHE_DTYPE": "fp8"},
}


# Per-(profile, instance) overrides for DLC profiles. Qwen3.5-9B bf16 on the 24 GB A10G OOMed in vLLM's cudagraph
# memory profiling (21.5 of 22 GiB in use after weights, 2026-12-12): run eager (no cudagraph capture) and let vLLM
# take more of the card. The 16k context stays (agent prompts need it); slower decode is the cost.
DLC_INSTANCE_OVERRIDES = {
    ("qwen3.5-9b", "ml.g5.2xlarge"): {
        "OPTION_ENFORCE_EAGER": "true",
        "OPTION_GPU_MEMORY_UTILIZATION": "0.95",
    },
    # Same 24 GB GPU class (A10G / L4) as g5.2xlarge: same settings. Demo capacity fallback, 2026-12-14.
    ("qwen3.5-9b", "ml.g6.2xlarge"): {
        "OPTION_ENFORCE_EAGER": "true",
        "OPTION_GPU_MEMORY_UTILIZATION": "0.95",
    },
    ("qwen3.5-9b", "ml.g5.4xlarge"): {
        "OPTION_ENFORCE_EAGER": "true",
        "OPTION_GPU_MEMORY_UTILIZATION": "0.95",
    },
}


def container_env(cfg: DeployConfig, instance: str | None = None) -> dict:
    instance = instance or cfg.instance_type
    env = dict(cfg.profile.environment)
    if cfg.profile.dlc_image:
        env.update(DLC_INSTANCE_OVERRIDES.get((cfg.profile.name, instance), {}))
    else:
        env.update(BYO_INSTANCE_OVERRIDES.get(instance, {}))
    return env


def model_request(cfg: DeployConfig, instance: str | None = None, model_name: str | None = None) -> dict:
    """The CreateModel request; `instance` / `model_name` pick one pool's model (default: the single instance)."""
    cfg.validate_pool()
    n = names(cfg.endpoint)
    container: dict = {"Image": cfg.image_uri, "Environment": container_env(cfg, instance)}
    if cfg.profile.needs_model_s3:
        if not cfg.model_s3:
            raise ValueError(f"{cfg.model} serves a merged model from S3: model_s3 is required")
        container["ModelDataSource"] = {
            "S3DataSource": {
                "S3Uri": as_prefix(cfg.model_s3),
                "S3DataType": "S3Prefix",
                "CompressionType": "None",
            }
        }
    return {
        "ModelName": model_name or n["model"],
        "ExecutionRoleArn": cfg.role_arn,
        "PrimaryContainer": container,
        "Tags": [PROJECT_TAG],
    }


def endpoint_config_request(cfg: DeployConfig) -> dict:
    n = names(cfg.endpoint)
    variant: dict = {
        "VariantName": VARIANT,
        "InitialInstanceCount": 1,
        "ModelDataDownloadTimeoutInSeconds": cfg.startup_timeout,
        "ContainerStartupHealthCheckTimeoutInSeconds": cfg.startup_timeout,
    }
    if cfg.instance_pool:
        # Native capacity fallback: SageMaker tries the pools by ascending Priority when it hits an insufficient
        # capacity error (docs: API_ProductionVariant / API_InstancePool, botocore 1.44.22). InstanceType is
        # omitted; each pool carries its own model because the container env differs per instance type.
        variant["InstancePools"] = [
            {"InstanceType": t, "Priority": i + 1, "ModelNameOverride": m}
            for i, (t, m) in enumerate(zip(cfg.instance_pool, cfg.pool_model_names, strict=True))
        ]
        variant["VariantInstanceProvisionTimeoutInSeconds"] = cfg.provision_timeout_s
    else:
        variant["InstanceType"] = cfg.instance_type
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
                "MinMemoryRequiredInMb": cfg.profile.ic_min_memory_mb,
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
    model_request(cfg)  # validates profile, image, pool and model_s3 before anything is created
    if cfg.profile.needs_model_s3:
        check_model_prefix(c, as_prefix(cfg.model_s3))
    n = names(cfg.endpoint)
    sm = c.sagemaker

    if cfg.instance_pool:
        for t, m in zip(cfg.instance_pool, cfg.pool_model_names, strict=True):
            sm.create_model(**model_request(cfg, t, m))
    else:
        sm.create_model(**model_request(cfg))
    sm.create_endpoint_config(**endpoint_config_request(cfg))
    sm.create_endpoint(EndpointName=cfg.endpoint, EndpointConfigName=n["config"], Tags=[PROJECT_TAG])
    if wait:
        _wait(
            lambda: sm.describe_endpoint(EndpointName=cfg.endpoint),
            "EndpointStatus",
            "endpoint",
            c,
            cfg.wait_timeout_s + (cfg.provision_timeout_s if cfg.instance_pool else 0),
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
    instance = cfg.instance_type
    if cfg.instance_pool:
        instance = resolved_instance(c, cfg) if wait else None
    record = write_record(cfg, scaling, alarms, instance)
    return record


def resolved_instance(c: Clients, cfg: DeployConfig) -> str | None:
    """The pool SageMaker actually provisioned: the one with CurrentInstanceCount > 0 (None if not reported)."""
    d = c.sagemaker.describe_endpoint(EndpointName=cfg.endpoint)
    for v in d.get("ProductionVariants", []):
        for p in v.get("InstancePools", []):
            if p.get("CurrentInstanceCount", 0) > 0:
                return p["InstanceType"]
    return None


def recorded_instance(endpoint: str, record_dir: Path | None = None) -> str | None:
    """Instance type a deploy actually got (deploy record), for per-call GPU pricing; None if not recorded."""
    rec = (record_dir or RECORD_DIR) / f"{endpoint}.json"
    return json.loads(rec.read_text()).get("instance") if rec.exists() else None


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


def write_record(cfg: DeployConfig, scaling: dict, alarms: list[str], instance: str | None = None) -> dict:
    """instance None with an instance_pool means the pool that came up is unknown: pricing must not guess."""
    record = {
        "endpoint": cfg.endpoint,
        "region": cfg.region,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "instance": instance,
        "instance_pool": list(cfg.instance_pool),
        "models": cfg.pool_model_names or [names(cfg.endpoint)["model"]],
        "mode": "inference-component-scale-to-zero" if cfg.scale_to_zero else "variant",
        "model_profile": cfg.model,
        "model_s3": as_prefix(cfg.model_s3) if cfg.model_s3 else None,
        "image": cfg.image_uri,
        "environment": container_env(cfg, instance) if instance else dict(cfg.profile.environment),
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


def teardown(c: Clients, endpoint: str, timeout_s: int = 1800, record_dir: Path | None = None) -> list[str]:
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
    ):
        if _ignore_missing(fn, **kw):
            done.append(label)
    rec = (record_dir or RECORD_DIR) / f"{endpoint}.json"
    models = (json.loads(rec.read_text()).get("models") if rec.exists() else None) or [n["model"]]
    # Pool deploys create one model per instance type; a deploy that failed on capacity writes no record, so also try
    # every possible pool model name.
    pool_names = [f"{n['model']}-p{i}" for i in range(2, MAX_INSTANCE_POOLS + 1)]
    for m in dict.fromkeys([n["model"], *models, *pool_names]):
        if _ignore_missing(sm.delete_model, ModelName=m):
            done.append("model" if m == n["model"] else f"model:{m}")
    return done
