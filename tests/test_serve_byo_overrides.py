from hrc_slm.serve import sagemaker as sm


def _cfg(instance):
    return sm.DeployConfig(endpoint="e", model_s3=None, role_arn="r", region="us-west-2", model="qwen4-35b-a3b",
                           account="123456789012", instance=instance)  # fmt: skip


def test_qwen4_on_g6e12_shards_and_uses_fp8_kv():
    env = sm.container_env(_cfg("ml.g6e.12xlarge"))
    assert env["SM_VLLM_TENSOR_PARALLEL_SIZE"] == "4" and env["SM_VLLM_KV_CACHE_DTYPE"] == "fp8"


def test_qwen4_on_p5_unchanged():
    env = sm.container_env(_cfg("ml.p5.4xlarge"))
    assert "SM_VLLM_TENSOR_PARALLEL_SIZE" not in env and env["SM_VLLM_KV_CACHE_DTYPE"] == "nvfp4"


def test_dlc_profile_never_overridden():
    cfg = sm.DeployConfig(
        endpoint="e", role_arn="r", region="us-west-2", model_s3="s3://b/m/", instance="ml.g6e.12xlarge"
    )
    assert sm.container_env(cfg) == dict(cfg.profile.environment)


def _q35(instance):
    return sm.DeployConfig(endpoint="e", role_arn="r", region="us-west-2", model_s3="s3://b/m/", model="qwen3.5-9b",
                           instance=instance)  # fmt: skip


def test_qwen35_on_g5_runs_eager_with_more_memory():
    env = sm.container_env(_q35("ml.g5.2xlarge"))
    assert env["OPTION_ENFORCE_EAGER"] == "true" and env["OPTION_GPU_MEMORY_UTILIZATION"] == "0.95"
    assert env["OPTION_MAX_MODEL_LEN"] == sm.QWEN35_ENV["OPTION_MAX_MODEL_LEN"]


def test_qwen35_on_g6e_unchanged():
    cfg = _q35("ml.g6e.xlarge")
    assert sm.container_env(cfg) == dict(cfg.profile.environment)
