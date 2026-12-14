"""Offline tests for the capacity fallback: ProductionVariant.InstancePools in the deploy path."""

from __future__ import annotations

import json

import pytest

from hrc_slm.pricing import GPU_HOURLY, cost_gpu
from hrc_slm.serve import __main__ as cli
from hrc_slm.serve import sagemaker as sm
from hrc_slm.serve.arm import make_sagemaker_arm
from tests.test_serve import FakeSM, make

POOL = ("ml.p5.4xlarge", "ml.g6e.12xlarge", "ml.g6e.24xlarge")


class PoolSM(FakeSM):
    """describe_endpoint reports which pool came up (the second one: p5 had no capacity)."""

    def __init__(self, up="ml.g6e.12xlarge", **kw):
        super().__init__(**kw)
        self.up = up

    def describe_endpoint(self, **kw):
        d = super().describe_endpoint(**kw)
        pools = [{"InstanceType": t, "CurrentInstanceCount": int(t == self.up)} for t in POOL]
        return {**d, "ProductionVariants": [{"VariantName": "AllTraffic", "InstancePools": pools}]}


def pool_cfg(tmp_path, **kw):
    return sm.DeployConfig(
        endpoint="q4", model_s3=None, role_arn="r", region="us-west-2", record_dir=tmp_path,
        model="qwen4-35b-a3b", account="123456789012", instance_pool=POOL, **kw,
    )  # fmt: skip


def pool_clients(**kw):
    c = make()
    c.sagemaker = PoolSM(**kw)
    return c


def test_endpoint_config_uses_instance_pools_not_instance_type(tmp_path):
    v = sm.endpoint_config_request(pool_cfg(tmp_path))["ProductionVariants"][0]
    assert "InstanceType" not in v
    assert v["InstancePools"] == [
        {"InstanceType": "ml.p5.4xlarge", "Priority": 1, "ModelNameOverride": "q4-model"},
        {"InstanceType": "ml.g6e.12xlarge", "Priority": 2, "ModelNameOverride": "q4-model-p2"},
        {"InstanceType": "ml.g6e.24xlarge", "Priority": 3, "ModelNameOverride": "q4-model-p3"},
    ]
    assert v["ModelName"] == "q4-model" and v["VariantInstanceProvisionTimeoutInSeconds"] == 1200


def test_single_instance_config_unchanged(tmp_path):
    v = sm.endpoint_config_request(
        sm.DeployConfig(endpoint="e", model_s3="s3://b/m/", role_arn="r", region="us-west-2")
    )["ProductionVariants"][0]
    assert v["InstanceType"] == "ml.g5.2xlarge" and "InstancePools" not in v


def test_deploy_creates_one_model_per_pool_with_its_own_env(tmp_path):
    c = pool_clients()
    sm.deploy(c, pool_cfg(tmp_path))
    models = {m["ModelName"]: m["PrimaryContainer"]["Environment"] for m in c.sagemaker.of("create_model")}
    assert list(models) == ["q4-model", "q4-model-p2", "q4-model-p3"]
    assert models["q4-model"]["SM_VLLM_KV_CACHE_DTYPE"] == "nvfp4"
    assert "SM_VLLM_TENSOR_PARALLEL_SIZE" not in models["q4-model"]
    for name in ("q4-model-p2", "q4-model-p3"):
        assert models[name]["SM_VLLM_TENSOR_PARALLEL_SIZE"] == "4"
        assert models[name]["SM_VLLM_KV_CACHE_DTYPE"] == "fp8"


def test_deploy_records_the_instance_that_came_up(tmp_path):
    rec = sm.deploy(pool_clients(up="ml.g6e.12xlarge"), pool_cfg(tmp_path))
    assert rec["instance"] == "ml.g6e.12xlarge" and rec["instance_pool"] == list(POOL)
    assert rec["environment"]["SM_VLLM_TENSOR_PARALLEL_SIZE"] == "4"
    assert sm.recorded_instance("q4", tmp_path) == "ml.g6e.12xlarge"
    assert json.loads((tmp_path / "q4.json").read_text())["models"] == [
        "q4-model",
        "q4-model-p2",
        "q4-model-p3",
    ]


def test_unresolved_pool_is_recorded_as_none_not_guessed(tmp_path):
    rec = sm.deploy(pool_clients(), pool_cfg(tmp_path), wait=False)
    assert rec["instance"] is None and rec["instance_pool"] == list(POOL)


def test_cost_per_call_follows_the_instance_that_came_up():
    assert cost_gpu("ml.g6e.12xlarge", 3600) == pytest.approx(13.1158)
    assert cost_gpu("ml.g6e.24xlarge", 3600) > cost_gpu("ml.g6e.12xlarge", 3600)
    assert GPU_HOURLY["ml.p5.4xlarge"] == 7.91


def test_arm_prices_with_recorded_instance(tmp_path, monkeypatch):
    monkeypatch.setattr(sm, "RECORD_DIR", tmp_path)
    sm.deploy(pool_clients(up="ml.g6e.24xlarge"), pool_cfg(tmp_path))
    arm = make_sagemaker_arm("sagemaker:q4", region="us-west-2")
    assert arm.instance == "ml.g6e.24xlarge" and arm.model == "qwen4-35b-a3b"
    assert make_sagemaker_arm("sagemaker:q4?instance=ml.p5.4xlarge").instance == "ml.p5.4xlarge"


def test_arm_refuses_to_guess_when_pool_unresolved(tmp_path, monkeypatch):
    monkeypatch.setattr(sm, "RECORD_DIR", tmp_path)
    sm.deploy(pool_clients(), pool_cfg(tmp_path), wait=False)
    with pytest.raises(ValueError, match="instance="):
        make_sagemaker_arm("sagemaker:q4")


def test_teardown_deletes_every_pool_model(tmp_path):
    c = pool_clients()
    sm.deploy(c, pool_cfg(tmp_path))
    done = sm.teardown(c, "q4", record_dir=tmp_path)
    deleted = [kw["ModelName"] for kw in c.sagemaker.of("delete_model")]
    # every possible pool name is tried, so a capacity-failed deploy (no record) leaves no model behind
    assert deleted == ["q4-model", "q4-model-p2", "q4-model-p3", "q4-model-p4", "q4-model-p5"]
    assert {"endpoint", "endpoint-config", "model", "model:q4-model-p2"} <= set(done)


@pytest.mark.parametrize(
    "kw, msg",
    [
        ({"instance": "ml.g5.2xlarge"}, "mutually exclusive"),
        ({"scale_to_zero": True}, "scale-to-zero"),
        ({"provision_timeout_s": 10}, "300..3600"),
        ({"instance_pool": ("ml.p5.4xlarge", "ml.p5.4xlarge")}, "distinct"),
        ({"instance_pool": tuple(f"ml.g6e.{i}xlarge" for i in range(6))}, "1..5"),
    ],
)
def test_invalid_pool_configs_rejected_before_any_call(tmp_path, kw, msg):
    c = pool_clients()
    with pytest.raises(ValueError, match=msg):
        sm.deploy(c, pool_cfg(tmp_path, **kw) if "instance_pool" not in kw else pool_cfg_with(tmp_path, kw))
    assert c.sagemaker.of("create_model") == []


def pool_cfg_with(tmp_path, kw):
    cfg = pool_cfg(tmp_path)
    for k, v in kw.items():
        object.__setattr__(cfg, k, v)
    return cfg


def test_cli_instance_pool_flag_parses_to_config(monkeypatch, capsys):
    seen = {}
    monkeypatch.setattr(sm, "deploy", lambda c, cfg, wait=True: seen.update(cfg=cfg) or {})
    rc = cli.main(
        ["deploy", "--model", "qwen4-35b-a3b", "--account", "1", "--role-arn", "r", "--endpoint", "q4",
         "--region", "us-west-2", "--instance-pool", "ml.p5.4xlarge, ml.g6e.12xlarge,ml.g6e.24xlarge"],
        clients=make(),
    )  # fmt: skip
    assert rc == 0 and seen["cfg"].instance_pool == POOL


def test_cli_rejects_pool_with_instance(capsys):
    rc = cli.main(
        ["deploy", "--model", "qwen4-35b-a3b", "--account", "1", "--role-arn", "r", "--region", "us-west-2",
         "--instance", "ml.p5.4xlarge", "--instance-pool", "ml.p5.4xlarge"],
        clients=make(),
    )  # fmt: skip
    assert rc == 2 and "mutually exclusive" in capsys.readouterr().err
