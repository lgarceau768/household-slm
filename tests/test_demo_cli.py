import json
import os
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from hrc_slm import demo_cli
from hrc_slm.serve import sagemaker as sm


class FakeSM:
    def __init__(self, exists=False, created=None):
        self.exists = exists
        self.created = created or datetime.now(UTC) - timedelta(hours=2)

    def describe_endpoint(self, EndpointName):
        if not self.exists:
            raise sm_not_found()
        return {"EndpointStatus": "InService", "CreationTime": self.created}


def sm_not_found():
    e = Exception("ValidationException: Could not find endpoint")
    e.response = {"Error": {"Code": "ValidationException", "Message": "Could not find endpoint"}}
    return e


@pytest.fixture(autouse=True)
def _startup_log(monkeypatch, tmp_path):
    monkeypatch.setattr(demo_cli, "STARTUP_LOG", tmp_path / "startup-times.jsonl")


@pytest.fixture
def calls(monkeypatch):
    log = []
    monkeypatch.setattr(sm, "deploy", lambda c, cfg, wait=True: log.append(("deploy", cfg)) or {})
    monkeypatch.setattr(sm, "teardown", lambda c, ep: log.append(("teardown", ep)) or ["endpoint"])
    monkeypatch.setattr(demo_cli, "role_arn", lambda: "arn:aws:iam::1:role/x")
    monkeypatch.setattr("hrc_slm.serve.__main__.run_smoke", lambda arm: {"ok": True})
    monkeypatch.setattr("hrc_slm.serve.arm.SageMakerArm", lambda *a, **k: SimpleNamespace())
    return log


@pytest.fixture(autouse=True)
def _record_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(sm, "RECORD_DIR", tmp_path / "records")


def _no_instance(monkeypatch):
    monkeypatch.setattr("hrc_slm.serve.sagemaker.recorded_instance", lambda ep, record_dir=None: None)


def test_defaults_are_v3_and_four_regions():
    assert "hrc-slm-qwen35-9b-v31s" in demo_cli.MODEL_S3 and "v2c" not in demo_cli.MODEL_S3
    assert demo_cli.REGIONS == ("us-west-2", "ca-central-1", "us-east-2", "us-east-1")


def test_up_deploys_with_demo_settings_and_warns(calls, monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(demo_cli, "_exists", lambda c, ep: False)
    monkeypatch.setattr(demo_cli, "ensure_model", lambda *a: True)
    _no_instance(monkeypatch)
    log = tmp_path / "startup-times.jsonl"
    monkeypatch.setattr(demo_cli, "STARTUP_LOG", log)
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "x")
    assert demo_cli.main(["up"], clients=SimpleNamespace()) == 0
    row = json.loads(log.read_text().splitlines()[0])
    assert (
        row["endpoint"] == "hrc-slm-demo"
        and row["smoke_ok"] is True
        and row["ready_min"] >= row["in_service_min"]
    )
    cfg = calls[0][1]
    assert (cfg.endpoint, cfg.model, cfg.instance, cfg.max_instances) == (
        "hrc-slm-demo",
        "qwen3.5-9b",
        None,
        1,
    )
    assert cfg.instance_pool == demo_cli.INSTANCE_POOL and cfg.instance_pool[0] == "ml.g5.2xlarge"
    from hrc_slm.pricing import GPU_HOURLY

    assert all(i in GPU_HOURLY for i in cfg.instance_pool)
    cfg.validate_pool()
    assert cfg.region == "us-west-2" and cfg.model_s3.startswith("s3://sagemaker-us-west-2-")
    assert cfg.model_s3.endswith(demo_cli.MODEL_KEY)
    assert "AWS_BEARER_TOKEN_BEDROCK" not in os.environ
    out = capsys.readouterr().out
    assert "hrc-demo down" in out
    assert "app_sagemaker_endpoint=hrc-slm-demo" in out and "app_sagemaker_region=us-west-2" in out
    assert "terraform -chdir=infra apply" in out


def test_up_falls_back_through_regions_in_order(monkeypatch, tmp_path, capsys):
    tried, torn = [], []

    def deploy(c, cfg, wait=True):
        tried.append((cfg.region, cfg.model_s3, cfg.role_arn))
        if cfg.region in ("us-west-2", "ca-central-1"):
            raise RuntimeError("InsufficientInstanceCapacity")
        return {}

    monkeypatch.setattr(sm, "deploy", deploy)
    monkeypatch.setattr(sm, "teardown", lambda c, ep: torn.append(ep) or ["endpoint"])
    monkeypatch.setattr(demo_cli, "role_arn", lambda: "arn:aws:iam::1:role/tf")
    monkeypatch.setattr(demo_cli, "_exists", lambda c, ep: False)
    monkeypatch.setattr(demo_cli, "ensure_model", lambda *a: True)
    _no_instance(monkeypatch)
    monkeypatch.setattr("hrc_slm.serve.__main__.run_smoke", lambda arm: {"ok": True})
    seen = []
    monkeypatch.setattr("hrc_slm.serve.arm.SageMakerArm", lambda *a, **k: seen.append(a) or SimpleNamespace())
    assert demo_cli.main(["up"], clients=SimpleNamespace()) == 0
    assert [t[0] for t in tried] == ["us-west-2", "ca-central-1", "us-east-2"]
    assert tried[0][2] == "arn:aws:iam::1:role/tf" and tried[1][2] == demo_cli.FALLBACK_ROLE_ARN
    assert (
        tried[2][1] != demo_cli.MODEL_S3 and "us-east-2" in tried[2][1]
    )  # regional copy, not the us-west-2 source
    assert torn == ["hrc-slm-demo", "hrc-slm-demo"]
    assert seen[0][2] == "us-east-2"
    out = capsys.readouterr().out
    assert "landed in us-east-2" in out and "app_sagemaker_region=us-east-2" in out


def test_up_no_capacity_anywhere(monkeypatch, capsys):
    def boom(c, cfg, wait=True):
        raise RuntimeError("no capacity")

    monkeypatch.setattr(sm, "deploy", boom)
    monkeypatch.setattr(sm, "teardown", lambda c, ep: [])
    monkeypatch.setattr(demo_cli, "_exists", lambda c, ep: False)
    monkeypatch.setattr(demo_cli, "ensure_model", lambda *a: False)
    assert demo_cli.main(["up"], clients=SimpleNamespace()) == 3
    assert "nothing is billing" in capsys.readouterr().err


def test_up_refuses_existing(calls, monkeypatch):
    monkeypatch.setattr(demo_cli, "_exists", lambda c, ep: True)
    assert demo_cli.main(["up"], clients=SimpleNamespace()) == 2
    assert calls == []


def test_up_overrides_and_failed_smoke(calls, monkeypatch):
    monkeypatch.setattr(demo_cli, "_exists", lambda c, ep: False)
    monkeypatch.setattr("hrc_slm.serve.__main__.run_smoke", lambda arm: {"ok": False})
    rc = demo_cli.main(
        ["up", "--endpoint", "e2", "--region", "us-east-1", "--model-s3", "s3://b/m/"],
        clients=SimpleNamespace(),
    )
    assert rc == 1 and len(calls) == 1  # pinned region: no fallback
    assert calls[0][1].endpoint == "e2" and calls[0][1].model_s3 == "s3://b/m/"
    assert calls[0][1].region == "us-east-1"


class FakeS3:
    def __init__(self, keys=()):
        self.keys = list(keys)
        self.copied = []
        self.owner_checks = []

    def head_bucket(self, Bucket, ExpectedBucketOwner):
        self.owner_checks.append((Bucket, ExpectedBucketOwner))

    def list_objects_v2(self, Bucket, Prefix, MaxKeys=None, **kw):
        return {"Contents": [{"Key": k} for k in self.keys if k.startswith(Prefix)]}

    def copy(self, src, bucket, key, SourceClient=None, ExtraArgs=None):
        assert ExtraArgs == {"ExpectedBucketOwner": demo_cli.ACCOUNT}
        self.copied.append((src["Key"], bucket, key))
        self.keys.append(key)


def test_ensure_model_copies_when_missing_and_skips_when_present():
    k = "hrc-slm/models/j/output/model/merged/"
    src = SimpleNamespace(s3=FakeS3([k + "config.json", k + "w.safetensors"]))
    dst = SimpleNamespace(s3=FakeS3())
    assert demo_cli.ensure_model(src, dst, f"s3://sb/{k}", f"s3://db/{k}") is True
    assert dst.s3.copied == [
        (k + "config.json", "db", k + "config.json"),
        (k + "w.safetensors", "db", k + "w.safetensors"),
    ]
    assert demo_cli.ensure_model(src, dst, f"s3://sb/{k}", f"s3://db/{k}") is False
    assert len(dst.s3.copied) == 2
    assert dst.s3.owner_checks[0] == ("db", demo_cli.ACCOUNT) and src.s3.owner_checks[0] == (
        "sb",
        demo_cli.ACCOUNT,
    )
    assert demo_cli.ensure_model(src, dst, f"s3://sb/{k}", f"s3://sb/{k}") is False


def test_ensure_model_empty_source_raises():
    with pytest.raises(ValueError):
        demo_cli.ensure_model(
            SimpleNamespace(s3=FakeS3()), SimpleNamespace(s3=FakeS3()), "s3://a/m/", "s3://b/m/"
        )


def _record(tmp_path, region):
    d = tmp_path / "records"
    d.mkdir(exist_ok=True)
    (d / "hrc-slm-demo.json").write_text(json.dumps({"endpoint": "hrc-slm-demo", "region": region}))


def test_down_uses_recorded_region(calls, monkeypatch, tmp_path, capsys):
    _record(tmp_path, "ca-central-1")
    made = []
    monkeypatch.setattr(demo_cli, "_make_clients", lambda a, r: made.append(r) or SimpleNamespace())
    monkeypatch.setattr(demo_cli, "_exists", lambda c, ep: False)
    assert demo_cli.main(["down"]) == 0
    assert made == ["ca-central-1"] and calls == [("teardown", "hrc-slm-demo")]
    assert "ca-central-1" in capsys.readouterr().out


def test_down_without_record_sweeps_all_regions(calls, monkeypatch):
    made = []
    monkeypatch.setattr(demo_cli, "_make_clients", lambda a, r: made.append(r) or SimpleNamespace())
    monkeypatch.setattr(demo_cli, "_exists", lambda c, ep: False)
    assert demo_cli.main(["down"]) == 0
    assert tuple(made) == demo_cli.REGIONS


def test_down_verifies_gone(calls, monkeypatch, tmp_path):
    _record(tmp_path, "us-east-2")
    monkeypatch.setattr(demo_cli, "_exists", lambda c, ep: False)
    assert demo_cli.main(["down"], clients=SimpleNamespace()) == 0
    monkeypatch.setattr(demo_cli, "_exists", lambda c, ep: True)
    assert demo_cli.main(["down"], clients=SimpleNamespace()) == 1


def test_teardown_deletes_pool_models(tmp_path):
    deleted = []
    ok = lambda **kw: {}
    smc = SimpleNamespace(
        delete_inference_component=ok,
        delete_endpoint=ok,
        delete_endpoint_config=ok,
        delete_model=lambda ModelName: deleted.append(ModelName),
    )
    aas = SimpleNamespace(describe_scaling_policies=lambda **kw: {}, deregister_scalable_target=ok)
    cw = SimpleNamespace(delete_alarms=ok)
    c = sm.Clients(smc, None, cw, aas, sleep=lambda s: None)
    smc.describe_inference_component = lambda InferenceComponentName: (_ for _ in ()).throw(sm_not_found())
    sm.teardown(c, "hrc-slm-demo", record_dir=tmp_path)
    assert {f"hrc-slm-demo-model-p{i}" for i in range(2, 6)} <= set(
        deleted
    ) and "hrc-slm-demo-model" in deleted


def test_status_finds_recorded_region(monkeypatch, capsys, tmp_path):
    _record(tmp_path, "us-east-2")
    _no_instance(monkeypatch)
    monkeypatch.setattr(demo_cli, "_exists", lambda c, ep: True)
    c = SimpleNamespace(sagemaker=FakeSM(True))
    assert demo_cli.main(["status"], clients=c) == 0
    out = capsys.readouterr().out
    assert "InService" in out and "region us-east-2" in out and "uptime 2.0" in out and "$3.0" in out
    monkeypatch.setattr(demo_cli, "_exists", lambda c, ep: False)
    demo_cli.main(["status"], clients=c)
    assert "absent" in capsys.readouterr().out


def test_role_falls_back(monkeypatch):
    monkeypatch.setattr(demo_cli.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1, stdout=""))
    assert demo_cli.role_arn() == demo_cli.FALLBACK_ROLE_ARN


def test_up_instance_pool_narrows_the_default_pool(calls, monkeypatch):
    monkeypatch.setattr(demo_cli, "_exists", lambda c, ep: False)
    monkeypatch.setattr(demo_cli, "ensure_model", lambda *a: True)
    _no_instance(monkeypatch)
    monkeypatch.setattr(demo_cli, "STARTUP_LOG", sm.RECORD_DIR / "startup.jsonl")
    argv = ["up", "--region", "us-east-2", "--instance-pool", "ml.g5.2xlarge, ml.g5.4xlarge"]
    assert demo_cli.main(argv, clients=SimpleNamespace()) == 0
    assert calls[0][1].instance_pool == ("ml.g5.2xlarge", "ml.g5.4xlarge")


@pytest.mark.parametrize("pool", ["ml.p5.48xlarge", "", "ml.g5.2xlarge,ml.g5.2xlarge"])
def test_instance_pool_rejects_types_outside_the_default_pool(pool):
    with pytest.raises(SystemExit):
        demo_cli._parser().parse_args(["up", "--instance-pool", pool])
