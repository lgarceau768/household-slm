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


def test_up_deploys_with_demo_settings_and_warns(calls, monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(demo_cli, "_exists", lambda c, ep: False)
    monkeypatch.setattr("hrc_slm.serve.sagemaker.recorded_instance", lambda ep, record_dir=None: None)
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
    assert cfg.region == "us-west-2" and cfg.model_s3 == demo_cli.MODEL_S3
    assert "AWS_BEARER_TOKEN_BEDROCK" not in os.environ
    assert "hrc-demo down" in capsys.readouterr().out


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
    assert rc == 1 and calls[0][1].endpoint == "e2" and calls[0][1].model_s3 == "s3://b/m/"


def test_down_verifies_gone(calls, monkeypatch):
    seq = iter([False])
    monkeypatch.setattr(demo_cli, "_exists", lambda c, ep: next(seq))
    assert demo_cli.main(["down"], clients=SimpleNamespace()) == 0
    monkeypatch.setattr(demo_cli, "_exists", lambda c, ep: True)
    assert demo_cli.main(["down"], clients=SimpleNamespace()) == 1


def test_status(monkeypatch, capsys):
    monkeypatch.setattr(demo_cli, "_exists", lambda c, ep: True)
    c = SimpleNamespace(sagemaker=FakeSM(True))
    assert demo_cli.main(["status"], clients=c) == 0
    out = capsys.readouterr().out
    assert "InService" in out and "uptime 2.0" in out and "$3.0" in out
    monkeypatch.setattr(demo_cli, "_exists", lambda c, ep: False)
    demo_cli.main(["status"], clients=c)
    assert "absent" in capsys.readouterr().out


def test_role_falls_back(monkeypatch):
    monkeypatch.setattr(demo_cli.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1, stdout=""))
    assert demo_cli.role_arn() == demo_cli.FALLBACK_ROLE_ARN
