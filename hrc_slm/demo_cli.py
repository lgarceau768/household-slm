"""hrc-demo: turn the demo model endpoint on and off. Without it the HRC app's categorize and Ask fail.

uv run hrc-demo up|down|status   (about $1.52/h while up; always run down afterwards)
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ENDPOINT = "hrc-slm-demo"
REGION = "us-west-2"
MODEL_S3 = "s3://sagemaker-us-west-2-175921209830/hrc-slm/models/hrc-slm-qwen35-9b-v2c/output/model/merged/"
MODEL = "qwen3.5-9b"
INSTANCE = "ml.g5.2xlarge"
# Capacity fallback (SageMaker InstancePools, max 5), in priority order: on 2026-12-14 g5.2xlarge and g6e.xlarge both
# had no capacity in us-west-2. 24 GB GPUs first (same settings as g5.2xlarge), then the 48 GB L40S types.
INSTANCE_POOL = ("ml.g5.2xlarge", "ml.g6.2xlarge", "ml.g5.4xlarge", "ml.g6e.xlarge", "ml.g6e.2xlarge")
USD_PER_HOUR = 1.52
FALLBACK_ROLE_ARN = (
    "arn:aws:iam::175921209830:role/service-role/AmazonSageMaker-ExecutionRole-20261025T231315"
)
ROOT = Path(__file__).resolve().parent.parent
STARTUP_LOG = ROOT / "deploy" / "startup-times.jsonl"


def role_arn() -> str:
    """Terraform's execution role if the state has one, else the existing service role."""
    try:
        r = subprocess.run(
            ["terraform", f"-chdir={ROOT / 'infra'}", "output", "-raw", "execution_role_arn"],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if r.returncode == 0 and r.stdout.strip().startswith("arn:aws:iam::"):
            return r.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return FALLBACK_ROLE_ARN


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="hrc-demo", description=__doc__)
    p.add_argument("cmd", choices=["up", "down", "status"])
    p.add_argument("--endpoint", default=ENDPOINT)
    p.add_argument("--region", default=REGION)
    p.add_argument("--model-s3", default=MODEL_S3)
    p.add_argument("--profile", default=os.environ.get("AWS_PROFILE") or "llm_class")
    return p


def _uptime_hours(created: datetime, now: datetime | None = None) -> float:
    now = now or datetime.now(UTC)
    return max((now - created).total_seconds() / 3600, 0.0)


def _exists(c, endpoint: str) -> bool:
    from hrc_slm.serve import sagemaker as sm

    return sm.endpoint_exists(c, endpoint)


def _instance_and_rate(endpoint: str) -> tuple[str, float]:
    """The instance the deploy actually got (deploy record) and its hourly price; the first pool if unrecorded."""
    from hrc_slm.pricing import GPU_HOURLY
    from hrc_slm.serve import sagemaker as sm

    inst = sm.recorded_instance(endpoint) or INSTANCE_POOL[0]
    return inst, GPU_HOURLY.get(inst, USD_PER_HOUR)


def _record_startup(endpoint: str, instance: str, in_service_min: float, ready_min: float, ok: bool) -> None:
    """Append one line per `up` so the demo checklist can say how early to start the endpoint."""
    import json

    row = {
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
        "endpoint": endpoint,
        "model": MODEL,
        "instance": instance,
        "in_service_min": round(in_service_min, 1),
        "ready_min": round(ready_min, 1),
        "smoke_ok": ok,
    }
    STARTUP_LOG.parent.mkdir(parents=True, exist_ok=True)
    with STARTUP_LOG.open("a") as fh:
        fh.write(json.dumps(row) + "\n")


def cmd_status(c, a) -> int:
    if not _exists(c, a.endpoint):
        print(f"{a.endpoint}: absent (not billing). Start it with: uv run hrc-demo up")
        return 0
    d = c.sagemaker.describe_endpoint(EndpointName=a.endpoint)
    hours = _uptime_hours(d["CreationTime"])
    inst, rate = _instance_and_rate(a.endpoint)
    print(
        f"{a.endpoint}: {d['EndpointStatus']}  instance {inst}  uptime {hours:.2f} h  about ${hours * rate:.2f} so far"
    )
    print("Run `uv run hrc-demo down` when you are done.")
    return 0


def cmd_up(c, a) -> int:
    from hrc_slm.serve import sagemaker as sm
    from hrc_slm.serve.__main__ import run_smoke
    from hrc_slm.serve.arm import SageMakerArm

    if _exists(c, a.endpoint):
        print(f"error: {a.endpoint} already exists; run `uv run hrc-demo status` or `down`", file=sys.stderr)
        return 2
    cfg = sm.DeployConfig(
        endpoint=a.endpoint,
        model_s3=a.model_s3,
        role_arn=role_arn(),
        region=a.region,
        instance_pool=INSTANCE_POOL,
        model=MODEL,
        max_instances=1,
    )
    t0 = time.monotonic()
    sm.deploy(c, cfg)
    in_service_min = (time.monotonic() - t0) / 60
    inst, rate = _instance_and_rate(a.endpoint)
    arm = SageMakerArm(a.endpoint, inst, a.region, a.profile, None, model=MODEL)
    report = run_smoke(arm)
    print(f"smoke: {'ok' if report['ok'] else 'FAILED'}")
    ready_min = (time.monotonic() - t0) / 60
    _record_startup(a.endpoint, inst, in_service_min, ready_min, report["ok"])
    print(f"startup: InService after {in_service_min:.1f} min, ready (smoke) after {ready_min:.1f} min")
    print(
        f"\n*** {a.endpoint} is billing about ${rate:.2f}/h on {inst}. Run `uv run hrc-demo down` when finished. ***"
    )
    return 0 if report["ok"] else 1


def cmd_down(c, a) -> int:
    from hrc_slm.serve import sagemaker as sm

    for item in sm.teardown(c, a.endpoint):
        print("deleted", item)
    if _exists(c, a.endpoint):
        print(f"error: {a.endpoint} still exists; rerun `uv run hrc-demo down`", file=sys.stderr)
        return 1
    print(f"{a.endpoint}: gone, no longer billing")
    return 0


def main(argv: list[str] | None = None, clients=None) -> int:
    a = _parser().parse_args(argv)
    os.environ.pop("AWS_BEARER_TOKEN_BEDROCK", None)
    os.environ["AWS_PROFILE"] = a.profile
    os.environ["AWS_REGION"] = a.region
    if clients is None:
        from hrc_slm.serve import sagemaker as sm

        clients = sm.make_clients(a.profile, a.region)
    return {"up": cmd_up, "down": cmd_down, "status": cmd_status}[a.cmd](clients, a)


if __name__ == "__main__":
    raise SystemExit(main())
