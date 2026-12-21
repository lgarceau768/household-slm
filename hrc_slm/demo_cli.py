"""hrc-demo: turn the demo model endpoint on and off. Without it the HRC app's categorize and Ask fail.

uv run hrc-demo up|down|status   (about $1.52-2.80/h while up; always run down afterwards)

`up` tries REGIONS in order (North America only), each with the InstancePools fallback, copying the model into the
region's SageMaker default bucket when it is missing. The region it lands in is read back from the deploy record
(deploy/records/<endpoint>.json), so `status` and `down` find it. `--region R` pins one region (no fallback).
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
ACCOUNT = "175921209830"
# Regions tried in order by `up` (North America only, an operator decision for latency; D13).
REGIONS = ("us-west-2", "ca-central-1", "us-east-2", "us-east-1")
# Qwen3.5-9B v3 (data + pipeline v3), trained on spot g7e; the merged weights live in the region it was trained in.
MODEL_REGION = "us-west-2"  # canonical copy; regional copies are made on demand
MODEL_KEY = "hrc-slm/models/hrc-slm-qwen35-9b-v31s/output/model/merged/"
MODEL_S3 = f"s3://sagemaker-{MODEL_REGION}-{ACCOUNT}/{MODEL_KEY}"
MODEL = "qwen3.5-9b"
INSTANCE = "ml.g5.2xlarge"
# Capacity fallback (SageMaker InstancePools, max 5), in priority order: on 2026-12-14 g5.2xlarge and g6e.xlarge both
# had no capacity in us-west-2. 24 GB GPUs first (same settings as g5.2xlarge), then the 48 GB L40S types.
INSTANCE_POOL = ("ml.g5.2xlarge", "ml.g6.2xlarge", "ml.g5.4xlarge", "ml.g6e.xlarge", "ml.g6e.2xlarge")
USD_PER_HOUR = 1.52
FALLBACK_ROLE_ARN = f"arn:aws:iam::{ACCOUNT}:role/service-role/AmazonSageMaker-ExecutionRole-20261025T231315"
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
    p.add_argument("--region", default=None, help="pin one region (default: try REGIONS in order)")
    p.add_argument(
        "--model-s3", default=MODEL_S3, help="source of the merged model; copied per region when missing"
    )
    p.add_argument("--profile", default=os.environ.get("AWS_PROFILE") or "llm_class")
    p.add_argument(
        "--instance-pool",
        type=_instance_pool,
        default=INSTANCE_POOL,
        help="comma-separated subset of the default pool, e.g. to leave out a type another endpoint holds at its quota",
    )
    return p


def _instance_pool(s: str) -> tuple[str, ...]:
    pool = tuple(t.strip() for t in s.split(",") if t.strip())
    bad = [t for t in pool if t not in INSTANCE_POOL]
    if not pool or bad or len(set(pool)) != len(pool):
        raise argparse.ArgumentTypeError(f"pick distinct types from {', '.join(INSTANCE_POOL)}")
    return pool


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


def _make_clients(a, region: str):
    """One boto3 client set per region (tests inject a single fake for all regions via main(clients=...))."""
    if a.clients is not None:
        return a.clients
    from hrc_slm.serve import sagemaker as sm

    return sm.make_clients(a.profile, region)


def _recorded_region(endpoint: str) -> str | None:
    """The region the last `up` landed in (deploy record written by sm.deploy)."""
    import json

    from hrc_slm.serve import sagemaker as sm

    rec = sm.RECORD_DIR / f"{endpoint}.json"
    return json.loads(rec.read_text()).get("region") if rec.exists() else None


def _search_regions(a) -> list[str]:
    """Where an existing endpoint may be: the pinned region, else the recorded one, else every region."""
    if a.region:
        return [a.region]
    rec = _recorded_region(a.endpoint)
    return [rec] if rec else list(REGIONS)


def _regional_model(model_s3: str, region: str) -> str:
    """The same key in the region's SageMaker default bucket."""
    from hrc_slm.serve import sagemaker as sm

    _, key = sm.parse_s3_uri(model_s3)
    return f"s3://sagemaker-{region}-{ACCOUNT}/{key}"


def _source_region(model_s3: str) -> str:
    bucket = model_s3.removeprefix("s3://").split("/", 1)[0]
    parts = bucket.split("-")
    return "-".join(parts[1:4]) if bucket.startswith("sagemaker-") and len(parts) >= 5 else MODEL_REGION


def ensure_model(src_c, dst_c, src_s3: str, dst_s3: str) -> bool:
    """Copy the merged model into the regional bucket unless it is already there. True if a copy was made."""
    from hrc_slm.serve import sagemaker as sm

    if src_s3 == dst_s3:
        return False
    sb, sk = sm.parse_s3_uri(sm.as_prefix(src_s3))
    db, dk = sm.parse_s3_uri(sm.as_prefix(dst_s3))
    for c, b in ((src_c, sb), (dst_c, db)):
        c.s3.head_bucket(Bucket=b, ExpectedBucketOwner=ACCOUNT)  # raises if the bucket is not ours
    try:
        sm.check_model_prefix(dst_c, dst_s3)
        return False
    except ValueError:
        pass
    token = None
    n = 0
    while True:
        kw = {
            "Bucket": sb,
            "Prefix": sk,
            "ExpectedBucketOwner": ACCOUNT,
            **({"ContinuationToken": token} if token else {}),
        }
        page = src_c.s3.list_objects_v2(**kw)
        for obj in page.get("Contents", []):
            dst_c.s3.copy(
                {"Bucket": sb, "Key": obj["Key"]},
                db,
                dk + obj["Key"][len(sk) :],
                SourceClient=src_c.s3,
                # The source owner is checked above; managed copy rejects ExpectedSourceBucketOwner.
                ExtraArgs={"ExpectedBucketOwner": ACCOUNT},
            )
            n += 1
        token = page.get("NextContinuationToken")
        if not token:
            break
    if n == 0:
        raise ValueError(f"{src_s3} has no objects to copy")
    sm.check_model_prefix(dst_c, dst_s3)
    return True


def print_terraform(endpoint: str, region: str) -> None:
    """Point the app at the endpoint. Printed, never run: the operator applies it."""
    print("\nPoint the app at this endpoint (run yourself; the app needs it to categorize and Ask):")
    print(
        f"  terraform -chdir=infra apply -var app_sagemaker_endpoint={endpoint} -var app_sagemaker_region={region}"
    )
    print(
        "or set app_sagemaker_endpoint and app_sagemaker_region in infra/terraform.tfvars, then "
        "terraform -chdir=infra apply"
    )


def cmd_status(a) -> int:
    for region in _search_regions(a):
        c = _make_clients(a, region)
        if not _exists(c, a.endpoint):
            continue
        d = c.sagemaker.describe_endpoint(EndpointName=a.endpoint)
        hours = _uptime_hours(d["CreationTime"])
        inst, rate = _instance_and_rate(a.endpoint)
        print(
            f"{a.endpoint}: {d['EndpointStatus']}  region {region}  instance {inst}  uptime {hours:.2f} h  "
            f"about ${hours * rate:.2f} so far"
        )
        print("Run `uv run hrc-demo down` when you are done.")
        return 0
    print(f"{a.endpoint}: absent (not billing). Start it with: uv run hrc-demo up")
    return 0


def _deploy_in(c, a, region: str, model_s3: str) -> bool:
    from hrc_slm.serve import sagemaker as sm

    cfg = sm.DeployConfig(
        endpoint=a.endpoint,
        model_s3=model_s3,
        # Terraform's role only reads the us-west-2 bucket; other regions use the existing service role
        role_arn=role_arn() if region == REGIONS[0] else FALLBACK_ROLE_ARN,
        region=region,
        instance_pool=a.instance_pool,
        model=MODEL,
        max_instances=1,
    )
    try:
        sm.deploy(c, cfg)
        return True
    except Exception as e:  # noqa: BLE001 capacity exhausted in every pool of this region: clean up, try the next one
        print(f"deploy failed in {region}: {e}", file=sys.stderr)
        for item in sm.teardown(c, a.endpoint):
            print("cleaned up", item)
        return False


def cmd_up(a) -> int:
    from hrc_slm.serve.__main__ import run_smoke
    from hrc_slm.serve.arm import SageMakerArm

    regions = [a.region] if a.region else list(REGIONS)
    clients = {r: _make_clients(a, r) for r in regions}
    for r in regions:
        if _exists(clients[r], a.endpoint):
            print(
                f"error: {a.endpoint} already exists in {r}; run `uv run hrc-demo status` or `down`",
                file=sys.stderr,
            )
            return 2
    src_region = _source_region(a.model_s3)
    src_c = clients.get(src_region) or _make_clients(a, src_region)
    t0 = time.monotonic()
    landed = None
    for r in regions:
        c = clients[r]
        # A pinned region keeps the given URI as is; the fallback path uses the region's own default bucket.
        model_s3 = a.model_s3 if a.region else _regional_model(a.model_s3, r)
        print(f"== {r}: model {model_s3}")
        try:
            if not a.region and ensure_model(src_c, c, a.model_s3, model_s3):
                print(f"copied the model into {r}")
        except Exception as e:  # noqa: BLE001
            print(f"model copy to {r} failed: {e}", file=sys.stderr)
            continue
        os.environ["AWS_REGION"] = r
        if _deploy_in(c, a, r, model_s3):
            landed = r
            break
    if landed is None:
        print(f"error: no capacity in {', '.join(regions)}; nothing is billing", file=sys.stderr)
        return 3
    in_service_min = (time.monotonic() - t0) / 60
    inst, rate = _instance_and_rate(a.endpoint)
    print(f"{a.endpoint}: landed in {landed} on {inst} (recorded in deploy/records/{a.endpoint}.json)")
    arm = SageMakerArm(a.endpoint, inst, landed, a.profile, None, model=MODEL)
    report = run_smoke(arm)
    print(f"smoke: {'ok' if report['ok'] else 'FAILED'}")
    ready_min = (time.monotonic() - t0) / 60
    _record_startup(a.endpoint, inst, in_service_min, ready_min, report["ok"])
    print(f"startup: InService after {in_service_min:.1f} min, ready (smoke) after {ready_min:.1f} min")
    print_terraform(a.endpoint, landed)
    print(
        f"\n*** {a.endpoint} is billing about ${rate:.2f}/h on {inst} in {landed}. "
        "Run `uv run hrc-demo down` when finished. ***"
    )
    return 0 if report["ok"] else 1


def cmd_down(a) -> int:
    from hrc_slm.serve import sagemaker as sm

    rc = 0
    for region in _search_regions(a):
        c = _make_clients(a, region)
        # teardown also deletes every pool model (<endpoint>-model, -model-p2 ... -p5), recorded or not
        for item in sm.teardown(c, a.endpoint):
            print(f"[{region}] deleted", item)
        if _exists(c, a.endpoint):
            print(
                f"error: {a.endpoint} still exists in {region}; rerun `uv run hrc-demo down`", file=sys.stderr
            )
            rc = 1
        else:
            print(f"{a.endpoint}: gone from {region}, no longer billing")
    return rc


def main(argv: list[str] | None = None, clients=None) -> int:
    a = _parser().parse_args(argv)
    os.environ.pop("AWS_BEARER_TOKEN_BEDROCK", None)
    os.environ["AWS_PROFILE"] = a.profile
    os.environ["AWS_REGION"] = a.region or REGIONS[0]
    a.clients = clients
    return {"up": cmd_up, "down": cmd_down, "status": cmd_status}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
