"""Evaluate a merged model inside a SageMaker (spot) training job instead of a real-time endpoint.

Why: SageMaker hosting has no spot and endpoint GPU capacity is what blocked the 2026-12-14/15 evals; managed spot
training got GPUs in minutes. The job starts vLLM on localhost with the endpoint profile's settings and runs the same
eval harness against it (hrc_slm.eval.spot_eval_job), so the result files are the ones an endpoint run writes.

    uv run --group aws python -m hrc_slm.eval.spot_eval launch --model-s3 s3://B/.../merged/ --name hrc-slm-v31 \
        --sets agent_test,agent_heldout,probes_locked --bucket B --instance ml.g7e.2xlarge --spot
    uv run --group aws python -m hrc_slm.eval.spot_eval status --job JOB
    uv run --group aws python -m hrc_slm.eval.spot_eval fetch --job JOB          # into results/

Job image: the AWS vLLM DLC (the one the gemma4 / minicpm5 serving profiles use), with ContainerEntrypoint and
ContainerArguments overriding its serving entrypoint. Rationale and the rejected alternatives: docs/tech/spot-eval.md.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import tarfile
import time
from pathlib import Path

from hrc_slm import pricing
from hrc_slm.eval import spot_eval_job as job
from hrc_slm.serve import sagemaker as sm
from hrc_slm.train import sagemaker_job as sj

PKG_ROOT = Path(__file__).resolve().parents[2]
IMAGE_REPO_TAG = (
    sm.GEMMA4_DLC_REPO_TAG
)  # vllm:0.35.0-gpu-py314-cu132-ubuntu24.04-sagemaker (UNVERIFIED as a training image)
DEFAULT_INSTANCE = "ml.g7e.2xlarge"
DEFAULT_MAX_RUNTIME = 2 * 3600
DEFAULT_VOLUME_GB = 100  # 19 GB model, vLLM caches, results
PREFIX = "hrc-slm"
# Hourly price used for the cost field of result files and for the worst-case figure when the pricing table has no
# entry. ml.g7e.2xlarge: the spot price billed on the 9B v3 training job (4,846 s = $5.66, docs/tech/costs.md).
EXTRA_HOURLY = {"ml.g7e.2xlarge": 4.20}
# SageMaker runs: docker run --entrypoint <entry[0]> image <entry[1:]> <arguments>; bash -c "<script>" spot_eval ARGS.
ENTRY_SCRIPT = (
    "set -e; mkdir -p /opt/ml/code; tar xzf /opt/ml/input/data/code/sourcedir.tar.gz -C /opt/ml/code; "
    'cd /opt/ml/code; exec python3 -m hrc_slm.eval.spot_eval_job "$@"'
)
LOCAL_CODE_FILES = ("scripts/patch_chat_template.py",)


def hourly_price(instance: str, override: float | None = None) -> float | None:
    return override or pricing.GPU_HOURLY.get(instance) or EXTRA_HOURLY.get(instance)


def default_job_name(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:30].strip("-")
    return f"hrc-slm-eval-{slug}-{time.strftime('%m%d-%H%M%S')}"


def build_source_tar(dest: str | Path, root: Path = PKG_ROOT) -> Path:
    """tar.gz with hrc_slm/ and the chat-template patch script; the container untars it into /opt/ml/code."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)

    def keep(ti: tarfile.TarInfo):
        return None if "__pycache__" in ti.name or ti.name.endswith(".pyc") else ti

    with tarfile.open(dest, "w:gz") as tar:
        tar.add(root / "hrc_slm", arcname="hrc_slm", filter=keep)
        for rel in LOCAL_CODE_FILES:
            tar.add(root / rel, arcname=rel)
    return dest


def data_files(sets: list[job.EvalSet]) -> list[str]:
    return sorted({s.data for s in sets})


def _channel(name: str, uri: str) -> dict:
    return {
        "ChannelName": name,
        "DataSource": {
            "S3DataSource": {
                "S3DataType": "S3Prefix",
                "S3Uri": uri,
                "S3DataDistributionType": "FullyReplicated",
            }
        },
    }


def build_request(
    *,
    job_name: str,
    role_arn: str,
    bucket: str,
    region: str,
    model_s3: str,
    name: str,
    sets: list[str],
    instance: str = DEFAULT_INSTANCE,
    spot: bool = False,
    max_runtime: int = DEFAULT_MAX_RUNTIME,
    model: str = "qwen3.5-9b",
    concurrency: int = job.DEFAULT_CONCURRENCY,
    limit: int | None = None,
    price_per_hour: float | None = None,
    image: str | None = None,
) -> dict:
    prefix = f"s3://{bucket}/{PREFIX}"
    args = ["--name", name, "--model", model, "--instance", instance, "--sets", ",".join(sets)]
    args += ["--concurrency", str(concurrency)]
    if limit:
        args += ["--limit", str(limit)]
    if instance not in pricing.GPU_HOURLY:
        price = hourly_price(instance, price_per_hour)
        if not price:
            raise ValueError(f"no hourly price known for {instance}: pass --price-per-hour")
        args += ["--price-per-hour", str(price)]
    stopping: dict = {"MaxRuntimeInSeconds": max_runtime}
    req: dict = {
        "TrainingJobName": job_name,
        "RoleArn": role_arn,
        "AlgorithmSpecification": {
            "TrainingImage": sj.image_uri(region, image or IMAGE_REPO_TAG),
            "TrainingInputMode": "File",
            "ContainerEntrypoint": ["/bin/bash", "-c", ENTRY_SCRIPT, "spot_eval"],
            "ContainerArguments": args,
        },
        "InputDataConfig": [
            _channel("model", sm.as_prefix(model_s3)),
            _channel("code", f"{prefix}/eval-code/{job_name}/"),
            _channel("evalsets", f"{prefix}/eval-data/{job_name}/"),
        ],
        # NONE: files of /opt/ml/model land as they are under <job>/output/model/ (results/..., spot_eval_summary.json).
        "OutputDataConfig": {"S3OutputPath": f"{prefix}/eval-models", "CompressionType": "NONE"},
        "ResourceConfig": {"InstanceType": instance, "InstanceCount": 1, "VolumeSizeInGB": DEFAULT_VOLUME_GB},
        "StoppingCondition": stopping,
        # Result files are written here while the job runs: kept on a spot interruption (the job resumes and skips
        # finished sets) and readable from S3 even if the job fails (/opt/ml/model is only uploaded on success).
        "CheckpointConfig": {
            "S3Uri": f"{prefix}/eval-checkpoints/{job_name}/",
            "LocalPath": sj.CHECKPOINT_LOCAL,
        },
        "Environment": {"PYTHONUNBUFFERED": "1", "VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1"},
        "Tags": [{"Key": "project", "Value": "hrc-slm"}],
    }
    if spot:
        stopping["MaxWaitTimeInSeconds"] = max_runtime * 2
        req["EnableManagedSpotTraining"] = True
    return req


def launch(
    *,
    model_s3: str,
    name: str,
    sets: str,
    bucket: str,
    role_arn: str | None = None,
    job_name: str | None = None,
    model: str = "qwen3.5-9b",
    instance: str = DEFAULT_INSTANCE,
    spot: bool = False,
    max_runtime: int = DEFAULT_MAX_RUNTIME,
    concurrency: int = job.DEFAULT_CONCURRENCY,
    limit: int | None = None,
    price_per_hour: float | None = None,
    image: str | None = None,
    profile: str | None = None,
    region: str | None = None,
    root: Path = PKG_ROOT,
    work_dir: str | Path = "outputs/spot_eval",
    dry_run: bool = False,
) -> dict:
    if not model_s3.startswith("s3://"):
        raise ValueError("--model-s3 must be an s3:// prefix of the merged model (same region as the job)")
    eval_sets = job.parse_sets(sets)
    private = [s.name for s in eval_sets if s.private]
    if private:
        raise SystemExit(
            f"refusing {private}: real household data never goes to S3; run it against an endpoint instead"
        )
    job.profile_env(model, instance)  # validates the serving profile
    role_arn = role_arn or os.environ.get("HRC_SLM_ROLE_ARN")
    if not role_arn and not dry_run:
        raise ValueError("role ARN required: --role-arn or HRC_SLM_ROLE_ARN")
    files = data_files(eval_sets)
    missing = [f for f in files if not (root / f).is_file()]
    if missing:
        raise FileNotFoundError(f"eval data missing locally: {missing}")
    job_name = job_name or default_job_name(name)
    sess = None if dry_run else sj._session(profile, region)
    region = sess.region_name if sess else sj.resolve_region(region)

    def request() -> dict:
        return build_request(
            job_name=job_name,
            role_arn=role_arn or "<role-arn>",
            bucket=bucket,
            region=region,
            model_s3=model_s3,
            name=name,
            sets=[s.name for s in eval_sets],
            instance=instance,
            spot=spot,
            max_runtime=max_runtime,
            model=model,
            concurrency=concurrency,
            limit=limit,
            price_per_hour=price_per_hour,
            image=image,
        )

    req = request()
    price = hourly_price(instance, price_per_hour)
    out = {
        "job_name": job_name,
        "region": region,
        "arm": f"sagemaker:{name}",
        "sets": [s.name for s in eval_sets],
        "private_data_uploaded": [s.data for s in eval_sets if s.private],
        "worst_case_usd": round(max_runtime / 3600 * price, 2)
        if price
        else None,  # hard cap: MaxRuntimeInSeconds
        "fetch": f"python -m hrc_slm.eval.spot_eval fetch --job {job_name} --region {region}",
    }
    if dry_run:
        return {**out, "request": req}
    sm_client = sess.client("sagemaker")
    if sj._job_exists(sm_client, job_name):
        raise ValueError(f"training job {job_name!r} already exists; pick a new --job-name")
    tar = build_source_tar(Path(work_dir) / job_name / "sourcedir.tar.gz", root)
    s3 = sess.client("s3")
    s3.upload_file(str(tar), bucket, f"{PREFIX}/eval-code/{job_name}/sourcedir.tar.gz")
    for rel in files:
        s3.upload_file(str(root / rel), bucket, f"{PREFIX}/eval-data/{job_name}/{rel}")
    sm_client.create_training_job(**req)
    return out


def fetch(
    job_name: str,
    dest: str | Path = "results",
    force: bool = False,
    checkpoints: bool = False,
    profile: str | None = None,
    region: str | None = None,
) -> dict:
    """Copy the job's result files into dest (default results/), same relative layout. Existing files are kept
    (result files are never overwritten) unless force. checkpoints=True reads the checkpoint prefix, for a failed
    or stopped job whose /opt/ml/model was not uploaded."""
    sess = sj._session(profile, region)
    d = sess.client("sagemaker").describe_training_job(TrainingJobName=job_name)
    if checkpoints:
        uri = d["CheckpointConfig"]["S3Uri"]
    else:
        uri = f"{d['OutputDataConfig']['S3OutputPath'].rstrip('/')}/{job_name}/output/model/"
    bucket, _, key = uri.removeprefix("s3://").partition("/")
    key = key.rstrip("/") + "/"
    s3 = sess.client("s3")
    dest = Path(dest)
    root = dest.resolve()
    got, skipped = [], []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=key + "results/"):
        for obj in page.get("Contents", []):
            rel = obj["Key"].removeprefix(key + "results/")
            if not rel or rel.endswith("/") or obj["Size"] == 0:
                continue
            target = (root / rel).resolve()
            if not target.is_relative_to(root) or target.suffix not in {".json", ".jsonl", ".txt", ".md"}:
                raise ValueError(f"refusing unexpected result key {obj['Key']!r}")
            if target.exists() and not force:
                skipped.append(str(target))
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            s3.download_file(bucket, obj["Key"], str(target))
            got.append(str(target))
    summary = None
    if not checkpoints:
        try:
            s3.download_file(
                bucket, key + "spot_eval_summary.json", str(dest / f"spot_eval_summary_{job_name}.json")
            )
            summary = json.loads((dest / f"spot_eval_summary_{job_name}.json").read_text())
        except Exception:  # noqa: BLE001 - absent when the job failed before writing it
            summary = None
    return {
        "status": d.get("TrainingJobStatus"),
        "billable_seconds": d.get("BillableTimeInSeconds"),
        "fetched": got,
        "skipped_existing": skipped,
        "summary": summary,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="hrc_slm.eval.spot_eval", description=__doc__.split("\n\n")[0])
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--profile", help="AWS profile (default: env AWS_PROFILE)")
    common.add_argument("--region", help="AWS region of the job and of the model bucket")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("launch", parents=[common], help="upload code and eval data, create the training job")
    s.add_argument("--model-s3", required=True, help="s3:// prefix of the merged model (in the job's region)")
    s.add_argument("--name", required=True, help="arm name: files are agent_sagemaker-<name>_<runid>.json")
    s.add_argument("--sets", required=True, help="comma-separated: " + ",".join(job.EVAL_SETS))
    s.add_argument("--bucket", required=True)
    s.add_argument("--role-arn")
    s.add_argument("--job-name")
    s.add_argument("--model", default="qwen3.5-9b", help="serving profile: its vLLM flags are reused")
    s.add_argument("--instance", default=DEFAULT_INSTANCE)
    s.add_argument("--spot", action="store_true", help="managed spot (max wait = 2 x max runtime)")
    s.add_argument("--max-runtime", type=int, default=DEFAULT_MAX_RUNTIME, help="seconds; the hard cost cap")
    s.add_argument("--concurrency", type=int, default=job.DEFAULT_CONCURRENCY)
    s.add_argument(
        "--limit", type=int, help="first N rows/tasks per set (smoke test; files get a _limitN runid)"
    )
    s.add_argument("--price-per-hour", type=float, help="for instances missing from hrc_slm.pricing")
    s.add_argument("--image", help="repo:tag in the DLC account, or a full image URI (default: the vLLM DLC)")
    s.add_argument(
        "--dry-run", action="store_true", help="print the job request and worst-case cost; no AWS call"
    )
    t = sub.add_parser("status", parents=[common], help="describe a job")
    t.add_argument("--job", required=True)
    f = sub.add_parser("fetch", parents=[common], help="download result files into results/")
    f.add_argument("--job", required=True)
    f.add_argument("--dest", default="results")
    f.add_argument("--force", action="store_true", help="overwrite existing files")
    f.add_argument(
        "--checkpoints", action="store_true", help="read the checkpoint prefix (failed/stopped job)"
    )
    a = ap.parse_args(argv)
    if a.cmd == "launch":
        out = launch(
            model_s3=a.model_s3,
            name=a.name,
            sets=a.sets,
            bucket=a.bucket,
            role_arn=a.role_arn,
            job_name=a.job_name,
            model=a.model,
            instance=a.instance,
            spot=a.spot,
            max_runtime=a.max_runtime,
            concurrency=a.concurrency,
            limit=a.limit,
            price_per_hour=a.price_per_hour,
            image=a.image,
            profile=a.profile,
            region=a.region,
            dry_run=a.dry_run,
        )
    elif a.cmd == "status":
        out = sj.status(a.job, a.profile, a.region)
    else:
        out = fetch(a.job, a.dest, a.force, a.checkpoints, a.profile, a.region)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
