"""Launch the training job as a SageMaker training job using boto3 only (no sagemaker SDK).

Container: the AWS Deep Learning Container for PyTorch training (GPU). It ships the SageMaker training
toolkit, which honors the `sagemaker_program` / `sagemaker_submit_directory` hyperparameters: it downloads our
source tarball, pip-installs requirements.txt from it, and runs the program with hyperparameters as argv.
"""

from __future__ import annotations

import json
import os
import tarfile
import time
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[2]

# DLC choice: pytorch-training 2.5.1, py311, CUDA 12.4, Ubuntu 22.04 (SageMaker flavour). Registry account
# 763104351884 hosts DLCs in the standard commercial regions (not GovCloud/China). Update here to bump.
DLC_ACCOUNT = "763104351884"
DLC_TAG = "2.5.1-gpu-py311-cu124-ubuntu22.04-sagemaker"
DLC_REPO = "pytorch-training"
INSTANCES = ("ml.g5.2xlarge", "ml.g6e.xlarge")  # 24GB A10G / 48GB L40S; others allowed with --instance
DEFAULT_INSTANCE = "ml.g5.2xlarge"
DEFAULT_MAX_RUNTIME = 8 * 3600
ENTRY = "run_train.py"
ENTRY_SOURCE = (
    "import sys\nsys.path.insert(0, '.')\nfrom hrc_slm.train.train import main\n\nmain(sys.argv[1:])\n"
)
LOG_GROUP = "/aws/sagemaker/TrainingJobs"
CHECKPOINT_LOCAL = "/opt/ml/checkpoints"


def _boto3():
    import boto3

    return boto3


def resolve_region(region: str | None = None) -> str:
    return region or os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "us-east-1"


def _session(profile: str | None, region: str | None):
    profile = profile or os.environ.get("AWS_PROFILE")
    return _boto3().Session(profile_name=profile, region_name=resolve_region(region))


def image_uri(region: str) -> str:
    return f"{DLC_ACCOUNT}.dkr.ecr.{region}.amazonaws.com/{DLC_REPO}:{DLC_TAG}"


def default_job_name() -> str:
    return "hrc-slm-qwen25-7b-" + time.strftime("%Y%m%d-%H%M%S")


def build_source_tar(dest: str | Path, root: Path = PKG_ROOT) -> Path:
    """tar.gz with hrc_slm/, configs/, requirements.txt and the run_train.py entry at the root."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)

    def keep(ti: tarfile.TarInfo):
        return None if "__pycache__" in ti.name or ti.name.endswith(".pyc") else ti

    with tarfile.open(dest, "w:gz") as tar:
        tar.add(root / "hrc_slm", arcname="hrc_slm", filter=keep)
        if (root / "configs").is_dir():
            tar.add(root / "configs", arcname="configs", filter=keep)
        tar.add(root / "hrc_slm/train/requirements-train.txt", arcname="requirements.txt")
        entry = dest.parent / ENTRY
        entry.write_text(ENTRY_SOURCE)
        tar.add(entry, arcname=ENTRY)
    return dest


def _job_exists(sm, name: str) -> bool:
    try:
        sm.describe_training_job(TrainingJobName=name)
        return True
    except Exception as e:  # botocore ClientError; not imported so tests need no botocore
        err = getattr(e, "response", {}).get("Error", {})
        if err.get("Code") == "ValidationException" and "not found" in err.get("Message", "").lower():
            return False
        raise


def build_request(
    *,
    job_name: str,
    role_arn: str,
    bucket: str,
    region: str,
    source_uri: str,
    instance: str = DEFAULT_INSTANCE,
    spot: bool = False,
    max_runtime: int = DEFAULT_MAX_RUNTIME,
    volume_gb: int = 200,
    hyperparameters: dict | None = None,
) -> dict:
    prefix = f"s3://{bucket}/hrc-slm"
    hp = {
        "sagemaker_program": ENTRY,
        "sagemaker_submit_directory": source_uri,
        "sagemaker_region": region,
        "config": "configs/qwen25-7b.yaml",
        **(hyperparameters or {}),
    }
    stopping: dict = {"MaxRuntimeInSeconds": max_runtime}
    req: dict = {
        "TrainingJobName": job_name,
        "RoleArn": role_arn,
        "AlgorithmSpecification": {"TrainingImage": image_uri(region), "TrainingInputMode": "File"},
        "InputDataConfig": [
            {
                "ChannelName": ch,
                "DataSource": {
                    "S3DataSource": {
                        "S3DataType": "S3Prefix",
                        "S3Uri": f"{prefix}/data/{job_name}/{ch}/",
                        "S3DataDistributionType": "FullyReplicated",
                    }
                },
            }
            for ch in ("train", "dev")
        ],
        "OutputDataConfig": {
            "S3OutputPath": f"{prefix}/models"
        },  # artifacts: models/<job>/output/model.tar.gz
        "ResourceConfig": {"InstanceType": instance, "InstanceCount": 1, "VolumeSizeInGB": volume_gb},
        "StoppingCondition": stopping,
        # SageMaker expects every hyperparameter JSON-encoded (what the SDK does for script mode).
        "HyperParameters": {k: json.dumps(v) for k, v in hp.items()},
        "Environment": {"TOKENIZERS_PARALLELISM": "false"},
        "Tags": [{"Key": "project", "Value": "hrc-slm"}],
    }
    if spot:
        stopping["MaxWaitTimeInSeconds"] = max_runtime * 2
        req["EnableManagedSpotTraining"] = True
        req["CheckpointConfig"] = {
            "S3Uri": f"{prefix}/checkpoints/{job_name}/",
            "LocalPath": CHECKPOINT_LOCAL,
        }
    return req


def launch(
    *,
    bucket: str,
    role_arn: str | None = None,
    job_name: str | None = None,
    data_dir: str | Path = "data/sft",
    instance: str = DEFAULT_INSTANCE,
    spot: bool = False,
    max_runtime: int = DEFAULT_MAX_RUNTIME,
    hyperparameters: dict | None = None,
    profile: str | None = None,
    region: str | None = None,
    root: Path = PKG_ROOT,
    work_dir: str | Path = "outputs/sagemaker",
) -> dict:
    role_arn = role_arn or os.environ.get("HRC_SLM_ROLE_ARN")
    if not role_arn:
        raise ValueError("role ARN required: --role-arn or HRC_SLM_ROLE_ARN")
    job_name = job_name or default_job_name()
    data_dir = Path(data_dir)
    files = {"train": data_dir / "train.jsonl", "dev": data_dir / "dev.jsonl"}
    for p in files.values():
        if not p.is_file():
            raise FileNotFoundError(f"{p} missing: run 'python -m hrc_slm.train build-sft' first")
    sess = _session(profile, region)
    region = sess.region_name
    sm = sess.client("sagemaker")
    if _job_exists(sm, job_name):
        raise ValueError(f"training job {job_name!r} already exists; pick a new --job-name")

    tar = build_source_tar(Path(work_dir) / job_name / "sourcedir.tar.gz", root)
    s3 = sess.client("s3")
    source_key = f"hrc-slm/code/{job_name}/sourcedir.tar.gz"
    s3.upload_file(str(tar), bucket, source_key)
    for ch, p in files.items():
        s3.upload_file(str(p), bucket, f"hrc-slm/data/{job_name}/{ch}/{p.name}")

    req = build_request(
        job_name=job_name,
        role_arn=role_arn,
        bucket=bucket,
        region=region,
        source_uri=f"s3://{bucket}/{source_key}",
        instance=instance,
        spot=spot,
        max_runtime=max_runtime,
        hyperparameters=hyperparameters,
    )
    sm.create_training_job(**req)
    return {
        "job_name": job_name,
        "region": region,
        "model_artifact": f"s3://{bucket}/hrc-slm/models/{job_name}/output/model.tar.gz",
    }


def status(job_name: str, profile: str | None = None, region: str | None = None) -> dict:
    d = _session(profile, region).client("sagemaker").describe_training_job(TrainingJobName=job_name)
    keys = (
        "TrainingJobStatus",
        "SecondaryStatus",
        "FailureReason",
        "BillableTimeInSeconds",
        "TrainingTimeInSeconds",
    )
    out = {k: d[k] for k in keys if k in d}
    out["model_artifact"] = d.get("ModelArtifacts", {}).get("S3ModelArtifacts")
    return out


def logs(job_name: str, profile: str | None = None, region: str | None = None, limit: int = 200) -> list[str]:
    cw = _session(profile, region).client("logs")
    lines: list[str] = []
    token = None
    while True:
        kw = {"logGroupName": LOG_GROUP, "logStreamNamePrefix": job_name}
        if token:
            kw["nextToken"] = token
        resp = cw.filter_log_events(**kw)
        lines += [e["message"].rstrip() for e in resp.get("events", [])]
        token = resp.get("nextToken")
        if not token:
            break
    return lines[-limit:]
