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

# DLC choice. Registry account 763104351884 hosts DLCs in the standard commercial regions (not GovCloud/China).
# Checked 2026-12-10 against https://aws.github.io/deep-learning-containers/reference/available_images/ : no
# py311/py312 CUDA 12.x pytorch-training GPU image is on the current list. The only current SageMaker GPU
# pytorch-training image is torch 2.10.0, py313, CUDA 13.0 (confidence high that it exists).
# UNVERIFIED: that unsloth, bitsandbytes and torch 2.10 / py313 / cu130 install together. Smoke-test with
# --max-steps before the full run, or pass a different image with --image (see DLC_ALTERNATIVE below).
DLC_ACCOUNT = "763104351884"
DLC_TAG = "2.10.0-gpu-py313-cu130-ubuntu22.04-sagemaker"
DLC_REPO = "pytorch-training"
# Alternative (medium confidence it exists; py312, cu130): the Hugging Face training image.
DLC_ALTERNATIVE = "huggingface-pytorch-training:2.11.0-transformers5.13.1-cu130-amzn2023"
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


def image_uri(region: str, repo_tag: str | None = None) -> str:
    """Default DLC, or repo_tag ('repo:tag', e.g. DLC_ALTERNATIVE), or a full image URI containing '/'."""
    if repo_tag and "/" in repo_tag:
        return repo_tag
    return f"{DLC_ACCOUNT}.dkr.ecr.{region}.amazonaws.com/{repo_tag or f'{DLC_REPO}:{DLC_TAG}'}"


def default_job_name() -> str:
    return "hrc-slm-qwen3-8b-" + time.strftime("%Y%m%d-%H%M%S")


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
    image: str | None = None,
    env: dict | None = None,
) -> dict:
    prefix = f"s3://{bucket}/hrc-slm"
    hp = {
        "sagemaker_program": ENTRY,
        "sagemaker_submit_directory": source_uri,
        "sagemaker_region": region,
        "config": "configs/qwen3-8b.yaml",
        **(hyperparameters or {}),
    }
    stopping: dict = {"MaxRuntimeInSeconds": max_runtime}
    req: dict = {
        "TrainingJobName": job_name,
        "RoleArn": role_arn,
        "AlgorithmSpecification": {"TrainingImage": image_uri(region, image), "TrainingInputMode": "File"},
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
        # CompressionType NONE (documented, default is GZIP): SageMaker uploads the files of /opt/ml/model as they
        # are under models/<job>/output/model/ (adapter/ and merged/), so serving can point straight at
        # .../output/model/merged/ with no download, untar or re-upload.
        # https://docs.aws.amazon.com/sagemaker/latest/dg/model-train-storage-uncompressed.html
        "OutputDataConfig": {"S3OutputPath": f"{prefix}/models", "CompressionType": "NONE"},
        "ResourceConfig": {"InstanceType": instance, "InstanceCount": 1, "VolumeSizeInGB": volume_gb},
        "StoppingCondition": stopping,
        # SageMaker expects every hyperparameter JSON-encoded (what the SDK does for script mode).
        "HyperParameters": {k: json.dumps(v) for k, v in hp.items()},
        "Environment": {"TOKENIZERS_PARALLELISM": "false", **(env or {})},
        "Tags": [{"Key": "project", "Value": "hrc-slm"}],
    }
    # Checkpoints sync to S3 on every job (not only spot): a job stopped at MaxRuntime can be relaunched with the
    # same S3 prefix and resumes from the last checkpoint (train.py resumes when checkpoint-* exists locally).
    req["CheckpointConfig"] = {"S3Uri": f"{prefix}/checkpoints/{job_name}/", "LocalPath": CHECKPOINT_LOCAL}
    if spot:
        stopping["MaxWaitTimeInSeconds"] = max_runtime * 2
        req["EnableManagedSpotTraining"] = True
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
    image: str | None = None,
    env: dict | None = None,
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
        image=image,
        env=env,
    )
    sm.create_training_job(**req)
    model_prefix = f"s3://{bucket}/hrc-slm/models/{job_name}/output/model/"
    return {
        "job_name": job_name,
        "region": region,
        "model_artifact": model_prefix,  # uncompressed: adapter/ and merged/ underneath
        "merged_model": model_prefix + "merged/",  # pass to 'serve deploy --model-s3'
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
