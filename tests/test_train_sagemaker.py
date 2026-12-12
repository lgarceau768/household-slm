# ruff: noqa: RUF059, RUF012, SIM115
import json
import tarfile

import pytest

from hrc_slm.train import sagemaker_job as sj


class NotFound(Exception):
    response = {"Error": {"Code": "ValidationException", "Message": "Requested resource not found."}}


class FakeSM:
    def __init__(self, existing=()):
        self.existing = set(existing)
        self.created = []

    def describe_training_job(self, TrainingJobName):
        if TrainingJobName in self.existing:
            return {
                "TrainingJobStatus": "Completed",
                "SecondaryStatus": "Completed",
                "ModelArtifacts": {"S3ModelArtifacts": "s3://b/m.tar.gz"},
            }
        raise NotFound()

    def create_training_job(self, **kw):
        self.created.append(kw)


class FakeS3:
    def __init__(self):
        self.uploads = []

    def upload_file(self, path, bucket, key):
        self.uploads.append((path, bucket, key))


class FakeLogs:
    def filter_log_events(self, **kw):
        if kw.get("nextToken"):
            return {"events": [{"message": "b\n"}]}
        return {"events": [{"message": "a"}], "nextToken": "t"}


class FakeSession:
    def __init__(self, sm, s3, profile_name=None, region_name=None):
        self.sm, self.s3, self.profile, self.region_name = sm, s3, profile_name, region_name

    def client(self, name):
        return {"sagemaker": self.sm, "s3": self.s3, "logs": FakeLogs()}[name]


@pytest.fixture
def env(tmp_path, monkeypatch):
    sm, s3 = FakeSM(), FakeS3()
    seen = {}

    class B3:
        @staticmethod
        def Session(profile_name=None, region_name=None):
            seen.update(profile=profile_name, region=region_name)
            return FakeSession(sm, s3, profile_name, region_name)

    monkeypatch.setattr(sj, "_boto3", lambda: B3)
    for k in ("AWS_PROFILE", "AWS_REGION", "AWS_DEFAULT_REGION", "HRC_SLM_ROLE_ARN"):
        monkeypatch.delenv(k, raising=False)
    data = tmp_path / "sft"
    data.mkdir()
    (data / "train.jsonl").write_text("{}\n")
    (data / "dev.jsonl").write_text("{}\n")
    return sm, s3, seen, data, tmp_path


def test_resolve_region(monkeypatch):
    monkeypatch.delenv("AWS_REGION", raising=False)
    monkeypatch.delenv("AWS_DEFAULT_REGION", raising=False)
    assert sj.resolve_region() == "us-east-1"
    monkeypatch.setenv("AWS_REGION", "eu-west-1")
    assert sj.resolve_region() == "eu-west-1" and sj.resolve_region("us-west-2") == "us-west-2"


def test_launch(env):
    sm, s3, seen, data, tmp = env
    res = sj.launch(
        bucket="bk", role_arn="arn:role", job_name="job1", data_dir=data, profile="p", work_dir=tmp / "w",
        hyperparameters={"epochs": "2"},
    )  # fmt: skip
    assert seen == {"profile": "p", "region": "us-east-1"}
    assert res["model_artifact"] == "s3://bk/hrc-slm/models/job1/output/model/"
    assert res["merged_model"] == "s3://bk/hrc-slm/models/job1/output/model/merged/"
    req = sm.created[0]
    assert req["AlgorithmSpecification"]["TrainingImage"].endswith(sj.DLC_TAG)
    assert req["ResourceConfig"]["InstanceType"] == "ml.g5.2xlarge"
    assert "EnableManagedSpotTraining" not in req
    hp = {k: json.loads(v) for k, v in req["HyperParameters"].items()}
    assert hp["sagemaker_program"] == "run_train.py" and hp["epochs"] == "2"
    assert hp["sagemaker_submit_directory"] == "s3://bk/hrc-slm/code/job1/sourcedir.tar.gz"
    assert req["OutputDataConfig"] == {"S3OutputPath": "s3://bk/hrc-slm/models", "CompressionType": "NONE"}
    assert hp["config"] == "configs/qwen3-8b.yaml"
    assert req["CheckpointConfig"]["S3Uri"].endswith("/checkpoints/job1/")  # on-demand jobs checkpoint too
    assert req["Environment"] == {"TOKENIZERS_PARALLELISM": "false"}

    assert [c["ChannelName"] for c in req["InputDataConfig"]] == ["train", "dev"]
    keys = [u[2] for u in s3.uploads]
    assert "hrc-slm/data/job1/train/train.jsonl" in keys and "hrc-slm/code/job1/sourcedir.tar.gz" in keys
    for c in req["InputDataConfig"]:
        assert c["DataSource"]["S3DataSource"]["S3Uri"].startswith("s3://bk/hrc-slm/data/job1/")


def test_spot_and_role_env(env, monkeypatch):
    sm, s3, seen, data, tmp = env
    monkeypatch.setenv("HRC_SLM_ROLE_ARN", "arn:envrole")
    sj.launch(bucket="b", job_name="j", data_dir=data, spot=True, instance="ml.g6e.xlarge", region="us-west-2",
              work_dir=tmp / "w")  # fmt: skip
    req = sm.created[0]
    assert req["RoleArn"] == "arn:envrole" and req["EnableManagedSpotTraining"] is True
    assert req["CheckpointConfig"]["LocalPath"] == "/opt/ml/checkpoints"
    assert (
        req["StoppingCondition"]["MaxWaitTimeInSeconds"]
        == 2 * req["StoppingCondition"]["MaxRuntimeInSeconds"]
    )
    assert "us-west-2" in req["AlgorithmSpecification"]["TrainingImage"]


def test_image_override(env):
    sm, s3, seen, data, tmp = env
    sj.launch(
        bucket="b", role_arn="r", job_name="j1", data_dir=data, work_dir=tmp / "w", image=sj.DLC_ALTERNATIVE
    )
    sj.launch(
        bucket="b", role_arn="r", job_name="j2", data_dir=data, work_dir=tmp / "w", image="1.dkr.ecr.x/y:z"
    )
    assert sm.created[0]["AlgorithmSpecification"]["TrainingImage"].endswith(
        "/huggingface-pytorch-training:2.11.0-transformers5.13.1-cu130-amzn2023"
    )
    assert sm.created[1]["AlgorithmSpecification"]["TrainingImage"] == "1.dkr.ecr.x/y:z"


def test_refuses_existing_job(env):
    sm, s3, seen, data, tmp = env
    sm.existing.add("dup")
    with pytest.raises(ValueError, match="already exists"):
        sj.launch(bucket="b", role_arn="r", job_name="dup", data_dir=data, work_dir=tmp / "w")
    assert not sm.created and not s3.uploads


def test_requires_role_and_data(env, tmp_path):
    sm, s3, seen, data, tmp = env
    with pytest.raises(ValueError, match="role"):
        sj.launch(bucket="b", job_name="j", data_dir=data)
    with pytest.raises(FileNotFoundError):
        sj.launch(bucket="b", role_arn="r", job_name="j", data_dir=tmp_path / "none")


def test_source_tar(tmp_path):
    t = sj.build_source_tar(tmp_path / "o" / "s.tar.gz")
    names = tarfile.open(t).getnames()
    assert "run_train.py" in names and "requirements.txt" in names
    assert "hrc_slm/train/train.py" in names and "configs/qwen3-8b.yaml" in names
    assert not any("__pycache__" in n for n in names)


def test_status_and_logs(env):
    sm, *_ = env
    sm.existing.add("j")
    assert sj.status("j")["TrainingJobStatus"] == "Completed"
    assert sj.logs("j") == ["a", "b"]


def test_cli_build_sft_and_dispatch(tmp_path, monkeypatch, capsys):
    from hrc_slm.train.__main__ import main

    cat = tmp_path / "c.jsonl"
    cat.write_text(
        json.dumps(
            {
                "id": "x",
                "input": {"description": "d", "amount": -1},
                "target": {
                    "merchant_group": "m",
                    "category": "Groceries",
                    "subcategory": "s",
                    "kind": "spend",
                },
            }
        )
        + "\n"
    )
    main(["build-sft", "--cat", str(cat), "--out", str(tmp_path / "o.jsonl")])
    assert json.loads(capsys.readouterr().out)["cat"] == 1
    got = {}
    monkeypatch.setattr(sj, "launch", lambda **kw: got.update(kw) or {"job_name": "j"})
    main(["sagemaker", "--bucket", "b", "--role-arn", "r", "--hp", "epochs=2", "--spot", "--image", "r:t"])
    assert got["hyperparameters"] == {"epochs": "2"} and got["spot"] is True and got["image"] == "r:t"


def test_env_passthrough():
    req = sj.build_request(job_name="j", role_arn="r", bucket="b", region="us-west-2", source_uri="s3://b/x",
                           env={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})  # fmt: skip
    assert req["Environment"]["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    assert req["Environment"]["TOKENIZERS_PARALLELISM"] == "false"
