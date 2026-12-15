import io
import json
import tarfile
import urllib.error
from argparse import Namespace
from pathlib import Path

import pytest

from hrc_slm import pricing
from hrc_slm.eval import agent_runner, arms, spot_eval
from hrc_slm.eval import spot_eval_job as job
from hrc_slm.serve import sagemaker as sm
from hrc_slm.serve.client import InferenceError
from tests.fakes import make_row


class FakeProc:
    def __init__(self, exits_with=None):
        self.returncode = exits_with
        self.terminated = False

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True
        self.returncode = 0

    def wait(self, timeout=None):
        return self.returncode


class FakeResp:
    def __init__(self, body: bytes = b"{}", status: int = 200):
        self._b, self.status = body, status

    def read(self):
        return self._b

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


# --- vLLM flags ----------------------------------------------------------------------------------------------------


def test_flags_match_the_endpoint_profile_for_qwen35():
    argv = job.vllm_argv("qwen3.5-9b", "ml.g7e.2xlarge", Path("/m"), Path("/t.jinja"))
    flags = " ".join(argv)
    assert "--model /m" in flags and "--host 127.0.0.1" in flags
    assert "--tool-call-parser qwen3_coder" in flags and "--enable-auto-tool-choice" in flags
    assert "--dtype bfloat16" in flags and "--max-model-len 16384" in flags
    assert "--language-model-only" in argv and "--tensor-parallel-size 1" in flags
    assert "--chat-template /t.jinja" in flags
    assert "--enforce-eager" not in argv  # only the 24 GB cards need it
    assert not any(x in argv for x in ("--rolling-batch", "--hf-model-id"))  # LMI-only keys are dropped


def test_small_gpu_gets_the_endpoint_overrides():
    flags = " ".join(job.vllm_argv("qwen3.5-9b", "ml.g5.2xlarge", Path("/m"), None))
    assert "--enforce-eager" in flags and "--gpu-memory-utilization 0.95" in flags
    assert "--chat-template" not in flags


def test_dlc_profile_env_and_hub_profiles():
    flags = " ".join(job.vllm_argv("gemma4-12b", "ml.g6e.xlarge", Path("/m"), None))
    assert "--tool-call-parser gemma4" in flags and "--dtype bfloat16" in flags and "--model /m" in flags
    with pytest.raises(ValueError, match="Hub"):
        job.profile_env("qwen4-35b-a3b", "ml.p5.4xlarge")
    with pytest.raises(ValueError, match="unknown serving profile"):
        job.profile_env("nope", "ml.g5.2xlarge")


def test_chat_template_is_patched_to_thinking_off(tmp_path):
    (tmp_path / "chat_template.jinja").write_text(
        "a {%- if enable_thinking is defined and enable_thinking is false %} b"
    )
    out = job.patched_chat_template(tmp_path, tmp_path / "out.jinja")
    assert "not (enable_thinking is defined and enable_thinking is true)" in out.read_text()
    assert job.patched_chat_template(tmp_path / "empty", tmp_path / "x") is None
    (tmp_path / "chat_template.jinja").write_text("no qwen branch")
    with pytest.raises(ValueError):
        job.patched_chat_template(tmp_path, tmp_path / "out2.jinja")


# --- transport -----------------------------------------------------------------------------------------------------


def test_local_runtime_posts_the_endpoint_body_with_the_served_model():
    seen = {}

    def opener(req, timeout):
        seen["url"], seen["body"], seen["timeout"] = req.full_url, json.loads(req.data), timeout
        return FakeResp(b'{"choices": []}')

    rt = job.LocalRuntime("http://127.0.0.1:8080/", opener=opener)
    out = rt.invoke_endpoint(EndpointName="x", Body=json.dumps({"messages": [], "temperature": 0}))
    assert seen["url"] == "http://127.0.0.1:8080/v1/chat/completions"
    assert seen["body"] == {"messages": [], "temperature": 0, "model": job.SERVED_NAME}
    assert out["Body"].read() == b'{"choices": []}'


def test_arm_uses_the_endpoint_client_path_and_names_files_like_endpoint_runs():
    reply = {
        "choices": [{"message": {"content": '{"category": "Groceries"}'}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 3},
    }
    arm = job.make_arm(
        "hrc-slm-v31",
        "qwen3.5-9b",
        "ml.g6e.xlarge",
        opener=lambda req, timeout: FakeResp(json.dumps(reply).encode()),
    )
    assert arm.name == "sagemaker:hrc-slm-v31" and arm.client.tool_format == "xml"
    c = arm.complete("sys", "user")
    assert c.text == '{"category": "Groceries"}' and c.usage == {"input_tokens": 5, "output_tokens": 3}
    assert c.cost_usd == pytest.approx(pricing.cost_gpu("ml.g6e.xlarge", c.latency_s))


def test_http_errors_follow_the_clients_retry_rule(monkeypatch):
    calls = []

    def opener(req, timeout):
        calls.append(1)
        raise urllib.error.HTTPError(
            req.full_url, 503 if len(calls) < 2 else 400, "x", {}, io.BytesIO(b"busy")
        )

    arm = job.make_arm("n", "qwen3.5-9b", "ml.g6e.xlarge", opener=opener)
    arm.client._sleep = lambda s: None
    with pytest.raises(InferenceError):
        arm.complete("s", "u")
    assert len(calls) == 2  # the 503 was retried, the 400 was not

    def refused(req, timeout):
        raise urllib.error.URLError("refused")

    arm2 = job.make_arm("n", "qwen3.5-9b", "ml.g6e.xlarge", opener=refused)
    arm2.client._sleep = lambda s: None
    with pytest.raises(InferenceError) as e:
        arm2.complete("s", "u")
    assert e.value.attempts == arm2.client.max_retries + 1


def test_unknown_instance_needs_a_price():
    with pytest.raises(ValueError, match="price-per-hour"):
        job.ensure_price("ml.g99.huge", None)
    job.ensure_price("ml.g99.huge", 3.0)
    try:
        assert pricing.cost_gpu("ml.g99.huge", 3600) == 3.0
    finally:
        pricing.GPU_HOURLY.pop("ml.g99.huge")


def test_wait_ready_polls_until_health_and_fails_fast_when_vllm_dies():
    answers = iter([OSError("refused"), OSError("loading"), FakeResp()])

    def opener(url, timeout):
        r = next(answers)
        if isinstance(r, Exception):
            raise r
        return r

    sleeps = []
    job.wait_ready(FakeProc(), opener=opener, sleep=sleeps.append)
    assert len(sleeps) == 2
    with pytest.raises(RuntimeError, match="exited with code 1"):
        job.wait_ready(FakeProc(1), opener=opener)
    ticks = iter(range(0, 10_000, 100))
    with pytest.raises(TimeoutError):
        job.wait_ready(
            FakeProc(),
            timeout_s=300,
            opener=lambda u, timeout: (_ for _ in ()).throw(OSError()),
            sleep=lambda s: None,
            clock=lambda: next(ticks),
        )


# --- running the sets ----------------------------------------------------------------------------------------------


def test_set_table_matches_recorded_run_names():
    assert job.EVAL_SETS["agent_test"].runid == "test_v3" and job.EVAL_SETS["agent_test"].out_subdir == "v3"
    assert job.EVAL_SETS["agent_heldout"].runid == "test_heldout_v3"
    assert (
        job.EVAL_SETS["probes_locked"].runid == "probes-v3-locked-v3"
        and job.EVAL_SETS["probes_locked"].out_subdir == ""
    )
    assert job.EVAL_SETS["golden"].private and job.EVAL_SETS["golden"].out_subdir == "private"
    with pytest.raises(ValueError, match="unknown eval set"):
        job.parse_sets("agent_test,bogus")
    assert [s.name for s in job.parse_sets("synth, synth ,misata")] == ["synth", "misata"]


def _args(**kw):
    base = {
        "name": "v31",
        "model": "qwen3.5-9b",
        "instance": "ml.g6e.xlarge",
        "sets": "synth,agent_test",
        "concurrency": 2,
        "limit": None,
        "max_steps": 8,
        "price_per_hour": None,
        "port": 8080,
        "startup_timeout": 10,
    }
    return Namespace(**{**base, **kw})


@pytest.fixture
def box(tmp_path):
    paths = job.Paths(
        tmp_path / "model", tmp_path / "evalsets", tmp_path / "ckpt", tmp_path / "out", tmp_path / "tpl.jinja"
    )
    (paths.data_dir / "data/synth").mkdir(parents=True)
    rows = [make_row(i) for i in range(3)]
    (paths.data_dir / "data/synth/test.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    (paths.data_dir / "data/agent").mkdir(parents=True)
    (paths.data_dir / "data/agent/tasks_test.jsonl").write_text('{"id": "t1"}\n{"id": "t2"}\n')
    paths.model_dir.mkdir()
    return paths


def fake_arm(name, model, instance, port):
    return arms.FakeArm(lambda s, u: "{}", name=f"sagemaker:{name}")


def test_run_job_writes_endpoint_named_files_and_copies_them_to_model_out(box, monkeypatch):
    agent_calls = []

    def fake_agent_run(arm, tasks, out_dir, runid, max_steps, concurrency=1, pipeline="v2"):
        agent_calls.append((len(tasks), runid, max_steps, concurrency, pipeline))
        p = Path(out_dir) / f"agent_sagemaker-{arm.name.split(':')[1]}_{runid}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{}")
        return p

    monkeypatch.setattr(agent_runner, "run", fake_agent_run)
    started = []
    proc = FakeProc()
    rc = job.run_job(
        _args(),
        box,
        start=lambda argv: started.append(argv) or proc,
        wait=lambda *a: None,
        build_arm=fake_arm,
    )
    assert rc == 0 and proc.terminated
    assert "--tool-call-parser" in started[0]
    assert agent_calls == [(2, "test_v3", 8, 2, "v3")]
    out = box.model_out / "results"
    assert (out / "categorize_sagemaker-v31_full8k.json").is_file()
    assert (out / "v3/agent_sagemaker-v31_test_v3.json").is_file()
    body = json.loads((out / "categorize_sagemaker-v31_full8k.json").read_text())
    assert body["task"] == "categorize" and len(body["predictions"]) == 3
    summary = json.loads((box.model_out / "spot_eval_summary.json").read_text())
    assert summary["sets"]["synth"]["status"] == "ok" and summary["arm"] == "sagemaker:v31"


def test_resume_skips_finished_sets_and_reruns_interrupted_ones(box, monkeypatch):
    ck = box.checkpoint_dir / "results"
    ck.mkdir(parents=True)
    (ck / "categorize_sagemaker-v31_full8k.json").write_text("{}")  # finished before the interruption
    (ck / "v3").mkdir()
    (ck / "v3/agent_sagemaker-v31_test_v3.json").write_text("")  # agent_runner's up-front file, run cut short
    ran = []

    def fake_agent_run(arm, tasks, out_dir, runid, *a, **k):
        ran.append(runid)
        p = Path(out_dir) / f"agent_sagemaker-v31_{runid}.json"
        p.open("x").write("{}")  # x: fails if the empty leftover were still there
        return p

    monkeypatch.setattr(agent_runner, "run", fake_agent_run)
    rc = job.run_job(_args(), box, start=lambda argv: FakeProc(), wait=lambda *a: None, build_arm=fake_arm)
    assert rc == 0 and ran == ["test_v3"]
    s = json.loads((box.model_out / "spot_eval_summary.json").read_text())["sets"]
    assert s["synth"]["status"].startswith("skipped") and s["agent_test"]["status"] == "ok"


def test_all_done_means_no_server(box):
    ck = box.checkpoint_dir / "results"
    ck.mkdir(parents=True)
    (ck / "categorize_sagemaker-v31_full8k.json").write_text("{}")

    def boom(argv):
        raise AssertionError("vLLM must not start when every set is already done")

    assert job.run_job(_args(sets="synth"), box, start=boom, wait=boom, build_arm=fake_arm) == 0


def test_failed_set_is_reported_and_others_still_run(box, monkeypatch):
    def broken(arm, tasks, *a, **k):
        raise RuntimeError("endpoint died")

    monkeypatch.setattr(agent_runner, "run", broken)
    rc = job.run_job(_args(), box, start=lambda argv: FakeProc(), wait=lambda *a: None, build_arm=fake_arm)
    assert rc == 1
    s = json.loads((box.model_out / "spot_eval_summary.json").read_text())["sets"]
    assert s["agent_test"]["status"] == "failed" and "endpoint died" in s["agent_test"]["error"]
    assert (
        s["synth"]["status"] == "ok"
        and (box.model_out / "results/categorize_sagemaker-v31_full8k.json").is_file()
    )


def test_limit_run_gets_its_own_file_name(box):
    job.run_job(
        _args(sets="synth", limit=2),
        box,
        start=lambda argv: FakeProc(),
        wait=lambda *a: None,
        build_arm=fake_arm,
    )
    assert (box.model_out / "results/categorize_sagemaker-v31_full8k_limit2.json").is_file()


def test_missing_input_file_fails_that_set_only(box):
    rc = job.run_job(
        _args(sets="misata"), box, start=lambda argv: FakeProc(), wait=lambda *a: None, build_arm=fake_arm
    )
    assert rc == 1


# --- launcher ------------------------------------------------------------------------------------------------------


def req(**kw):
    base = {
        "job_name": "j",
        "role_arn": "arn:role",
        "bucket": "b",
        "region": "us-west-2",
        "model_s3": "s3://b/m/merged",
        "name": "v31",
        "sets": ["agent_test"],
    }
    return spot_eval.build_request(**{**base, **kw})


def test_request_shape_spot():
    r = req(spot=True, max_runtime=3600)
    assert r["EnableManagedSpotTraining"] and r["StoppingCondition"] == {
        "MaxRuntimeInSeconds": 3600,
        "MaxWaitTimeInSeconds": 7200,
    }
    alg = r["AlgorithmSpecification"]
    assert alg["TrainingImage"].endswith("/" + sm.GEMMA4_DLC_REPO_TAG)
    assert (
        alg["ContainerEntrypoint"][:2] == ["/bin/bash", "-c"]
        and "spot_eval_job" in alg["ContainerEntrypoint"][2]
    )
    args = alg["ContainerArguments"]
    assert (
        args[args.index("--sets") + 1] == "agent_test" and args[args.index("--price-per-hour") + 1] == "4.2"
    )
    chans = {c["ChannelName"]: c["DataSource"]["S3DataSource"]["S3Uri"] for c in r["InputDataConfig"]}
    assert (
        chans["model"] == "s3://b/m/merged/"
        and chans["code"].endswith("/eval-code/j/")
        and chans["evalsets"].endswith("/eval-data/j/")
    )
    assert (
        r["OutputDataConfig"]["CompressionType"] == "NONE"
        and r["CheckpointConfig"]["LocalPath"] == "/opt/ml/checkpoints"
    )
    assert r["Tags"] == [{"Key": "project", "Value": "hrc-slm"}]
    assert "Environment" in r and not any(
        "KEY" in k or "TOKEN" in k.upper().replace("TOKENIZERS", "") for k in r["Environment"]
    )


def test_request_on_demand_and_known_price_instance():
    r = req(instance="ml.g6e.xlarge", limit=5)
    assert "EnableManagedSpotTraining" not in r and "MaxWaitTimeInSeconds" not in r["StoppingCondition"]
    args = r["AlgorithmSpecification"]["ContainerArguments"]
    assert "--price-per-hour" not in args and args[args.index("--limit") + 1] == "5"
    with pytest.raises(ValueError, match="price-per-hour"):
        req(instance="ml.g99.huge")


def test_source_tar_has_code_and_patch_script_but_no_data(tmp_path):
    tar = spot_eval.build_source_tar(tmp_path / "s.tar.gz")
    with tarfile.open(tar) as t:
        names = t.getnames()
    assert "hrc_slm/eval/spot_eval_job.py" in names and "scripts/patch_chat_template.py" in names
    assert not any(n.startswith("data/") or "__pycache__" in n for n in names)


class NotFound(Exception):
    response = {"Error": {"Code": "ValidationException", "Message": "Requested resource not found."}}  # noqa: RUF012


class FakeSM:
    def __init__(self, existing=()):
        self.existing, self.created = set(existing), []

    def describe_training_job(self, TrainingJobName):
        if TrainingJobName in self.existing:
            return {
                "TrainingJobStatus": "Completed",
                "BillableTimeInSeconds": 1800,
                "OutputDataConfig": {"S3OutputPath": "s3://b/hrc-slm/eval-models"},
                "CheckpointConfig": {"S3Uri": "s3://b/hrc-slm/eval-checkpoints/j/"},
            }
        raise NotFound()

    def create_training_job(self, **kw):
        self.created.append(kw)


class FakeS3:
    def __init__(self, objects=None):
        self.uploads, self.objects = [], objects or {}

    def upload_file(self, path, bucket, key):
        self.uploads.append((bucket, key))

    def get_paginator(self, name):
        assert name == "list_objects_v2"
        objs = self.objects

        class P:
            def paginate(self, Bucket, Prefix):
                yield {
                    "Contents": [{"Key": k, "Size": len(v)} for k, v in objs.items() if k.startswith(Prefix)]
                }

        return P()

    def download_file(self, bucket, key, path):
        if key not in self.objects:
            raise KeyError(key)
        Path(path).write_text(self.objects[key])


class FakeSession:
    def __init__(self, sm_client, s3):
        self.region_name, self._c = "us-west-2", {"sagemaker": sm_client, "s3": s3}

    def client(self, name):
        return self._c[name]


@pytest.fixture
def repo(tmp_path):
    for f in (
        "data/agent/tasks_test.jsonl",
        "data/agent/tasks_test_heldout.jsonl",
        "data/agent/tasks_probes_v3_locked.jsonl",
    ):
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).write_text("{}\n")
    (tmp_path / "hrc_slm").mkdir()
    (tmp_path / "hrc_slm/__init__.py").write_text("")
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/patch_chat_template.py").write_text("")
    return tmp_path


def test_launch_uploads_code_and_only_the_needed_data_then_creates_the_job(repo, monkeypatch):
    sm_client, s3 = FakeSM(), FakeS3()
    monkeypatch.setattr(spot_eval.sj, "_session", lambda profile, region: FakeSession(sm_client, s3))
    out = spot_eval.launch(
        model_s3="s3://b/m/merged/",
        name="v31",
        sets="agent_test,probes_locked",
        bucket="b",
        role_arn="arn:role",
        job_name="j1",
        spot=True,
        root=repo,
        work_dir=repo / "w",
    )
    keys = [k for _, k in s3.uploads]
    assert keys == [
        "hrc-slm/eval-code/j1/sourcedir.tar.gz",
        "hrc-slm/eval-data/j1/data/agent/tasks_probes_v3_locked.jsonl",
        "hrc-slm/eval-data/j1/data/agent/tasks_test.jsonl",
    ]
    assert (
        sm_client.created[0]["TrainingJobName"] == "j1" and sm_client.created[0]["EnableManagedSpotTraining"]
    )
    assert (
        out["arm"] == "sagemaker:v31" and out["worst_case_usd"] == 8.4 and out["private_data_uploaded"] == []
    )


def test_launch_refuses_existing_job_missing_data_and_bad_input(repo, monkeypatch):
    monkeypatch.setattr(spot_eval.sj, "_session", lambda p, r: FakeSession(FakeSM(existing=["j1"]), FakeS3()))
    kw = {
        "model_s3": "s3://b/m/",
        "name": "v31",
        "sets": "agent_test",
        "bucket": "b",
        "role_arn": "r",
        "job_name": "j1",
        "root": repo,
        "work_dir": repo / "w",
    }
    with pytest.raises(ValueError, match="already exists"):
        spot_eval.launch(**kw)
    with pytest.raises(FileNotFoundError):
        spot_eval.launch(**{**kw, "sets": "synth", "job_name": "j2"})
    with pytest.raises(ValueError, match="s3://"):
        spot_eval.launch(**{**kw, "model_s3": "/local"})
    with pytest.raises(ValueError, match="role"):
        monkeypatch.delenv("HRC_SLM_ROLE_ARN", raising=False)
        spot_eval.launch(**{**kw, "role_arn": None})


def test_launch_refuses_private_data_before_any_aws_call(repo, monkeypatch):
    def no_aws(*a):
        raise AssertionError("must refuse before building a session")

    monkeypatch.setattr(spot_eval.sj, "_session", no_aws)
    with pytest.raises(SystemExit, match="golden"):
        spot_eval.launch(
            model_s3="s3://b/m/",
            name="v31",
            sets="agent_test,golden",
            bucket="b",
            root=repo,
            dry_run=True,
            region="us-west-2",
            instance="ml.g6e.xlarge",
        )


def test_fetch_downloads_results_keeps_existing_and_reads_summary(tmp_path, monkeypatch):
    base = "hrc-slm/eval-models/j/output/model/"
    s3 = FakeS3(
        {
            base + "results/v3/agent_sagemaker-v31_test_v3.json": "A",
            base + "results/agent_sagemaker-v31_probes-v3-locked-v3.json": "B",
            base + "spot_eval_summary.json": json.dumps({"sets": {"agent_test": {"status": "ok"}}}),
            "hrc-slm/eval-models/other/output/model/results/x.json": "no",
        }
    )
    monkeypatch.setattr(spot_eval.sj, "_session", lambda p, r: FakeSession(FakeSM(existing=["j"]), s3))
    dest = tmp_path / "results"
    (dest / "v3").mkdir(parents=True)
    (dest / "v3/agent_sagemaker-v31_test_v3.json").write_text("recorded")
    out = spot_eval.fetch("j", dest)
    assert (dest / "v3/agent_sagemaker-v31_test_v3.json").read_text() == "recorded"  # never overwritten
    assert (
        out["skipped_existing"] and (dest / "agent_sagemaker-v31_probes-v3-locked-v3.json").read_text() == "B"
    )
    assert out["summary"]["sets"]["agent_test"]["status"] == "ok" and out["billable_seconds"] == 1800
    assert not (dest / "x.json").exists()
    spot_eval.fetch("j", dest, force=True)
    assert (dest / "v3/agent_sagemaker-v31_test_v3.json").read_text() == "A"


def test_fetch_refuses_a_key_that_escapes_dest(tmp_path, monkeypatch):
    base = "hrc-slm/eval-models/j/output/model/"
    s3 = FakeS3({base + "results/../../../evil.json": "x"})
    monkeypatch.setattr(spot_eval.sj, "_session", lambda p, r: FakeSession(FakeSM(existing=["j"]), s3))
    with pytest.raises(ValueError, match="refusing"):
        spot_eval.fetch("j", tmp_path / "results")
    assert not (tmp_path / "evil.json").exists() and not (tmp_path.parent / "evil.json").exists()


def test_fetch_from_checkpoints_for_a_failed_job(tmp_path, monkeypatch):
    s3 = FakeS3({"hrc-slm/eval-checkpoints/j/results/agent_sagemaker-v31_probes-v3-locked-v3.json": "C"})
    monkeypatch.setattr(spot_eval.sj, "_session", lambda p, r: FakeSession(FakeSM(existing=["j"]), s3))
    out = spot_eval.fetch("j", tmp_path, checkpoints=True)
    assert (
        out["summary"] is None
        and (tmp_path / "agent_sagemaker-v31_probes-v3-locked-v3.json").read_text() == "C"
    )


def test_job_name_is_a_valid_sagemaker_name():
    n = spot_eval.default_job_name("HRC SLM__v3.1 (9B)!")
    assert len(n) <= 63 and n.replace("-", "").isalnum() and not n.endswith("-")
