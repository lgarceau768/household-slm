"""Container side of hrc_slm.eval.spot_eval: runs INSIDE a SageMaker training job (never on the Mac).

The job image is the AWS vLLM DLC (see spot_eval.py). This module is stdlib plus hrc_slm only, so it runs on whatever
python3 that image ships. Steps: patch the chat template (thinking off), start vLLM on localhost with the same flags
the endpoint profile uses, run the requested eval sets through the SAME arm and client code the endpoint runs use
(SageMakerArm + SageMakerChatClient, with a local transport instead of invoke_endpoint), and write the result files
with the names and format the reports already read.

Results go to /opt/ml/checkpoints/results (synced to S3 while the job runs, so a spot interruption resumes and a
finished set is never re-run) and are copied to /opt/ml/model/results at the end (S3 .../output/model/results/).
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from hrc_slm import pricing
from hrc_slm.eval import agent_runner, categorize
from hrc_slm.serve import sagemaker as sm
from hrc_slm.serve.arm import SageMakerArm
from hrc_slm.serve.client import SageMakerChatClient, tool_format_for

PORT = 8080
SERVED_NAME = "hrc-model"
DEFAULT_CONCURRENCY = 4  # what the endpoint runs used (agent: 4)
DEFAULT_MAX_STEPS = 8
STARTUP_TIMEOUT_S = 1800


@dataclass(frozen=True)
class EvalSet:
    """One eval run. runid/out_subdir are what the recorded endpoint runs used, so file names match:
    results/<out_subdir>/<task>_<arm>_<runid>.json."""

    name: str
    kind: str  # "agent" (pipeline v3 tool loop) | "categorize"
    data: str  # repo-relative input file
    runid: str
    out_subdir: str = ""
    private: bool = False  # real household data: never committed, results kept under results/private


EVAL_SETS: dict[str, EvalSet] = {
    s.name: s
    for s in (
        EvalSet("agent_test", "agent", "data/agent/tasks_test.jsonl", "test_v3", "v3"),
        EvalSet("agent_heldout", "agent", "data/agent/tasks_test_heldout.jsonl", "test_heldout_v3", "v3"),
        EvalSet("probes_dev", "agent", "data/agent/tasks_probes_v3_dev.jsonl", "probes-v3-dev-v3"),
        EvalSet("probes_locked", "agent", "data/agent/tasks_probes_v3_locked.jsonl", "probes-v3-locked-v3"),
        EvalSet("synth", "categorize", "data/synth/test.jsonl", "full8k"),
        EvalSet("golden", "categorize", "data/private/golden.jsonl", "golden2", "private", private=True),
        EvalSet("misata", "categorize", "data/external/misata_test.jsonl", "misata1", "external"),
    )
}


def parse_sets(spec: str) -> list[EvalSet]:
    names = [n.strip() for n in spec.split(",") if n.strip()]
    unknown = [n for n in names if n not in EVAL_SETS]
    if unknown or not names:
        raise ValueError(f"unknown eval set(s) {unknown or spec!r}; choose from {sorted(EVAL_SETS)}")
    return [EVAL_SETS[n] for n in dict.fromkeys(names)]


@dataclass(frozen=True)
class Paths:
    model_dir: Path = Path("/opt/ml/input/data/model")
    data_dir: Path = Path("/opt/ml/input/data/evalsets")
    checkpoint_dir: Path = Path("/opt/ml/checkpoints")
    model_out: Path = Path("/opt/ml/model")
    template_out: Path = Path("/tmp/hrc_chat_template.jinja")


# --- vLLM flags: the endpoint profile's container env, translated -------------------------------------------------

LMI_ONLY = frozenset({"HF_MODEL_ID", "OPTION_ROLLING_BATCH"})
DTYPES = {"bf16": "bfloat16", "fp16": "float16"}


def env_to_flags(env: dict[str, str]) -> list[str]:
    """OPTION_<NAME> (LMI) and SM_VLLM_<NAME> (vLLM DLC) env vars -> '--<name>' flags; 'true' is a bare flag.

    Skips what only the LMI container needs (model path, rolling batch) and the Hub-weights keys
    (SM_VLLM_MODEL, *_REVISION): this job serves the model channel. VLLM_* tuning vars are not flags."""
    flags: list[str] = []
    for key, value in env.items():
        if key in LMI_ONLY:
            continue
        if key == "TENSOR_PARALLEL_DEGREE":
            name = "tensor-parallel-size"
        elif key.startswith("OPTION_"):
            name = key.removeprefix("OPTION_").lower().replace("_", "-")
        elif key.startswith("SM_VLLM_"):
            name = key.removeprefix("SM_VLLM_").lower().replace("_", "-")
        else:
            continue
        if name == "model" or name.endswith("revision"):
            continue
        if name == "dtype":
            value = DTYPES.get(value, value)
        if value == "true":
            flags.append(f"--{name}")
        elif value != "false":
            flags += [f"--{name}", value]
    return flags


def profile_env(model: str, instance: str) -> dict[str, str]:
    """The container env the endpoint would get for this serving profile on this instance."""
    if model not in sm.PROFILES:
        raise ValueError(f"unknown serving profile {model!r}; choose from {sorted(sm.PROFILES)}")
    profile = sm.PROFILES[model]
    if not profile.needs_model_s3:
        raise ValueError(f"profile {model!r} pulls its weights from the Hub; this job evaluates an S3 model")
    env = dict(profile.environment)
    if profile.dlc_image:
        env.update(sm.DLC_INSTANCE_OVERRIDES.get((model, instance), {}))
    return env


def vllm_argv(
    model: str, instance: str, model_dir: Path, chat_template: Path | None, port: int = PORT
) -> list[str]:
    argv = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        str(model_dir),
        "--served-model-name",
        SERVED_NAME,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        *env_to_flags(profile_env(model, instance)),
    ]
    if chat_template:
        argv += ["--chat-template", str(chat_template)]
    return argv


def patched_chat_template(model_dir: Path, out: Path) -> Path | None:
    """Write a copy of the model's chat template with thinking defaulting to off (scripts/patch_chat_template.py,
    the same patch the endpoint models get) and return its path; None when the model dir has no chat_template.jinja
    (the template then lives in tokenizer_config.json and every request still sends enable_thinking=false).
    Raises if the template has no recognisable Qwen3 thinking branch: a silent thinking-on eval is worse than a stop."""
    src = model_dir / "chat_template.jinja"
    if not src.is_file():
        return None
    script = Path(__file__).resolve().parents[2] / "scripts" / "patch_chat_template.py"
    spec = importlib.util.spec_from_file_location("patch_chat_template", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out.write_text(mod.patch_template(src.read_text()))
    return out


# --- local transport -----------------------------------------------------------------------------------------------


class LocalInvokeError(Exception):
    """The local server answered with an HTTP error; shaped like a botocore ModelError for the client's retry rule."""

    def __init__(self, status: int, detail: str = ""):
        super().__init__(f"local vLLM returned HTTP {status}: {detail[:200]}")
        self.response = {
            "Error": {"Code": "ModelError", "Message": detail[:200]},
            "ResponseMetadata": {"HTTPStatusCode": 424},
            "OriginalStatusCode": status,
        }


class EndpointConnectionError(Exception):
    """Named like botocore's, which SageMakerChatClient retries (server still starting or restarting)."""


class LocalRuntime:
    """Stands in for boto3's sagemaker-runtime client: invoke_endpoint(**kw) posts the same JSON body the real
    endpoint gets to the local vLLM server. Everything else (sampling, retries, XML tool-call normalization,
    context guard, logging) is SageMakerChatClient's, unchanged."""

    def __init__(self, base_url: str, served_model: str = SERVED_NAME, timeout_s: float = 300.0, opener=None):
        self.url = base_url.rstrip("/") + "/v1/chat/completions"
        self.served_model = served_model
        self.timeout_s = timeout_s
        self._open = opener or urllib.request.urlopen

    def invoke_endpoint(self, **kw) -> dict:
        body = json.loads(kw["Body"])
        body["model"] = self.served_model
        req = urllib.request.Request(
            self.url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
        )
        try:
            with self._open(req, timeout=self.timeout_s) as r:
                raw = r.read()
        except urllib.error.HTTPError as e:
            raise LocalInvokeError(e.code, e.read().decode(errors="replace")) from e
        except urllib.error.URLError as e:
            raise EndpointConnectionError(str(e)) from e
        return {"Body": io.BytesIO(raw)}


def make_arm(name: str, model: str, instance: str, port: int = PORT, opener=None) -> SageMakerArm:
    """The endpoint-run arm (name 'sagemaker:<name>', so result files match) over the local server."""
    runtime = LocalRuntime(f"http://127.0.0.1:{port}", opener=opener)
    client = SageMakerChatClient(name, runtime=runtime, tool_format=tool_format_for(model))
    return SageMakerArm(name, instance=instance, client=client, model=model)


def ensure_price(instance: str, price_per_hour: float | None) -> None:
    """cost_usd in the result files is GPU seconds x the hourly price (same method as the endpoint runs). An
    instance missing from the table needs --price-per-hour; it is registered for this process only."""
    if instance in pricing.GPU_HOURLY:
        return
    if not price_per_hour:
        raise ValueError(
            f"no hourly price for {instance}: pass --price-per-hour (the job cost is recorded with it)"
        )
    pricing.GPU_HOURLY[instance] = price_per_hour


# --- server lifecycle ------------------------------------------------------------------------------------------------


def start_vllm(argv: list[str]) -> subprocess.Popen:
    return subprocess.Popen(argv)  # inherits stdout/stderr: vLLM's log goes to CloudWatch


def wait_ready(
    proc,
    port: int = PORT,
    timeout_s: float = STARTUP_TIMEOUT_S,
    opener=None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> None:
    """Poll /health until 200. Raises if the server process exits or the budget runs out."""
    opener = opener or urllib.request.urlopen
    deadline = clock() + timeout_s
    while True:
        if proc.poll() is not None:
            raise RuntimeError(f"vLLM exited with code {proc.returncode} before it was ready")
        try:
            with opener(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                if r.status == 200:
                    return
        except OSError:  # URLError, connection refused while loading
            pass
        if clock() > deadline:
            raise TimeoutError(f"vLLM not ready after {timeout_s:.0f}s")
        sleep(5)


def stop_server(proc, grace_s: float = 30.0) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


# --- eval sets -------------------------------------------------------------------------------------------------------


def runid_for(s: EvalSet, limit: int | None) -> str:
    """A limited (smoke) run never reuses the full run's file name."""
    return f"{s.runid}_limit{limit}" if limit else s.runid


def result_file(arm, s: EvalSet, results: Path, limit: int | None) -> Path:
    task = agent_runner.TASK if s.kind == "agent" else categorize.TASK
    safe_arm = re.sub(r"[^A-Za-z0-9._-]+", "-", arm.name).strip("-")
    return results / s.out_subdir / f"{task}_{safe_arm}_{runid_for(s, limit)}.json"


def is_done(path: Path) -> bool:
    """Finished results are non-empty. agent_runner creates its file up front, so an empty one is an interrupted run."""
    if path.is_file() and path.stat().st_size == 0:
        path.unlink()
    return path.is_file()


def run_set(
    arm, s: EvalSet, data_dir: Path, results: Path, concurrency: int, limit: int | None, max_steps: int
) -> Path:
    src = data_dir / s.data
    if not src.is_file():
        raise FileNotFoundError(f"{src} missing from the evalsets channel")
    out_dir = results / s.out_subdir
    runid = runid_for(s, limit)
    if s.kind == "agent":
        tasks = [json.loads(line) for line in src.read_text().splitlines() if line.strip()]
        tasks = tasks[:limit] if limit else tasks
        return agent_runner.run(arm, tasks, out_dir, runid, max_steps, concurrency=concurrency, pipeline="v3")
    rows = categorize.load_rows(src, None, limit)
    return categorize.run(arm, rows, out_dir, runid, concurrency=concurrency)


def run_job(
    a: argparse.Namespace,
    paths: Paths = Paths(),
    *,
    start=start_vllm,
    wait=wait_ready,
    build_arm=make_arm,
) -> int:
    """Run the sets; returns the process exit code (0 only if every set has a result file)."""
    sets = parse_sets(a.sets)
    ensure_price(a.instance, a.price_per_hour)
    arm = build_arm(a.name, a.model, a.instance, a.port)
    results = paths.checkpoint_dir / "results"
    summary: dict = {
        "name": a.name,
        "arm": arm.name,
        "model": a.model,
        "instance": a.instance,
        "limit": a.limit,
        "concurrency": a.concurrency,
        "sets": {},
    }
    todo = [s for s in sets if not is_done(result_file(arm, s, results, a.limit))]
    for s in sets:
        if s not in todo:
            summary["sets"][s.name] = {"status": "skipped (result already in the checkpoint)"}
    proc = None
    try:
        if todo:
            template = patched_chat_template(paths.model_dir, paths.template_out)
            proc = start(vllm_argv(a.model, a.instance, paths.model_dir, template, a.port))
            wait(proc, a.port, a.startup_timeout)
        for s in todo:
            t0 = time.monotonic()
            try:
                path = run_set(arm, s, paths.data_dir, results, a.concurrency, a.limit, a.max_steps)
                summary["sets"][s.name] = {
                    "status": "ok",
                    "file": path.name,
                    "seconds": round(time.monotonic() - t0),
                }
            except Exception as e:  # noqa: BLE001 - keep the other sets' results; the summary and exit code say it failed
                summary["sets"][s.name] = {"status": "failed", "error": f"{type(e).__name__}: {str(e)[:300]}"}
    finally:
        if proc is not None:
            stop_server(proc)
        paths.model_out.mkdir(parents=True, exist_ok=True)
        if results.is_dir():
            for f in results.rglob("*.json"):
                if f.stat().st_size == 0:  # an interrupted agent run leaves its up-front empty file
                    f.unlink()
            shutil.copytree(results, paths.model_out / "results", dirs_exist_ok=True)
        (paths.model_out / "spot_eval_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0 if all(v["status"] != "failed" for v in summary["sets"].values()) else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="hrc_slm.eval.spot_eval_job", description=__doc__.split("\n")[0])
    ap.add_argument(
        "--name", required=True, help="arm name; result files are agent_sagemaker-<name>_<runid>.json"
    )
    ap.add_argument(
        "--model", default="qwen3.5-9b", help="serving profile (hrc_slm.serve.sagemaker.PROFILES)"
    )
    ap.add_argument(
        "--instance", required=True, help="the instance type this job runs on (cost field, vLLM flags)"
    )
    ap.add_argument("--sets", required=True, help="comma-separated: " + ",".join(EVAL_SETS))
    ap.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    ap.add_argument("--price-per-hour", type=float)
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--startup-timeout", type=float, default=STARTUP_TIMEOUT_S)
    return run_job(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
