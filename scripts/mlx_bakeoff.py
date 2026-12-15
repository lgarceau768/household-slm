"""Untuned local bake-off on the Mac: serve a small MLX checkpoint with mlx_lm.server and run the agent eval against it.

Plan only by default (prints what would run, downloads nothing). `--go` downloads and runs, one model at a time, and only
models whose repo is under --max-gb (default 5): the size comes from the Hub API before anything is fetched.

    uv run python scripts/mlx_bakeoff.py                       # plan
    uv run python scripts/mlx_bakeoff.py --go --only qwen3.5-4b --limit 5

Each run starts `uvx --from mlx-lm mlx_lm.server`, waits for it, runs `hrc_slm.eval agent --arm openai-compat:URL` on the
dev tasks (results/bakeoff/), and stops the server by PID. $0: no AWS, no Anthropic. Expect some models to fail to load:
mlx-lm has no `lfm3` or Nanbeige4.3 (looped transformer) implementation as of its v0.32 release notes
(docs/plans/model-bakeoff.md); the failure is recorded, not hidden.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAX_GB = 5.0
PORT = 8765
TASKS = "data/agent/tasks_dev_v3.jsonl"  # the v3 agent dev set; never the test or probe locked slices

# key -> MLX repo (verified to exist on the Hub 2026-12-14 via the search API). The 15B MoE is not here: its MLX 4-bit is over 5 GB.
CANDIDATES: dict[str, str] = {
    "qwen3.5-4b": "mlx-community/Qwen3.5-4B-MLX-4bit",
    "minicpm5-2b": "mlx-community/MiniCPM5-2B-mlx-4Bit",
    "lfm3-1.7b": "LiquidAI/LFM3-1.7B-MLX-4bit",
    "nanbeige4.3-3b": "mlx-community/Nanbeige4.3-3B-oQ8e",
}


def hub_size_gb(repo: str, fetch: Callable[[str], bytes] | None = None) -> float | None:
    """Total file size of a Hub repo in GB, or None when the API does not say (then the model is skipped)."""
    fetch = fetch or (lambda u: urllib.request.urlopen(u, timeout=30).read())
    try:
        info = json.loads(fetch(f"https://huggingface.co/api/models/{repo}?blobs=true"))
        sizes = [s.get("size") for s in info["siblings"]]
    except (OSError, ValueError, KeyError):
        return None
    return None if not sizes or any(s is None for s in sizes) else sum(sizes) / 1e9


def plan(
    only: list[str] | None, max_gb: float, size_of: Callable[[str], float | None] = hub_size_gb
) -> list[dict]:
    rows = []
    for key, repo in CANDIDATES.items():
        if only and key not in only:
            continue
        gb = size_of(repo)
        ok = gb is not None and gb <= max_gb
        why = "ok" if ok else ("size unknown" if gb is None else f"{gb:.1f} GB over the {max_gb:g} GB limit")
        rows.append({"model": key, "repo": repo, "gb": gb, "run": ok, "why": why})
    return rows


def server_cmd(repo: str, port: int = PORT) -> list[str]:
    return ["uvx", "--from", "mlx-lm", "mlx_lm.server", "--model", repo, "--port", str(port)]


def eval_cmd(key: str, port: int, tasks: str, limit: int | None, pipeline: str) -> list[str]:
    cmd = [
        "uv", "run", "python", "-m", "hrc_slm.eval", "agent",
        "--arm", f"openai-compat:http://127.0.0.1:{port}",
        "--tasks", tasks, "--pipeline", pipeline,
        "--out-dir", "results/bakeoff", "--runid", f"mlx-{key}",
    ]  # fmt: skip
    return cmd + (["--limit", str(limit)] if limit else [])


def wait_ready(port: int, timeout_s: float, alive: Callable[[], bool]) -> bool:
    end = time.time() + timeout_s
    while time.time() < end and alive():
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=3)
            return True
        except OSError:
            time.sleep(3)
    return False


def run_one(row: dict, args) -> dict:
    log_path = ROOT / "results/bakeoff" / f"server-{row['model']}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as log:
        return _run_with_server(row, args, log, log_path)


def _run_with_server(row: dict, args, log, log_path: Path) -> dict:
    srv = subprocess.Popen(server_cmd(row["repo"], args.port), cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    try:
        if not wait_ready(args.port, args.load_timeout, lambda: srv.poll() is None):
            why = f"server exited with {srv.returncode}" if srv.poll() is not None else "load timeout"
            return {**row, "result": f"server did not come up ({why}); read {log_path.relative_to(ROOT)}"}
        rc = subprocess.run(
            eval_cmd(row["model"], args.port, args.tasks, args.limit, args.pipeline), cwd=ROOT, check=False
        ).returncode
        return {**row, "result": f"eval exit {rc}"}
    finally:
        srv.terminate()  # by PID, never pkill
        try:
            srv.wait(30)
        except subprocess.TimeoutExpired:
            srv.kill()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--go", action="store_true", help="download and run (default: print the plan)")
    ap.add_argument("--only", action="append", choices=sorted(CANDIDATES))
    ap.add_argument("--max-gb", type=float, default=MAX_GB)
    ap.add_argument("--tasks", default=TASKS)
    ap.add_argument("--pipeline", default="v3")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--load-timeout", type=float, default=900)
    args = ap.parse_args(argv)
    rows = plan(args.only, args.max_gb)
    for r in rows:
        print(
            f"{r['model']:16} {r['repo']:42} {r['gb'] if r['gb'] is None else round(r['gb'], 2)!s:>6} GB  {r['why']}"
        )
    if not args.go:
        return 0
    results = [run_one(r, args) if r["run"] else {**r, "result": "skipped: " + r["why"]} for r in rows]
    for r in results:
        print(f"{r['model']}: {r['result']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
