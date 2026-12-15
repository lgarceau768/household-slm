#!/usr/bin/env bash
# Demo fallback: the tuned Qwen3.5-9B (v2c) served locally by mlx_lm.server on the presenter Mac, OpenAI-compatible.
#   scripts/mac_fallback.sh fetch     download the merged model from S3 (read-only, ~18 GB, profile llm_class)
#   scripts/mac_fallback.sh convert   make the MLX 4-bit and 8-bit copies next to it
#   scripts/mac_fallback.sh start [4bit|8bit]   serve on 127.0.0.1:8080 (default 4bit); stops nothing else
#   scripts/mac_fallback.sh stop      stop the server this script started (by PID, never pkill)
#   scripts/mac_fallback.sh status
# Then run HRC with: LLM_PROVIDER=sagemaker LLM_BASE_URL=http://127.0.0.1:8080/v1 (see docs/plans/mac-fallback.md).
set -euo pipefail
ROOT="${MAC_FALLBACK_DIR:-$HOME/models/hrc-qwen35-9b-v2c}"
PORT="${MAC_FALLBACK_PORT:-8080}"
S3="s3://sagemaker-us-west-2-175921209830/hrc-slm/models/hrc-slm-qwen35-9b-v2c/output/model/merged/"
STATE="$(cd "$(dirname "$0")/.." && pwd)/outputs/mac_fallback"
PIDFILE="$STATE/server.pid"
mkdir -p "$STATE"

alive() { [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; }

case "${1:-}" in
  fetch)
    # The corporate network resets long S3 pulls (seen 2026-12-14); sync skips finished files, so retry until it exits 0.
    for try in $(seq 1 20); do
      env -u AWS_BEARER_TOKEN_BEDROCK AWS_PROFILE=llm_class aws s3 sync "$S3" "$ROOT/" --exclude ".cache/*" --only-show-errors && exit 0
      echo "fetch attempt $try failed, retrying" >&2; sleep 10
    done
    exit 1
    ;;
  convert)
    for b in 4 8; do
      [ -d "$ROOT-mlx-${b}bit" ] && { echo "$ROOT-mlx-${b}bit exists, skipping"; continue; }
      uvx --from mlx-lm mlx_lm.convert --hf-path "$ROOT" --mlx-path "$ROOT-mlx-${b}bit" -q --q-bits "$b" --q-group-size 64
    done
    ;;
  start)
    q="${2:-4bit}"
    alive && { echo "already running (pid $(cat "$PIDFILE"))"; exit 0; }
    [ -d "$ROOT-mlx-$q" ] || { echo "missing $ROOT-mlx-$q: run convert first" >&2; exit 1; }
    # Clean env: an anaconda MPICH on PATH/DYLD makes mlx abort (exit 134) before the model loads.
    nohup env -i HOME="$HOME" PATH=/opt/homebrew/bin:/usr/bin:/bin uvx --python 3.12 --from mlx-lm mlx_lm.server --model "$ROOT-mlx-$q" --host 127.0.0.1 --port "$PORT" \
      --chat-template-args '{"enable_thinking":false}' --max-tokens 1024 >"$STATE/server.log" 2>&1 &
    echo $! >"$PIDFILE"
    for _ in $(seq 1 120); do
      curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null && { echo "up on :$PORT ($q), pid $(cat "$PIDFILE")"; exit 0; }
      alive || { echo "server died, see $STATE/server.log" >&2; exit 1; }
      sleep 2
    done
    echo "not ready after 240 s, see $STATE/server.log" >&2; exit 1
    ;;
  stop)
    if alive; then
      pid="$(cat "$PIDFILE")"
      # uvx runs the server as a child; stop the children first, then the wrapper, all by PID.
      for c in $(pgrep -P "$pid" 2>/dev/null || true); do kill "$c" 2>/dev/null || true; done
      kill "$pid" 2>/dev/null || true
      echo "stopped $pid"
    else
      echo "not running"
    fi
    rm -f "$PIDFILE"
    ;;
  status)
    if alive; then echo "running pid $(cat "$PIDFILE") on :$PORT"; else echo "not running"; fi
    ;;
  *)
    sed -n 2,9p "$0"; exit 2
    ;;
esac
