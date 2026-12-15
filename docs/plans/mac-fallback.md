# Mac fallback for the demo (tuned Qwen3.5-9B v2c on the presenter Mac)

Status 2026-12-14: **scripts and the HRC hook are done; the model is NOT downloaded, converted or measured.** No tokens/s, latency or
4-bit quality number exists yet. Do not quote any.

## What is ready
- HRC (branch feature/llm-provider-sagemaker, commit d990658): `LLM_PROVIDER=sagemaker LLM_BASE_URL=http://127.0.0.1:8080/v1` calls an OpenAI-compatible
  server instead of a SageMaker endpoint (same payload, thinking off, no AWS). Tested offline with a fake fetch.
- `scripts/mac_fallback.sh fetch|convert|start [4bit|8bit]|stop|status` (stop is by PID, never pkill). Model dir `~/models/hrc-qwen35-9b-v2c`
  (outside the repo), MLX copies `...-mlx-4bit` / `...-mlx-8bit`. Server flags: `--chat-template-args '{"enable_thinking":false}'`, 1024 max tokens.
- mlx-lm 0.32.2 (installed as a uv tool) has `qwen3_5` and a qwen3_coder tool parser; the server picks the parser from the chat template.
- The eval arm already exists: `openai-compat:http://127.0.0.1:8080` in `hrc_slm.eval` (no new arm needed). Planned 30-task subset:
  `outputs/mac_fallback/eval/tasks_heldout_every10.jsonl` (every 10th held-out task); run
  `uv run python -m hrc_slm.eval agent --arm openai-compat:http://127.0.0.1:8080 --tasks <that file> --out-dir outputs/mac_fallback/eval --runid mlx4`,
  then re-grade next to the same ids in `results/agent_sagemaker-hrc-slm-tuned-qwen35_heldout1.json` (recorded, read only; sampling 0.2 so expect noise at n=30).

## Blockers hit
1. **Download.** From this network, `aws s3 cp` of the 18 GB merged model stalled (about 0.1 MB/s) and shards died with
   `ConnectionResetError(54)`; 4 parallel copies got tokenizer.json only. `fetch` now retries with `aws s3 sync`. Try it from a better network
   (home, not the Zscaler-proxied one) well before the demo, or copy the 4 shards from another machine.
2. **MLX abort (exit 134)** reported by the model-prep agent: an anaconda MPICH is loaded before any download. The script now starts the server with
   `env -i HOME PATH=/opt/homebrew/bin:/usr/bin:/bin uvx --python 3.12`. **Untested here**: the clean-env uvx fetch of Python 3.12 and mlx hung on the same network, so I stopped it.
   If it still aborts: check `otool -L` on the mlx core library for libmpi, try another mlx/mlx-lm version, or fall back to llama.cpp
   (`brew install llama.cpp`, `llama-server --jinja -m <gguf>` for tool calls; needs a GGUF conversion of the merged model).

## Rehearsal steps (once the model is local)
1. `scripts/mac_fallback.sh fetch && scripts/mac_fallback.sh convert` (4-bit about 5 GB, 8-bit about 10 GB, both fit in 32 GB).
2. `scripts/mac_fallback.sh start 4bit`; one tool-calling chat with thinking off (curl `/v1/chat/completions` with a `tools` array).
3. Start HRC with the two env vars above against the demo seed; press Refresh and ask two questions; note tokens/s and latency here.
4. `scripts/mac_fallback.sh stop`.
