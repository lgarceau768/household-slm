# Small-model bake-off: which LoRA candidates are worth a run

Operator, 2026-12-14: "Can we not look at different models?" Scope here is the narrowest reading: look, offline, at the four small
models from [hf-model-survey.md](hf-model-survey.md) and recommend **at most two** for a LoRA run on our data (the v3 SFT set), next to
the MiniCPM5-15B-A2.5B reference ([minicpm5-reference.md](minicpm5-reference.md)). Prepared 2026-12-14 from model cards, the vLLM
and mlx-lm release notes and the Hub API. Nothing was trained, deployed or downloaded; nothing paid ran.

## Facts

| | Qwen3.5-4B | MiniCPM5-2B | LFM3-1.7B | Nanbeige4.3-3B |
|---|---|---|---|---|
| Architecture | dense 4.66B VLM (same family as the 9B) | **`LlamaForCausalLM`**, 2.52B dense, 42 layers | 1.73B hybrid short-conv + attention, remote code | looped transformer, about 3B non-embedding (4.17B total), remote code |
| Licence | Apache-2.0 | Apache-2.0 | LFM Open License 1.0 (free under $10M revenue) | Apache-2.0 |
| bf16 size | 9.3 GB | about 5 GB | 3.5 GB | 8.3 GB |
| Tool format | XML `<function=..><parameter=..>` (as 9B) | XML `<function name=..><param name=..>` | XML `<function=..>`, `<tool_call>` | XML, `qwen3_coder` parser |
| vLLM | `qwen3_coder`; the 9B already runs on LMI 31 (vLLM 0.33), card says "main" for the 4B | model from 0.21; parser `minicpm5` is on the 15B card's 0.35.0 floor, so the DLC 0.35.0 | card says vLLM works, no parser flag or version given | `--tool-call-parser qwen3_coder --reasoning-parser qwen3`, no version, `trust_remote_code` |
| mlx-lm (release notes) | `qwen3_5` since 0.30.7; tool parser for it unverified | `llama` architecture is supported; `minicpm5` **tool parser added in 0.32.0** | **no `lfm3` implementation** found (only `lfm2*`) | **no looped-transformer implementation** found (`nanbeige` is the older arch) |
| MLX checkpoint (size from the Hub API) | `mlx-community/Qwen3.5-4B-MLX-4bit` 3.06 GB | `mlx-community/MiniCPM5-2B-mlx-4Bit` 1.43 GB (bf16 is 5.03 GB: over the 5 GB rule) | `LiquidAI/LFM3-1.7B-MLX-4bit` 0.99 GB | `mlx-community/Nanbeige4.3-3B-oQ8e` 4.45 GB |
| Vendor tool numbers | BFCL v4 50.3, TAU2 79.9 | BFCL v4 66.6, tau3 Banking 20.8 | BFCL v4 71.39 (vs Qwen3.5-9B 62.83) | claims beats every <=4B model; no table |
| Unsloth / LoRA path | same as the 9B (`unsloth/Qwen3.5-4B`) | Llama arch: standard | custom arch, unchecked | custom arch, unchecked |
| Downloads / age | 3.4M, March | new (2026-11) | 160k, December | 6k, updated 2026-12-14 |

Vendor numbers come from different harnesses and are not comparable to each other or to our grader.

## Local untuned bake-off on the Mac (`scripts/mlx_bakeoff.py`)

Writes no results unless run with `--go`. Serves each MLX checkpoint with `uvx --from mlx-lm mlx_lm.server` and runs
`python -m hrc_slm.eval agent --arm openai-compat:http://127.0.0.1:PORT --pipeline v3` on `data/agent/tasks_dev_v3.jsonl` (the dev set; never test or
locked probes), results to `results/bakeoff/`, server stopped by PID. The Hub API is asked for each repo's size first and anything over 5 GB
(`--max-gb`) or of unknown size is skipped. `uv run python scripts/mlx_bakeoff.py` prints the plan: all four candidates are under 5 GB
as MLX 4-bit/8-bit. The 15B MoE's MLX build is deliberately not in the list (over 5 GB).

**It did not run to a result today.** A two-model smoke (`--only qwen3.5-4b --only minicpm5-2b --limit 3`) failed before any weights were
fetched: `mlx_lm.server` aborts at startup (exit 134) on this Mac with "MLX requires Open MPI but this is MPICH", because the base conda
install (`/opt/anaconda3`, MPICH 4.3.2) is visible to MLX's distributed init. A cleaned PATH and `env -i` did not help. Likely fixes, not tried:
run from a machine or user without conda's MPICH, or `conda deactivate` plus removing `/opt/anaconda3/lib` from the loader's reach. The
runner now records the exit code and writes the server log to `results/bakeoff/server-<model>.log` instead of a generic message.
Also unverified: that `mlx_lm.server` honours the arm's `chat_template_kwargs` (thinking off) and returns parsed `tool_calls`; if not, the local numbers
are thinking-on and must say so. Because LFM3 and Nanbeige4.3 have no mlx-lm implementation, expect those two to fail to load even once MPI is fixed.

## Recommendation: two LoRA candidates, in this order

1. **Qwen3.5-4B** (`configs/qwen3.5-4b.yaml`, template `qwen3_5`, no new code). A pure size ablation of the 9B: identical template, parser,
   data and hyperparameters (a test pins that only `model_name` differs), served by the existing `qwen3.5-9b` profile
   (`deploy --model qwen3.5-9b`, bf16 9.3 GB fits the A10G without the eager override). It answers "is 9B needed?" for the cost curve with no
   integration risk. Weakest vendor tool score of the four, which is the point of a ablation, not a reason to skip.
2. **MiniCPM5-2B** (`configs/minicpm5-2b.yaml`, template `minicpm5`, profile `minicpm5-2b`). Apache-2.0, plain Llama architecture (every stack
   loads it), XML calls with a vLLM parser, the best vendor BFCL of the Apache models, 5 GB bf16 so it serves on ml.g5.2xlarge with room. It shares a
   model family with the reference arm, which gives a tuned-small vs untuned-large comparison inside one family.
   **One real trap, handled:** the 2B checkpoint ships an older chat template that prints a list argument as a Python repr
   (`<param name="ids">['t1']</param>`) where the newer 15B template and vLLM's parser use JSON. Training on the shipped template would teach a format
   the parser does not read and the merged model would carry it to serving. `train.TEMPLATES["minicpm5"]` therefore bundles the 15B template
   (`hrc_slm/train/templates/minicpm5.jinja`), installs it on the tokenizer before rendering, and saves it with the merged model; a test renders both
   and pins the difference. Its template also puts an empty think block on every historical assistant turn; this is harmless because every SFT record
   has one user query (`render_turns` raises on a second query rather than train a turn twice).

**Not recommended:** LFM3-1.7B (non-Apache licence, custom architecture, no mlx-lm support, vLLM parser and Unsloth path unconfirmed; keep as the edge
slide idea only) and Nanbeige4.3-3B (looped-transformer remote code, 6k downloads, model updated the day it was surveyed, claims without a table).
Revisit either only if the local bake-off, once MPI is fixed, shows one is competitive.

## Expected cost (extrapolated from the Qwen3.5-9B run, not measured)

Basis: 9B resumed job about 8.5 s per step at 16 sequences per step on an L40S ([gemma4-run.md](gemma4-run.md)); v3 SFT is 18,757 conversations, one text each,
so about 1,170 steps. Compute scales roughly with parameters (4B: x0.48, 2B: x0.26); load, merge and upload about 0.5 h.

| | Train (ml.g6e.xlarge $2.61/h) | Deploy + eval on ml.g5.2xlarge ($1.52/h), about 1.5 h | Total |
|---|---|---|---|
| Qwen3.5-4B | about 1.3 h + 0.5 h = 1.8 h = **$4.7** | about $2.3 | **$7 to $10** (cap $12) |
| MiniCPM5-2B | about 0.7 h + 0.5 h = 1.2 h = **$3.1** | about $2.3 (+ startup) | **$5.5 to $8** (cap $10) |

Add a 30-step smoke on the longest conversations first (about $0.50 each, the pattern in gemma4-run.md) and a repeat-crash allowance of about $3.
Run one at a time; teardown in the same session. Commands follow `docs/plans/gemma4-run.md`: replace the model and config, use `--model qwen3.5-9b` (4B) or
`--model minicpm5-2b` (2B) when serving. Neither run is started: the operator's go and the v3 data are prerequisites.

## What was added (offline, `tests/test_bakeoff_models.py`)

`configs/qwen3.5-4b.yaml`, `configs/minicpm5-2b.yaml`; `train.TEMPLATES["minicpm5"]` and `TemplateSpec.chat_template_file`; serve profiles
`minicpm5-15b-a2.5b`, `minicpm5-15b-a2.5b-fp8`, `minicpm5-2b`; vendored templates in `tests/fixtures/chat_templates/` (`minicpm5.jinja` = the 15B file,
`minicpm5_2b_shipped.jinja` = the 2B file as shipped, both Apache-2.0, fetched 2026-12-14); `scripts/mlx_bakeoff.py`.
