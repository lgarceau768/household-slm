# Gemma-4-12B-it LoRA: run plan (board item `gemma4-12b`)

Other-family candidate from [hf-model-survey.md](hf-model-survey.md) section 7 and [open-questions.md](../open-questions.md)
item 4. Same recipe, data and eval rows as Qwen3.5-9B ([candidates.md](candidates.md)), so the comparison isolates the
model. Everything below was prepared offline on 2026-12-14 (model card, `tokenizer_config.json`, `chat_template.jinja`,
`generation_config.json` and the vLLM recipe/docs read over the web; no weights downloaded, nothing paid run).
Numbers not measured yet are marked estimates. Region us-west-2, profile and role as for the Qwen3.5 run.

## What is implemented (offline, tested in `tests/test_gemma4.py`)

| Piece | Where |
|---|---|
| `train.TEMPLATES["gemma4"]`: one (prompt, completion) pair per assistant turn, loss on the completion only | `hrc_slm/train/train.py` (`render_pairs`, `build_texts`, `check_bos`) |
| Launcher config, same hyperparameters as `configs/qwen3.5-9b.yaml` (a test pins every other key) | `configs/gemma4-12b.yaml` |
| Serving presets `gemma4-12b` (ml.g6e.xlarge, bf16) and `gemma4-12b-fp8` (ml.g5.2xlarge, FP8) | `hrc_slm/serve/sagemaker.py` `PROFILES` |
| Bring-your-own image fallback (digest-pinned `vllm/vllm-openai:gemma4-unified-cu129`) | `deploy/byo-vllm-gemma4/Dockerfile` |
| The model's own chat template, vendored unmodified at revision 43c9d01 | `tests/fixtures/chat_templates/gemma4.jinja` |

The v2 SFT files (`data/sft_v2`) need no re-render: the template turns their OpenAI-style messages into Gemma's format.
Rendering all 1,200 sampled train records with the real template raised no error.

## Facts from the model files

- google/gemma-4-12B-it: Apache-2.0, not gated, 11.95B dense, bf16 24 GB, `Gemma4UnifiedForConditionalGeneration`
  (encoder-free multimodal; text-only here). Unsloth mirror `unsloth/gemma-4-12b-it` exists. The checkpoint was saved
  with transformers 5.10.0.dev0, so training needs transformers >= 5.10.
- Turns: `<bos><|turn>system\n...<turn|>\n<|turn>user\n...<turn|>\n<|turn>model\n...<turn|>\n`. Tool declarations sit in the
  system turn (`<|tool>declaration:NAME{...}<tool|>`). Thinking is off by default (`enable_thinking | default(false)`), so
  the training and serving default is already the trained setting and no chat-template patch is needed
  (`scripts/patch_chat_template.py` was for Qwen3.5, whose default is thinking on).
- Tool calls: `<|tool_call>call:NAME{key:value,...}<tool_call|>`, strings wrapped in `<|"|>`. Results go **inside the same
  model turn**: `<|tool_response>response:NAME{value:<|"|>JSON<|"|>}<tool_response|>`, then the model continues. A user query
  is one model turn, however many tool rounds it takes.
- `generation_config.json` eos ids are `[1, 106, 50]` = `<eos>`, `<turn|>`, `<|tool_response>`: generation stops after the
  calls (id 50), which is exactly where the client supplies results. Sampling defaults: temperature 1.0, top_p 0.95, top_k 64;
  our lanes keep their own sampling (greedy categorize, 0.2/0.9 agent) for a like-for-like comparison (decision-log 19).

## Training template: what differs from Qwen3.5, and why (decision-log, "2026-12-14 (gemma4-12b offline prep)")

1. **Per assistant turn, not per query, and no marker-based masking.** The generation prompt starts a model turn with an
   empty thought block (`<|turn>model\n<|channel>thought\n<channel|>`), but the template omits it when it re-renders the turn
   as history, and after a tool result the prompt adds nothing (it ends `<tool_response|>`). So the response marker is
   different for the first turn of a query and for resumed turns, and a whole-query render never contains the first turn's
   inference prompt. Unsloth's `train_on_responses_only` takes one marker, so Gemma rows are pre-tokenized
   (prompt ids + completion ids, prompt labels -100) and trained with `DataCollatorForSeq2Seq`. Cost: the shared prefix is
   re-read per turn, 1.42x the rows of Qwen3.5 (sample of 1,200 records) and 1.53x the characters.
2. **Tool results carry the call's name and id** (`_inference_shaped_messages`). The SFT files have neither, the agent loop
   sends both. Without them the template prints `response:unknown`, and with missing ids it prints the last call's name for every
   result of a parallel call (1,910 of the 6,746 tool-call turns in `sft_v2` are parallel).
3. **Tool-call turns are rendered silent** (text blanked, 210 of 6,746 carry some). With text, the template places it after the
   results and, when the history ends there, closes the model turn with `<turn|>`: the next prompt would sit outside a model
   turn. **Follow-up for the agent loop** (`hrc_slm/eval/agent_runner.py` keeps `content` on tool-call turns): blank it for the
   Gemma profiles, or accept that a Gemma turn that does emit text before a call produces a broken next prompt. The tuned model
   learns silent calls, so this should be rare; the smoke check below looks for it.
4. **BOS:** the template prints `<bos>`; rows are tokenized with no special tokens (as vLLM does), and `check_bos` stops the job at
   start if the first row does not begin with exactly one BOS.
5. Training logs `trainable_tokens=N of M` (a few percent to about a quarter; 100% means the labels were lost).

## Serving: which image

| Image | vLLM | Gemma 4 12B | Verdict |
|---|---|---|---|
| LMI `djl-inference:0.40.0-lmi31.0.0-cu130` (Qwen3/3.5 path) | 0.33.0 | no mention of Gemma 4 found in the v0.33.0 release page (truncated), and the vLLM recipe says the 12B architecture is not in a stable release | **Treated as unsupported** (unproven; do not spend a deploy on it) |
| AWS vLLM DLC `vllm:0.35.0-gpu-py314-cu132-ubuntu24.04-sagemaker` | 0.35.0 (2026-12-08) | docs list `Gemma4UnifiedForConditionalGeneration` and the 0.35.0 notes mention "Gemma 4 Unified"; not confirmed in this build | **Default profile**, first try |
| BYO `vllm/vllm-openai:gemma4-unified-cu129` (amd64 digest `sha256:8b651ab8...`, 11.6 GB) | the build the vLLM recipe names for this model | yes (recipe) | **Fallback** if the DLC rejects the architecture or CUDA 13.2 does not start on the g6e driver |

Tool parser: **`gemma4`** (`--enable-auto-tool-choice --tool-call-parser gemma4`, vLLM >= 0.23). The recipe also passes
`--chat-template examples/tool_chat_template_gemma4.jinja`; the profile does not, so vLLM uses the merged model's own template, the
one trained with (the vLLM copy is older than Google's 2026-07-09 canonical one). No reasoning parser (thinking is off); if a smoke
reply shows "thought" text in `content`, add `SM_VLLM_REASONING_PARSER=gemma4` to `GEMMA4_ENV` and redeploy. The client needs no
XML fallback: the parser returns structured `tool_calls`.

The BYO path needs: an ECR repo in the operator account, the image built from `deploy/byo-vllm-gemma4/Dockerfile` with the Qwen4
build context (it holds the shared `SM_VLLM_*` entrypoint), a Docker v2 manifest (no provenance, no OCI index), and
`--image <account>.dkr.ecr.us-west-2.amazonaws.com/hrc-slm-vllm:gemma4` on `deploy`. The same `SM_VLLM_*` env works unchanged; the
weights still come from the S3 merged prefix, so this is simpler than Qwen4.

Hardware: bf16 weights are 24 GB, which does not fit the A10G (22 GiB usable), so the default is **ml.g6e.xlarge** (L40S 48 GB,
$2.6054/h; quota 1; had no capacity once on 2026-12-13, so use `--instance-pool ml.g6e.xlarge,ml.g6e.2xlarge`). Fallback
**ml.g5.2xlarge with FP8** online quantization (`gemma4-12b-fp8`, 12 GB, eager, 0.95 memory, $1.52/h): that scores a quantized copy of
the tuned model, so label it as such and prefer bf16 for the headline.

## Commands

`BUCKET`, `ROLE`, `PROFILE` as in candidates.md. Paid steps are one at a time; each ends with a teardown or a stop.

```bash
# 0. Smoke data: the 200 longest conversations, so 30 steps probe peak memory at the 16k limit (free, offline)
python3 - <<'EOF'
import json, pathlib
rows = sorted((l for l in open("data/sft_v2/train.jsonl")), key=len, reverse=True)[:200]
out = pathlib.Path("data/sft_v2_longest"); out.mkdir(exist_ok=True)
for n in ("train", "dev"):
    (out / f"{n}.jsonl").write_text("".join(rows))
EOF

# 1. PAID smoke, 30 steps (estimate: about 12 min incl. startup, about $0.60 on ml.g6e.2xlarge at $2.8026/h; cap $1)
uv run --group aws python -m hrc_slm.train sagemaker --bucket BUCKET --role-arn ROLE --profile PROFILE \
  --region us-west-2 --instance ml.g6e.2xlarge --job-name hrc-slm-gemma4-12b-smoke --data-dir data/sft_v2_longest \
  --hp config=configs/gemma4-12b.yaml --hp max_steps=30 --max-runtime 3600 \
  --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True --env UNSLOTH_GC_KEEP_LAYERS=0
uv run --group aws python -m hrc_slm.train logs hrc-slm-gemma4-12b-smoke --profile PROFILE --region us-west-2
uv run --group aws python -m hrc_slm.train status hrc-slm-gemma4-12b-smoke --profile PROFILE --region us-west-2

# 2. PAID full run (only after the step 1 checklist passes); the --env pair is decision-log 41's CUDA memory fix
uv run --group aws python -m hrc_slm.train sagemaker --bucket BUCKET --role-arn ROLE --profile PROFILE \
  --region us-west-2 --instance ml.g6e.2xlarge --job-name hrc-slm-gemma4-12b-v2 --data-dir data/sft_v2 \
  --hp config=configs/gemma4-12b.yaml --max-runtime 36000 \
  --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True --env UNSLOTH_GC_KEEP_LAYERS=0
# A crash resumes from S3 checkpoints: copy checkpoints/<old job>/ to checkpoints/<new job>/ and relaunch under a new name (decision 41).
# If it stalls on capacity (> 20 min "waiting"): stop it and use ml.g6e.4xlarge ($3.76/h, same GPU), as the Qwen3.5 smoke did.

# 3. PAID deploy, smoke gate, the four evals, teardown in one script (teardown runs on EXIT and retries).
#    Endpoint name contains "tuned" so the cost script finds it. Set the UTC cutoffs (yyyymmddHHMM) to the credential window.
MERGED=s3://BUCKET/hrc-slm/models/hrc-slm-gemma4-12b-v2/output/model/merged/
aws s3 ls $MERGED --profile PROFILE --region us-west-2 | grep -E "chat_template|config.json|tokenizer"   # template must be present
DEPLOY_CUTOFF=YYYYMMDDHHMM HARD_STOP=YYYYMMDDHHMM scripts/runners/eval_ep.sh us-west-2 hrc-slm-tuned-gemma4 \
  "--model gemma4-12b --model-s3 $MERGED --instance ml.g6e.xlarge" \
  "sagemaker:hrc-slm-tuned-gemma4?instance=ml.g6e.xlarge&model=gemma4-12b"
```

`eval_ep.sh` runs, in order, the same rows as every other arm (run ids match the Qwen3.5 files):

```bash
ARM="sagemaker:hrc-slm-tuned-gemma4?instance=ml.g6e.xlarge&model=gemma4-12b"
uv run --group aws python -m hrc_slm.eval categorize --arm "$ARM" --data data/synth/test.jsonl --runid full8k --concurrency 8
uv run --group aws python -m hrc_slm.eval categorize --arm "$ARM" --data data/private/golden.jsonl --out-dir results/private --runid golden2 --concurrency 8
uv run --group aws python -m hrc_slm.eval agent --arm "$ARM" --tasks data/agent/tasks_test.jsonl --concurrency 4 --runid test3
uv run --group aws python -m hrc_slm.eval agent --arm "$ARM" --tasks data/agent/tasks_test_heldout.jsonl --concurrency 4 --runid heldout1
```

Step by step instead of the runner (deploy, smoke, then the four commands above, then teardown):

```bash
uv run --group aws python -m hrc_slm.serve deploy --endpoint hrc-slm-tuned-gemma4 --model gemma4-12b --model-s3 $MERGED \
  --instance ml.g6e.xlarge --role-arn ROLE --profile PROFILE --region us-west-2 --max-instances 1
#   capacity fallback: replace --instance with --instance-pool ml.g6e.xlarge,ml.g6e.2xlarge
#   DLC rejects the architecture: build and push deploy/byo-vllm-gemma4, then add --image ACCOUNT.dkr.ecr.us-west-2.amazonaws.com/hrc-slm-vllm:gemma4
#   A10G instead of the L40S: --model gemma4-12b-fp8 (default instance ml.g5.2xlarge); score it as "gemma4 fp8"
uv run --group aws python -m hrc_slm.serve smoke --endpoint hrc-slm-tuned-gemma4 --model gemma4-12b --profile PROFILE --region us-west-2
uv run --group aws python -m hrc_slm.serve teardown --endpoint hrc-slm-tuned-gemma4 --profile PROFILE --region us-west-2
aws sagemaker list-endpoints --profile PROFILE --region us-west-2   # confirm nothing is left
```

## Go/no-go

**Smoke (step 1), before the full run**
- [ ] Imports work: transformers >= 5.10 and an Unsloth that knows `gemma4_unified`. If not, retry with
      `--image huggingface-pytorch-training:2.11.0-transformers5.13.1-cu130-amzn2023` (transformers 5.13.1); if the mirror fails to load, set
      `--hp model_name=google/gemma-4-12B-it`.
- [ ] `train=`, `dev=`, `dropped_too_long` printed, no "Gemma markers" error, no "exactly one BOS" exit.
- [ ] `trainable_tokens=N of M` is well below 100%.
- [ ] No OOM on the longest conversations (24 GB of weights leaves about 24 GB on the 48 GB card, against 29 GB for Qwen3.5, which
      itself crashed once at 16k; the 262k vocabulary makes the logits large). If it OOMs, run the full job with
      `--hp max_seq_length=12288` (more conversations dropped; say so in the results).
- [ ] The first logged losses are finite and fall; dev eval loss at step 30 is in the same range as Qwen3.5's 0.199.
- [ ] s/step x about 1,400 steps fits `--max-runtime` 10 h and the cap; checkpoints reach S3 every 200 steps.
- [ ] After a full run: `merged/` has `config.json`, the tokenizer files and `chat_template.jinja` (Unsloth saves the multimodal checkpoint
      and processor; vLLM loads the processor config even for text-only serving).

**Deploy (step 3)**
- [ ] Endpoint InService within the startup budget (2,400 s). If the container exits on an unknown architecture or CUDA error, go to the BYO image.
- [ ] `smoke` exits 0: a categorize reply and an agent task with parsed `tool_calls` (not `<|tool_call>` text in `content`), no "thought" text.
- [ ] After the first agent result, grep a few trajectories for an assistant turn with both text and tool calls (follow-up 3 above).

## Cost estimate

Grounded in Qwen3.5's actual jobs: the full run needed 984 steps (15,798 train texts / 16); it crashed at step 377 and the resumed job
`hrc-slm-qwen35-9b-v2c` ran steps 200 to 984 on ml.g6e.2xlarge from about 15:10 to 17:21 UTC on 2026-12-12 (at most 2.25 h wall, start-up and
merge included), so about 8 to 9 s/step with the memory fixes on. The smoke rerun took 30 steps in about 7 min. The Qwen3.5 eval ran
71 min on a g5.2xlarge ($1.80, [progress.md](../progress.md) 2026-12-13).

| Step | Basis | Estimate |
|---|---|---|
| Smoke, ml.g6e.2xlarge | 30 steps of the longest texts + model load | about 12 min, **$0.60** (cap $1) |
| Full training | steps 22,544 per-turn rows / 16 = about 1,400 (Qwen3-8B v2 had 1,397); per step 8.5 s x 1.34 (1.08x tokens per row x 1.24x parameters) = about 11.5 s; about 4.5 h + 0.5 h load, merge and upload | about 5 h, **$14** (range $12 to $20; cap $25) |
| Deploy + eval, ml.g6e.xlarge | 25 to 40 min start-up + the Qwen3.5 eval's 71 min, scaled for a 12B bf16 on an L40S (similar decode speed to the 9B on the A10G) | 1.5 to 2.2 h, **$4 to $6** at $2.6054/h |
| Total | | **about $19 to $27**; suggested cap **$30**. A repeat of the Qwen3.5 mid-run crash adds about 1 h ($3). |

Elapsed: about 6.5 to 8 h on one day if capacity is found; run steps 1 and 2 early and the eval the same day, since the
evals and teardown need to finish inside the credential window. Deadline for results: well before the 2026-12-27 slides item.

## Decision after the eval

Compare against Qwen3.5-9B (synthetic 94.2%, golden 90.7%, agent 89.7% / 88.7%, 3 critical) on the same rows with the same paired
intervals. Report Gemma either way: it is the other-family arm. Keep the bf16 and FP8 scores apart if both are run. The cost-curve
chart picks it up by adding a `gemma4` entry to `EXTRA_SELFHOSTED` in `scripts/cost_curve.py` (not done here: file in use by another item).

Sources (read 2026-12-14): huggingface.co/google/gemma-4-12B-it (card, `tokenizer_config.json`, `chat_template.jinja`,
`generation_config.json`, `config.json`), recipes.vllm.ai/google/gemma-4-12B-it, docs.vllm.ai supported models, the vLLM v0.33.0
and v0.35.0 release pages, Docker Hub tags of `vllm/vllm-openai` (`gemma4-unified*`).
