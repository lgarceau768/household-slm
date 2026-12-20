# Inference pipeline

How a request reaches the tuned model (Qwen3.5-9B v3.1; the first two attempts were Qwen3-8B) and comes back, for both lanes (categorize, agent), and why it is
set up this way. Code: `hrc_slm/serve/` (`client.py`, `sampling.py`, `arm.py`, `sagemaker.py`, `__main__.py`).

## Request path

```
caller (eval harness / demo / HRC server)
  -> SageMakerArm            hrc_slm/serve/arm.py       lane -> sampling, wall-clock latency, GPU cost per call
  -> SageMakerChatClient     hrc_slm/serve/client.py    length guard, request body, retries, request log
  -> boto3 sagemaker-runtime InvokeEndpoint             SigV4-signed HTTPS, application/json
  -> SageMaker real-time endpoint                       variant, or inference component (scale-to-zero mode)
  -> LMI container (DJL Serving 0.40, LMI 31, vLLM)     OpenAI chat-completions schema, rolling batch
  -> vLLM: chat template (thinking off) -> generate -> tool-call parser (qwen3_coder for Qwen3.5; hermes for the old Qwen3-8B)
  <- OpenAI-style completion {choices[0].message{content, tool_calls}, finish_reason, usage}
  <- client normalize: strip any <think> block, XML/Hermes text fallback -> tool_calls
  <- arm: Completion (categorize) or ChatTurn (agent); eval parses/grades, HRC acts
```

HRC (TypeScript, branch `feature/llm-provider-sagemaker`) calls the same endpoint with the same body shape through
`@aws-sdk/client-sagemaker-runtime` (see [hrc-integration.md](../hrc-integration.md)). The eval harness and the
serve CLI use the Python client above.

## Container and model

- Image `djl-inference:0.40.0-lmi31.0.0-cu130` (`LMI_IMAGE_TAG`), one instance from a five-type pool (`ml.g5.2xlarge` first: 1x A10G 24 GB, $1.52/h), created by `uv run hrc-demo up|status|down` (endpoint `hrc-slm-demo`, regions tried in order, [production.md](production.md)).
- Merged weights (LoRA folded into the base): bf16 for Qwen3.5-9B v3.1 (`OPTION_DTYPE=bf16`, `OPTION_LANGUAGE_MODEL_ONLY=true`, eager vLLM, 0.95 GPU memory utilization; recorded in `deploy/records/hrc-slm-demo.json`); fp16 for the old Qwen3-8B. Tensor parallel 1.
- `OPTION_ROLLING_BATCH=vllm`: continuous batching, so concurrent requests share the GPU instead of queueing.
- `OPTION_MAX_MODEL_LEN=16384` (`sampling.MAX_CONTEXT_TOKENS`). Agent conversations grow with tool results; at the
  old 8,192 limit one 8,293-token prompt broke the rolling batch for every later request.
- Tool calling: `OPTION_ENABLE_AUTO_TOOL_CHOICE=true`, `OPTION_TOOL_CALL_PARSER=qwen3_coder` for Qwen3.5-9B (`hermes` for the old Qwen3-8B). The reasoning parser
  variables are deliberately unset (they made tool calls land in `content`; test-pinned).
- Data capture is never configured: request and response bodies carry household data.

## Chat template, thinking off

Qwen3 and Qwen3.5 are hybrid thinking models; this project uses them with thinking off everywhere. Training renders every
example with `enable_thinking=False` (`hrc_slm.prompts.CHAT_TEMPLATE_KWARGS`), so the generation prompt ends with an
empty `<think></think>` block and the model answers directly. Serving must render the same prompt:

1. Every request body carries `chat_template_kwargs: {"enable_thinking": false}`.
2. LMI did not forward that field, so the served model started reasoning and ran out of tokens. The fix is in the
   weights folder: `scripts/patch_chat_template.py` flips the template default to thinking off, so serving matches
   training whatever the request carries.
3. Defence in depth: the client strips any `<think>...</think>` from a reply and flags it
   (`thinking_stripped`); `invoke` warns on stderr, and the smoke check fails if markup leaks into an answer.

## Tool calls

The agent lane sends the 10 HRC tools (`hrc_slm.tools.schema.to_openai_tools()`, the same schemas HRC uses; under pipeline v3.1 that is 9 of them without `mark_reimbursable`, plus `sum_transactions`) with
`tool_choice: "auto"`. The current model, Qwen3.5-9B v3.1, emits XML (below). The old Qwen3-8B emitted Hermes blocks (`<tool_call>{"name": ..., "arguments": {...}}</tool_call>`);
vLLM's hermes parser turned them into OpenAI `tool_calls`. If the server returns the raw text instead, the client
parses the blocks itself (`parse_hermes_tool_calls`); a malformed block is left in the text, and the eval arm records
it as an invalid call (the agent loop answers it with an error result, never a silent drop). Parallel calls are
answered in order.

Qwen3.5-9B (the current model) and Qwen4 (a candidate profile) emit XML (`<tool_call><function=NAME><parameter=KEY>VALUE</parameter>
</function></tool_call>`), parsed by vLLM's `qwen3_coder` / `qwen4` parsers. For those profiles only, the client's
fallback parses leftover XML strictly and all-or-nothing: every block complete, only tools and parameters the request
offered, values typed by their schema, no prose after the calls. Otherwise the content is left as is and graded as a
leak (tested by round-tripping calls through the vendored chat templates). Write tools never execute unconfirmed in HRC: they return a preview and the UI asks the user.

## Sampling per lane

One config, `hrc_slm/serve/sampling.py` (`LANES`), used by the eval arm, the serve CLI (`invoke`, `smoke`) and
the demo through `SageMakerArm`.

| Lane | temperature | top_p | max_tokens | Why |
|---|---|---|---|---|
| categorize | 0 (greedy) | - | 128 | One small JSON object. Determinism matters (same descriptor, same category; reproducible evals, stable ledger) and diversity has no value. The 128-token bound fits the JSON with room to spare and makes greedy safe: a repetition loop is cut off and counted as a parse failure. v1 measured 0.0% invalid on 8,000 synthetic rows. |
| agent | 0.2 | 0.9 | 1024 | Tool names and arguments (dates, item names, amounts) must be exact, which argues for greedy; but multi-step tool loops are where greedy decoding degenerates into repetition (the Qwen3 model card: "DO NOT use greedy decoding, as it can lead to performance degradation and endless repetitions"). A low temperature keeps argument tokens effectively deterministic while a 0.9 nucleus breaks ties that would loop. 1024 tokens holds a tool call plus a short answer. |

Qwen's card suggests temperature 0.7, top_p 0.8, top_k 20 for non-thinking mode. That targets open-ended chat; this
model was fine-tuned on short structured outputs and exact tool arguments, so both lanes stay lower. These values
are unchanged since 2026-12-10, so every v1 run and the v2 runs use the same sampling and compare like for like.
Reproducibility: categorize is deterministic up to GPU batch numerics; agent runs are not bit-reproducible, which
is why agent results are reported with household-resampled 95% intervals over 300 tasks rather than as single runs.

Reasoning arms (candidate models only): `sagemaker:<endpoint>?reasoning=low` (or `invoke`/`smoke --reasoning low`)
sends `chat_template_kwargs {"reasoning_effort": "low"}` instead of `enable_thinking=false` (replaced, not merged: the
Qwen4 template raises on the combination), raises both lanes' `max_tokens` to 4,096 because thinking tokens count
against it, keeps the lane temperatures, and names the arm `...+reasoning-low` in result files. The default is
thinking off, the setting the tuned models were trained with.

Not used: `n > 1`, best-of, self-consistency, retry-until-valid, or constrained (grammar/JSON-schema) decoding. The
point of the study is what the tuned model does on its own; a malformed answer is scored as a failure.

## Limits

- Context: 16,384 tokens per request. The client estimates the size before sending (JSON characters / 2.8 plus
  `max_tokens`, deliberately pessimistic) and raises `sampling.ContextTooLong` instead of sending a request that
  could break the rolling batch. The agent loop scores that as `context_overflow` (a failed task).
- Output: 128 tokens (categorize), 1024 per turn (agent); `finish_reason: length` becomes `stop_reason: max_tokens`,
  a failed task.
- Agent loop: at most 8 model calls per task (eval and HRC), with the step guard below.
- SageMaker real-time invocations must answer within 60 s.

## Pipeline v3 (opt-in, agent lane)

`--pipeline v3` removes `mark_reimbursable` from the model's tools, normalizes category names, hints on empty searches and adds one prompt line; the default `v2` is unchanged. See [pipeline-v3.md](pipeline-v3.md).

## Step guard (agent loop)

`hrc_slm/eval/agent_runner.run_task` guards every arm (Claude and Qwen alike) against tool loops, a sampling
degeneration seen in the tuned model on long contexts (it re-sent the same search up to 7 times and hit max_steps):

- A read tool call identical to an earlier one (same name and arguments) is not executed again; its result tells the
  model it already has that result and must answer or call something different. Write tools are never guarded.
- After 2 such repeats, or before the 8th and last model call, the loop adds a user message telling the model to
  answer now from the results it has. That call ends the task; a tool call in it is dropped, not executed.
- Guard events are saved per task (`trajectory["guard"]`); grading rules are unchanged. Runs without a repeat that end
  before the last call send byte-identical messages, and no saved Sonnet run would have changed
  ([step-guard.md](../plans/step-guard.md)). It is an inference-time harness rule, not a model change; HRC's own
  TypeScript loop does not have it yet.

## Error handling

| Failure | Behaviour |
|---|---|
| Throttling, HTTP 429/5xx from SageMaker, connection refused or connect timeout, `ModelError` with container status 429/503 | Retried at most 2 times (3 attempts) with full-jitter exponential backoff (up to 1 s, then 2 s). botocore's own retries are off so the bound is exact. |
| `ModelError` with any other container status, validation errors, other 4xx | Not retried: `InferenceError` with the AWS code, HTTP status, container status and attempt count. |
| Read timeout (70 s, above SageMaker's 60 s) | Not retried: the request may still be running on the GPU, and resending would double the load. |
| Over-long prompt | `ContextTooLong`, never sent. |
| Malformed model output (bad JSON, unknown category, unparseable tool call) | Returned as is, never retried; the caller scores it (strict parser, no repair). |
| Scale-to-zero endpoint with no copy | Fails fast with the AWS error; a copy comes back in minutes, so callers wait and retry at that scale, not in the client. |

The eval agent runner catches errors per task, so one endpoint failure fails that task (`error:*`) without losing
a paid run.

## Request logs

Each request writes one JSON line to the `hrc_slm.serve.requests` logger (stderr in the CLI):

```json
{"event": "invoke", "lane": "agent", "endpoint": "hrc-slm-tuned", "status": "ok", "attempts": 1,
 "latency_s": 2.41, "prompt_tokens": 3120, "completion_tokens": 58, "max_tokens": 1024,
 "finish_reason": "tool_calls", "n_tool_calls": 1, "thinking_stripped": false}
```

`status` is `ok`, `error` (with `error_code`, `http_status`) or `context_too_long` (with `est_tokens`). Logs never
contain message text, tool arguments, tool results or answers, because they carry household data (tested).
SageMaker's CloudWatch metrics (`ModelLatency`, `OverheadLatency`, `Invocation5XXErrors`) and the deploy alarms
cover the server side.

## Latency and cost fields

- Client: every response dict gets `latency_s` (wall time including retries) and `attempts`.
- Arm: `Completion.latency_s` / `ChatTurn.latency_s`, `usage` (input/output tokens) and `cost_usd` =
  `GPU_HOURLY[instance] * latency_s / 3600` (the GPU time of a saturated endpoint; idle time is in the cost curve).
- Eval results: `metrics.overall.latency_p50/latency_p95` per run (per call for categorize, per task for agent).

## Measured performance (Qwen3.5-9B v3.1, one GPU per endpoint)

Only numbers from committed files are used here. Latency is wall-clock per call (categorize) or per whole task including every tool step (agent), measured **under load**: 8 concurrent calls for categorize, 4 concurrent tasks for agent. A single user alone would see lower latency. Cost is GPU time per call at the hourly price while the endpoint is busy (idle time is in [costs.md](costs.md)).

| Lane | Arm and instance | n | p50 | p95 | Cost per 1k | Source |
|---|---|---|---|---|---|---|
| categorize | v3.1, ml.g5.2xlarge | 8,000 synthetic | 1.79 s | 2.11 s | $0.77 calls | [`results/categorize_latency_v31.json`](../../results/categorize_latency_v31.json) |
| categorize | Haiku 5.5 (Bedrock) | 8,000 synthetic | 0.65 s | 1.21 s | $0.14 calls | same |
| agent | v3.1, ml.g5.2xlarge (us-east-2) | 600 tasks | 9.1 s | 19.3 s | $4.30 tasks | [`results/agent_report_v31_grader_v3.md`](../../results/agent_report_v31_grader_v3.md) |
| agent | v3 9B, ml.g5.2xlarge | 600 tasks | 10.1 s | 19.0 s | $4.51 tasks | same |
| agent | Sonnet 5.5 (Bedrock) | 600 tasks | 2.8 s | 4.5 s | $22.84 tasks | same |
| agent | Haiku 5.5 (Bedrock) | 600 tasks | 2.8 s | 5.3 s | $1.24 tasks | same |
| agent | v2c weights, ml.g6e.xlarge (Montreal, L40S 48 GB), pipeline v3 | 600 tasks | 5.3 s | 9.7 s | $4.10 tasks | [`results/agent_report_pipeline_v3.md`](../../results/agent_report_pipeline_v3.md) |

Reading the table:

- An agent task is about 2.6 model calls (mean steps 2.58 for v3.1, same report), so 9.1 s is roughly 3.5 s per call, 5 times a Haiku or Sonnet task. The L40S instance ran the same model size about 1.7 times faster at p50 than the A10G; that row used the older v2c weights, so it shows the instance effect, not a v3.1 measurement.
- v3.1 costs about a fifth of Sonnet per agent task but only while the GPU is kept busy; an always-on endpoint is about $1,110 a month ([costs.md](costs.md)).
- Endpoint start-up (not request latency): 12.3 minutes on `ml.g6e.xlarge` (2026-12-14) and 13.7 minutes on `ml.g5.2xlarge` (2026-12-20), from `deploy/startup-times.jsonl`.
- The 2026-12-20 live side-by-side run (`results/demo/demo_20261220T103600.json`, 5 categorizations and 4 agent tasks per arm) took 38.7 s end to end for the tuned model against 18.2 s for Haiku and 18.7 s for Sonnet; that is a tiny sample and includes serial tool loops.

What was done for speed: continuous batching (`OPTION_ROLLING_BATCH=vllm`, so the concurrent calls above share the GPU), bounded outputs (128 tokens categorize, 1,024 agent), thinking off, the model merged into one set of bf16 weights (no adapter at inference), and one fixed 16,384-token context.

**Eager mode, and why it is slow.** On the 24 GB A10G, Qwen3.5-9B in bf16 ran out of memory in vLLM's CUDA-graph memory profiling (21.5 of 22 GiB used after the weights, 2026-12-12). The serving profile therefore sets `OPTION_ENFORCE_EAGER=true` and `OPTION_GPU_MEMORY_UTILIZATION=0.95` on the 24 GB instance types (`DLC_INSTANCE_OVERRIDES` in `hrc_slm/serve/sagemaker.py`). Eager mode skips CUDA-graph capture, which costs decode speed; it was chosen to fit the card, not measured against a graph-captured run, which would need a 48 GB instance.

**Not measured** (no numbers exist, so none are claimed): a concurrency sweep or throughput (tokens per second, requests per second) at different batch sizes; a batching or `max_num_seqs` tuning run; quantization (FP8, AWQ, GPTQ, 4-bit) speed or quality; speculative decoding; whether vLLM's prefix cache reuses the shared system prompt on this container; graph-captured versus eager on the same GPU; latency for a single unloaded user; latency in the cascade (it was merged offline from saved results, not run live). None of these was a pass mark in the plan (quality and cost were), and no run was made for them; every endpoint hour is billed, and the evaluations used the serving profile as first deployed.

## History: measured performance of the Qwen3-8B v1 and v2 runs (one ml.g5.2xlarge)

These rows are the earlier model. The raw run files named in the Reference column are kept locally and are not committed; the pooled (test + held-out, 600 tasks) agent figures are in the committed [`results/agent_report_v1.md`](../../results/agent_report_v1.md) and [`results/agent_report_v2.md`](../../results/agent_report_v2.md). The v3.1 numbers are in the previous section.

| Lane | Rows | p50 | p95 | Cost | Reference (local run file) |
|---|---|---|---|---|---|
| categorize (8 concurrent) | 8,000 synthetic | 1.20 s | 1.34 s | $0.51 / 1k calls | `results/categorize_sagemaker-hrc-slm-tuned_full8k.json` |
| agent task, test | 300 | 7.7 s | 13.1 s | $3.31 / 1k tasks | `results/agent_sagemaker-hrc-slm-tuned_test3.json` |
| agent task, held-out | 300 | 8.5 s | 17.0 s | $3.87 / 1k tasks | `results/agent_sagemaker-hrc-slm-tuned_heldout1.json` |
| v2 categorize (8 concurrent) | 8,000 synthetic | 1.18 s | 1.33 s | $0.50 / 1k calls | `results/categorize_sagemaker-hrc-slm-tuned-v2_full8k.json` |
| v2 agent task, test | 300 | 7.9 s | 13.9 s | $3.45 / 1k tasks | `results/agent_sagemaker-hrc-slm-tuned-v2_test3.json` |
| v2 agent task, held-out | 300 | 9.2 s | 21.2 s | $4.19 / 1k tasks | `results/agent_sagemaker-hrc-slm-tuned-v2_heldout1.json` |
| agent task, Sonnet 5.5 (Bedrock), test | 300 | 2.9 s | 5.5 s | $23.03 / 1k tasks | `results/agent_bedrock-claude-sonnet-5-5_test1.json` |

The categorize run used 8 concurrent calls, so its per-call GPU cost is an upper bound (`hrc_slm/eval/categorize.py`).
An agent task is several model calls (one per tool step plus the answer), so the per-task latency is the sum.
v2 serves at the same speed as v1 per call (same model size and settings); its agent tasks take slightly longer
because it makes more calls per task (mean 2.87 steps vs 2.68, `results/agent_report_v2.md`).

Where the time goes and what is already done for it: merged weights (no adapter overhead at inference),
continuous batching, short bounded outputs (128 / 1024 tokens), thinking off (no hidden reasoning tokens), and
identical system prompts per lane (vLLM's prefix caching can reuse them; not verified on this container).

## Health check

```bash
AWS_PROFILE=llm_class uv run python -m hrc_slm.serve smoke --endpoint <name> --region <region>
```

Sends one categorize call (an invented merchant) and one agent task (a synthetic dev household, one read-only
question) through the same arm and sampling as the eval. Prints a JSON report (category parsed, tools called,
stop reason, answer length, latency, tokens; never the answer text) and exits 0 only if the categorize reply parses
strictly and the agent stopped normally after a valid tool call with a non-empty answer free of markup. It checks
the pipeline, not accuracy. Cost: two to four model calls on an endpoint that is already up (under a cent of GPU
time); the endpoint's hourly cost is the real cost, so tear it down in the same session.
