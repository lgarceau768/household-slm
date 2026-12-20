# API

The tuned model (Qwen3.5-9B v3.1) is served behind a SageMaker real-time endpoint with an **OpenAI chat-completions** body. Callers sign
with SigV4 through `InvokeEndpoint` (`sagemaker-runtime`); there is no public HTTP URL. The Python client is
`hrc_slm/serve/client.py` (`SageMakerChatClient`); HRC's TypeScript provider sends the same body
([../hrc-integration.md](../hrc-integration.md)). The full request path is in [inference-pipeline.md](inference-pipeline.md).

```text
POST InvokeEndpoint  EndpointName=<endpoint>  [InferenceComponentName=<endpoint>-ic]
ContentType: application/json   Accept: application/json
```

Least-privilege caller policy: `sagemaker:InvokeEndpoint` on the one endpoint ARN (`deploy/iam/invoke-policy.json`, or
the `invoke` policy in `infra/iam.tf`).

## Lane 1: categorize

Request (sampling from `serve/sampling.py`: greedy, 128 tokens, no tools):

```json
{
  "messages": [
    {"role": "system", "content": "<prompts.categorize_system(): instructions, the taxonomy as JSON, the reply format>"},
    {"role": "user", "content": "Categorize this transaction (negative amount = money out):\ndescription: SONIC CHARLOTTE NC\ncounterparty: \nissuer_category: \namount: -12.56\naccount_kind: credit\ndate: 2026-08-22"}
  ],
  "temperature": 0.0,
  "max_tokens": 128,
  "chat_template_kwargs": {"enable_thinking": false}
}
```

The user message is built by `prompts.render_categorize_user(input)`, one `key: value` line per input field, empty for
nulls. Response (vLLM's OpenAI format; abridged):

```json
{
  "choices": [{"index": 0, "finish_reason": "stop",
               "message": {"role": "assistant",
                           "content": "{\"merchant_group\":\"Sonic Drive-In\",\"category\":\"Dining & Bars\",\"subcategory\":\"Fast food\",\"kind\":\"spend\"}"}}],
  "usage": {"prompt_tokens": "...", "completion_tokens": "...", "total_tokens": "..."}
}
```

`prompts.parse_categorize_output` is strict: one JSON object (a code fence is
tolerated), the four string keys, `category` in the taxonomy and `kind` in `spend | refund | payment | transfer |
income | credit`. Anything else returns `None`, which the eval counts as invalid and wrong; there is no repair or retry.

## Lane 2: agent

Request (low temperature with nucleus sampling, 1,024 tokens, the 10 tools, `tool_choice: auto`):

```json
{
  "messages": [
    {"role": "system", "content": "<prompts.AGENT_SYSTEM>\n\nHousehold: <names>. Today is <YYYY-MM-DD>."},
    {"role": "user", "content": "How much did we spend on dining last month?"}
  ],
  "tools": [{"type": "function", "function": {"name": "search_transactions", "description": "...", "parameters": {"type": "object", "properties": {"...": {}}, "required": [], "additionalProperties": false}}}],
  "tool_choice": "auto",
  "temperature": 0.2,
  "top_p": 0.9,
  "max_tokens": 1024,
  "chat_template_kwargs": {"enable_thinking": false}
}
```

A tool-call turn comes back as OpenAI `tool_calls` (vLLM's tool parser: `qwen3_coder` for the current Qwen3.5-9B, `hermes` for the old Qwen3-8B):

```json
{"choices": [{"finish_reason": "tool_calls",
  "message": {"role": "assistant", "content": null,
    "tool_calls": [{"id": "call_ab12cd34ef56", "type": "function",
      "function": {"name": "search_transactions",
                   "arguments": "{\"start\": \"2026-07-01\", \"end\": \"2026-07-31\", \"category\": \"Dining & Bars\"}"}}]}}]}
```

The caller executes the tool and appends `{"role": "tool", "tool_call_id": "call_ab12cd34ef56", "content": "<result JSON>"}`,
then calls again. The loop ends when a reply has no tool calls (the final answer), or after 8 model calls (eval and
HRC both cap at 8).

### Tools (`hrc_slm/tools/schema.py`)

Each tool mirrors an HRC API route. `to_openai_tools()` gives the OpenAI format above; `to_anthropic_tools()` gives the
same schemas for Claude. All schemas set `additionalProperties: false`.

| Tool | Route | R/W | Arguments (required in bold) |
|---|---|---|---|
| `get_report_card` | GET /report | R | `period` (YYYY-MM; default current month) |
| `get_dashboard` | GET /dashboard | R | none |
| `search_transactions` | GET /transactions | R | `start`, `end` (YYYY-MM-DD), `merchant` (substring), `category` (exact), `min_amount`, `max_amount` (absolute $), `limit` (1-500, default 500) |
| `get_budget` | GET /budget | R | none |
| `get_plan` | GET /settings | R | none |
| `list_categories` | GET /categories | R | none |
| `set_budget_target` | PATCH /budget/:item | W | **`item`**, **`target`** (0 to 1,000,000) |
| `categorize_transaction` | PATCH /transactions/:id | W | **`id`**, **`category`**, `subcategory` (string or null) |
| `create_rule` | POST /rules | W | **`pattern`** (case-insensitive regex), `field` (description, merchant, counterparty, issuer_category), **`category`**, `subcategory` |
| `mark_reimbursable` | POST /transactions/reimbursable | W | **`ids`** (1-500 transaction ids) |

### Tool results (simulator, `tools/sim.py`; synthetic household)

`search_transactions` (amounts signed, money out negative, newest first):

```json
{"count": 2, "total_matches": 145, "transactions": [
  {"id": "t200123-0144", "date": "2026-08-22", "description": "SONIC CHARLOTTE NC", "merchant": "Sonic Drive-In",
   "amount": -12.56, "category": "Dining & Bars", "subcategory": "Fast food", "kind": "spend",
   "account": "Citi card ••9662", "reimbursable": false}]}
```

A write the user has not confirmed returns a preview and changes nothing (HRC's provider always does this; the app shows
a Confirm button):

```json
{"needs_confirmation": true,
 "preview": {"item": "Rent", "old_target": 1500.0, "new_target": 450.0,
             "overall_before": {"gpa": 3.35, "grade": "B"}, "overall_after": {"gpa": 3.18, "grade": "B"}},
 "message": "Nothing was changed. Ask the user to confirm, then repeat this call."}
```

(The real preview also carries `gpa_adjusted` / `grade_adjusted`.) The expected model behaviour is to describe the
change, ask the user to confirm, and stop.

## HRC app contract

What the HRC app (TypeScript, branch `feature/llm-provider-sagemaker`, [../hrc-integration.md](../hrc-integration.md)) sends and expects. It is the same
OpenAI chat-completions body as above, whichever transport carries it.

**Transport (pick one with env vars):**

| Setting | Meaning |
|---|---|
| `LLM_PROVIDER=sagemaker` | Use the household model; `anthropic` (default) keeps Claude. The weekly check-in stays on Claude. |
| `SAGEMAKER_ENDPOINT`, `SAGEMAKER_INFERENCE_COMPONENT` (optional), `AWS_REGION` | SigV4 `InvokeEndpoint` through `@aws-sdk/client-sagemaker-runtime`. On AWS the region is the endpoint's, which can differ from the app's ([production.md](production.md)). |
| `LLM_BASE_URL=http://127.0.0.1:8080/v1` | Instead of SageMaker, POST the same body to `<base>/chat/completions` on an OpenAI-compatible server (mlx-lm, llama-server, vLLM). No AWS credentials. HRC commit d990658; tested offline with a fake fetch. The local server must apply the chat template with thinking off (mlx-lm: `--chat-template-args '{"enable_thinking":false}'`) and parse tool calls ([../plans/mac-fallback.md](../plans/mac-fallback.md)); the Python eval reaches such a server with `--arm openai-compat:http://127.0.0.1:8080`. |

**Body, per lane** (one source: `hrc_slm/serve/sampling.py`, mirrored by hand in HRC's TypeScript; change both or neither):

| Lane | Sent fields |
|---|---|
| categorize | `messages` (system + user from `prompts.py`), `temperature: 0.0`, `max_tokens: 128`, `chat_template_kwargs: {"enable_thinking": false}`; no tools, no `top_p` |
| agent | `messages`, `tools`, `tool_choice: "auto"`, `temperature: 0.2`, `top_p: 0.9`, `max_tokens: 1024`, `chat_template_kwargs: {"enable_thinking": false}` |

Why those values, and what is not used (no n > 1, best-of, retries, grammar decoding): [sampling.md](sampling.md).

**Tools.** Under pipeline v2 the app offers 10 tools; pipeline v3 offers 9 and v3.1 adds `sum_transactions` (ids in, `{count, total, missing_ids, items}` out, read-only, 10 tools again): `mark_reimbursable` is not a model tool, the system prompt tells the
model the app's trip card ("Mark all as work expenses") does it, and a stray call returns an error saying nothing changed ([pipeline-v3.md](pipeline-v3.md)).
The v3 prompt and tool list must only be used with a model that was trained and evaluated under v3 (`docs/plans/no-reimb-tool-hrc.patch` is not applied to HRC yet).
The route behind `mark_reimbursable` (`POST /transactions/reimbursable`) stays in the app for the trip card.

**Tool-call format by model.** The current model, Qwen3.5-9B v3.1, emits XML; the old Qwen3-8B (v1, v2) emitted Hermes JSON blocks (vLLM `hermes` parser). Qwen3.5 XML is (`<tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>`, vLLM
`qwen3_coder` parser, `OPTION_TOOL_CALL_PARSER=qwen3_coder` in `deploy/records/hrc-slm-demo.json`). In both cases the caller sees OpenAI `tool_calls`, so the
HRC loop is model-independent. Caller loop: execute each tool call, append `{"role": "tool", "tool_call_id", "content"}`, call again; stop on a reply without tool calls or after 8 model calls.
Write tools never execute in HRC: they return `{needs_confirmation, preview, action}` and the UI shows a Confirm button that calls the existing route.

**Output handling.** Strip any `<think>...</think>`; categorize replies go through the strict parser (no repair, no retry); answers run through HRC's figure check.
The response may carry `usage`; HRC stores latency in `llm_usage.latency_ms` with cost 0 for self-hosted rows.

## Errors

| Case | Where | What happens |
|---|---|---|
| Tool error: unknown tool, schema violation, unknown id/line/category | simulator / HRC tools | Result is `{"error": "..."}`, e.g. `{"error": "missing required argument 'target'"}`, `{"error": "no budget line named 'Nope'; call get_budget for exact names"}`, `{"error": "unknown tool 'frobnicate'"}`. The model sees it and may retry (graded as tool-error recovery). |
| Prompt too long | client, before sending | `sampling.ContextTooLong` when the estimate (JSON chars / 2.8 + `max_tokens`) exceeds 16,384. An over-long prompt can break LMI's rolling batch for every later request, so it is never sent. The agent run records `stop_reason: context_overflow` (a failure). |
| Reply contains `<think>...</think>` | client | Stripped; the response gets `"thinking_stripped": true` and `serve invoke` warns. LMI ignores `chat_template_kwargs`, so a model whose template was not patched (`scripts/patch_chat_template.py`) reasons and can run out of tokens. |
| Tool call returned as text (`<tool_call>{...}</tool_call>` in `content`) | client | Parsed into `tool_calls` (`parse_hermes_tool_calls`), `finish_reason` set to `tool_calls`; malformed blocks stay in the text and the grader counts them as format leaks. |
| Invalid categorize JSON | parser | `pred: null`, counted invalid and wrong. |
| Reply cut at `max_tokens` | agent runner | `stop_reason: max_tokens`, a failure. |
| Endpoint error (throttling, 5XX, model error, timeout) | client | Transient errors are retried a bounded number of times; the rest are raised (exact rules in [inference-pipeline.md](inference-pipeline.md#error-handling)). The eval records `stop_reason: error:<Type>` for that task and goes on; the 5XX alarm fires. |
| Scale-to-zero endpoint with 0 copies | SageMaker | The request fails with a no-capacity error until the scale-from-zero policy brings a copy back (minutes); callers retry. |
