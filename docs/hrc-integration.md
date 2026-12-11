# HRC integration (household-report-card)

Branch `feature/llm-provider-sagemaker` in `household-report-card` (not pushed; 4 commits). It lets HRC use the household
SLM on SageMaker instead of Claude, behind one switch.

## Config (server env)

| Var | Meaning |
|---|---|
| `LLM_PROVIDER` | `anthropic` (default, behaviour unchanged) or `sagemaker` |
| `SAGEMAKER_ENDPOINT` | endpoint name (required for sagemaker) |
| `SAGEMAKER_INFERENCE_COMPONENT` | optional, for inference-component endpoints |
| `AWS_REGION` | default `us-east-1` |

Credentials: the default AWS chain (`AWS_PROFILE`, env keys, role). Only `@aws-sdk/client-sagemaker-runtime` is used,
imported lazily. Request: `InvokeEndpoint`, `application/json`, an OpenAI chat-completions body with the evaluated sampling from `hrc_slm/serve/sampling.py` (categorize greedy, `max_tokens` 128; agent `temperature` 0.2, `top_p` 0.9, `max_tokens` 1024) and thinking off (the served chat template defaults it off; `scripts/patch_chat_template.py`). The model is Qwen3-8B with thinking off; any `<think>...</think>` in a reply is stripped before use.

## What changed

- `apps/server/src/llm/provider.ts`: `LlmProvider` interface (`categorizeUnknownMerchants`, `ask`, `configured`, `label`) and
  `getProvider()`. `AnthropicProvider` delegates to the existing code. `SagemakerProvider` is new. `sync.ts` and `POST /ask`
  go through it; `/status` now reports `llm.provider`.
- Categorization (`llm/sagemaker-categorize.ts`): one call per unknown merchant (up to 40 per sync), using a port of
  `hrc_slm/prompts.py` (`llm/hrc-prompts.ts`: system text with Python-style `json.dumps` of the taxonomy, user rendering with
  float amounts like `-80.0`, strict parser, no repair, no retry). Valid spend/refund answers go to `category_map` with
  source `llm`, flagged for review. Payments/transfers/Uncategorized answers are not mapped.
- Ask (`intel/sagemaker-ask.ts`): tool-calling loop (max 8 model calls) with `AGENT_SYSTEM` (the system prompt the model was trained with, built from the household state the same way as `hrc_slm/tools` does; HRC commit 9be7732) and
  `tool_choice: auto`. The 10 tools (`llm/hrc-tool-schemas.ts`, generated from `hrc_slm/tools/schema.py`) run in
  `llm/hrc-tools.ts` against the app's DB (read tools output mirrors `hrc_slm/tools/sim.py`). Write tools execute nothing:
  they return `{needs_confirmation, preview, action}` and the answer carries `pendingActions`; the Home Ask box shows a
  Confirm button that calls the existing route (`PATCH /budget/:item`, `PATCH /transactions/:id`, `POST /rules`,
  `POST /transactions/reimbursable`). The Claude Ask keeps its existing context + tools design (it already uses tool calls).
  The weekly check-in stays on Claude.
- Usage: `llm_usage.latency_ms` (new migration); SageMaker rows have cost 0. Runs are recorded in `agent_runs`/`agent_steps`
  and the figure check still runs on answers.
- Tests: `apps/server/test/sagemaker.test.ts` with a fake runtime SDK (`test/helpers/fake-sagemaker.ts`); 302 server tests pass.

## Keep in sync with this repo

If `hrc_slm/prompts.py` or `hrc_slm/tools/schema.py` changes, update `hrc-prompts.ts` and regenerate `hrc-tool-schemas.ts`
(the command is in its header). `AGENT_SYSTEM` in `hrc-prompts.ts` includes the confirmation rule. The write-tool preview (HRC never
executes a write itself) matches the confirmation-flow tasks (about 30% of write tasks), where the model makes one write call, gets the preview, and asks the user to confirm. The remaining write tasks carry an explicit confirmation and execute immediately in the simulator, a small shift from production; the confirm-flow metric (`confirm_flow_acc`) in the agent eval measures the production behaviour.

## Operator

```bash
cd /Users/lgarceau/Code/personal/household-report-card
git checkout feature/llm-provider-sagemaker && pnpm install
# .env: LLM_PROVIDER=sagemaker  SAGEMAKER_ENDPOINT=<name>  AWS_REGION=<region>  AWS_PROFILE=<profile>
pnpm test && pnpm --filter server typecheck
pnpm dev
```
