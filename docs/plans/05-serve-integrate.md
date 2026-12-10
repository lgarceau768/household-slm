# Workstreams 8 and 9: serving, HRC integration, cost

## Serving
- `hrc_slm/serve/sagemaker.py`: deploy / teardown (like the class's HW7/HW9 tooling) using the LMI/vLLM container (tag in `docs/aws-facts.md`) with `OPTION_ENABLE_AUTO_TOOL_CHOICE=true` and `OPTION_TOOL_CALL_PARSER=hermes` (the reasoning-parser variables stay unset). Requests carry `chat_template_kwargs: {"enable_thinking": false}`, the same setting training uses. Refuse to replace a live endpoint. Region resolution: argument, then session, then us-east-1.
- `hrc_slm/serve/client.py`: an OpenAI-compatible client that works for SageMaker (SigV4 invoke) and llama-server (HTTP).
- `deploy/llamacpp/`: docker-compose service for llama-server with the GGUF, for the HRC host.

## HRC integration (separate PR in household-report-card)
- `LLM_PROVIDER=anthropic|sagemaker`, plus `SAGEMAKER_ENDPOINT` / region. `llm/categorize.ts` and `intel/ask.ts` get a provider interface. The local provider uses an OpenAI-compatible chat API with the same tool schemas. Cost is logged as $0 marginal, with GPU time noted.
- Ask moves from a context dump to tool calls for both providers, so the comparison is fair.

## Cost analysis (`docs/cost.md`, `scripts/cost_curve.py`)
- Inputs: measured tokens per call per task, measured latency/throughput of the endpoint, list prices, instance $/hr, training $ (GPU hours) amortized over 12 months.
- Outputs: a break-even chart of monthly call volume vs. $/month for Haiku / Sonnet / Opus / SageMaker / local, plus a quality-versus-cost scatter.
