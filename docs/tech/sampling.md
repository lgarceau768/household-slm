# Sampling method (summary)

The full request path and the measurements behind these settings are in [inference-pipeline.md](inference-pipeline.md).
The values live in one place, `hrc_slm/serve/sampling.py`, used by the SageMaker client and the eval arm (`serve/arm.py`).

| Lane | temperature | top_p | max_tokens | Why |
|---|---|---|---|---|
| Categorize | 0.0 (greedy) | not sent | 128 | The answer is one small JSON object. The same descriptor must always map to the same category (reproducible evals, a stable ledger), so there is nothing to gain from diversity. 128 tokens fit the JSON with room; a longer reply is rambling and is cut and counted as a parse failure. |
| Agent | 0.2 | 0.9 | 1,024 | Tool-call arguments must stay precise (low temperature), but a little nucleus sampling avoids greedy repetition loops over multi-step tool use and keeps answers from reading like a template. 1,024 tokens hold a tool call plus a short answer. |

Where the sampling travels: the Python client and eval arm send it as OpenAI body fields (`Sampling.request_fields()`), and HRC mirrors it by hand in TypeScript for both SigV4 and `LLM_BASE_URL` transports ([api.md](api.md#hrc-app-contract)). The values did not change for Qwen3.5-9B or the v3 runs, so every arm since v1 compares like for like. Agent runs are not bit-reproducible, which is why agent results carry household-resampled intervals.

Common to both:

- **Thinking off**: `chat_template_kwargs: {"enable_thinking": false}` in every request, matching training
  ([model.md](model.md)); because LMI drops that field, the served template itself is patched to default to thinking
  off. Any think block that still appears is stripped and flagged.
- **Context**: 16,384 tokens (vLLM `max_model_len`); the client refuses prompts estimated above it.
- **No constrained decoding** for the tuned model: it gets the prompt alone. Only the optional "+JSON" Claude baselines use
  structured outputs.
- **No retries on bad output**: an invalid categorize reply is scored invalid; an agent run that hits `max_tokens` or 8
  steps fails.
- Claude arms on Bedrock do not take these settings: Sonnet and Opus 5.5 reject `temperature`, so every Claude arm runs
  with the provider default sampling, `effort: low`, and `max_tokens` 512 (categorize) / 2,048 (agent turn)
  (`eval/arms.py`). The `openai-compat` arm (a local vLLM or llama-server) uses the same temperatures, with 256 categorize tokens.
