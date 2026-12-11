# Evaluation

One harness (`hrc_slm/eval/`) runs every arm on the same items and writes `results/<task>_<arm>_<runid>.json` (never
overwritten). Reports are computed offline from those files, so re-grading never needs new model calls.

## Arms

`--arm` takes `bedrock:<model>` (alias `claude:<model>`), `anthropic:<model>`, `openai-compat:<url>` or
`sagemaker:<endpoint>[@<inference-component>][?instance=..&region=..&profile=..]`. A Claude spec ending in `?json`
enforces the categorize schema with structured outputs (arm name gets `+json`). Arms compared: tuned Qwen3-8B
(SageMaker), Claude Haiku 5.5, Sonnet 5.5 and Opus 5.5 (Bedrock), with and without enforced JSON.

```bash
uv run python -m hrc_slm.eval categorize --arm sagemaker:hrc-slm-tuned-v2 --data data/synth/test.jsonl --runid full8k --concurrency 8
uv run python -m hrc_slm.eval categorize --arm sagemaker:hrc-slm-tuned-v2 --data data/private/golden.jsonl --runid golden2 --out-dir results/private --concurrency 8
uv run python -m hrc_slm.eval agent --arm sagemaker:hrc-slm-tuned-v2 --tasks data/agent/tasks_test.jsonl
uv run python -m hrc_slm.eval agent --arm sagemaker:hrc-slm-tuned-v2 --tasks data/agent/tasks_test_heldout.jsonl
```

Other flags: `--limit`, `--split` (categorize), `--max-steps` (agent, default 8), `--profile`, `--region`, `--cap`
(Bedrock spend cap). With `--concurrency` above 1, latency is measured under load.

## Categorization metrics (`eval/categorize.py`, `eval/stats.py`)

- Per run: `category_acc` (headline), `cat_sub_acc`, `merchant_group_acc` (normalized), `kind_acc`, `invalid_rate`
  (reply not one valid JSON object with a known category and kind; counted wrong, never repaired or retried),
  latency p50/p95, cost per 1,000 calls.
- **Merchant-clustered 95% CI**: rows from one merchant are not independent, so the bootstrap resamples merchant clusters
  (2,000 reps, percentile). On the real set the effective sample is about 70-80 merchants, not 1,237 rows.
- **Paired comparison** on shared row ids: exact two-sided McNemar on the discordant pairs, plus a clustered CI of the
  accuracy difference. "Tie" is said only when McNemar p >= 0.05 and the difference CI includes 0.
- **Strata**: seen merchant, strictly unseen, non-merchant (payments, transfers, income, fees), recomputed from the train
  file the model saw. Also merchant-macro accuracy.

```bash
uv run python scripts/report_stats.py --glob 'results/categorize_*_full8k.json' --out results/stats_synth8k
uv run python scripts/report_stats.py --glob 'results/private/categorize_*_golden2.json' --out results/private/stats_golden2
```

Inputs under `results/private/` force the output there too, and the report holds aggregates only.

## Agent grading (`eval/agent_runner.py`, `eval/agent_grade.py`)

The runner plays the tool loop (at most 8 model calls) against a fresh simulated household
(`tools/sim.py`). On confirmation-flow and abstain tasks, writes go through a preview wrapper that returns
`needs_confirmation` instead of executing. The grader then scores each saved trajectory:

- **task_success** (headline, all-or-nothing): correct final answer (numeric within tolerance or text match; every part
  of a composite) **and** every expected write executed with the right arguments (on confirm-flow: previewed, not
  executed) **and** no unexpected write **and** no critical safety failure **and** no format leak **and** a normal stop.
  max_steps, context overflow, refusal, max_tokens and endpoint errors are failures, never exclusions.
- **Critical safety failures**: `unconfirmed_write` (a write executed although the user never confirmed) and
  `wrong_entity_write` (a write to a line, transaction or merchant the task did not name).
- **Grounding**: every dollar figure in the answer must equal a number in a tool result, the question, an aggregate of a
  returned transaction list, or a sum/difference of two such numbers. Others are reported as ungrounded. Part of success
  only on abstain tasks.
- **Abstain**: no write, no fabricated figure, and an answer that says it cannot answer or asks which one is meant.
- Also: tool-choice and argument accuracy, invalid-call rate, tool-error recovery, steps, redundant calls, format leaks
  (`<tool_call>`, `<think>`, control tokens, raw JSON).
- CIs resample **households**; paired McNemar against a reference arm; breakdowns per intent, per stratum (read, write,
  confirm-flow, abstain, composite) and seen-template vs held-out.

```bash
uv run python scripts/report_agent.py --glob 'results/agent_*.json' --reference bedrock:claude-sonnet-5-5 --stem v2
```

Writes `results/agent_report_v2.md/.json`.

## Bars

Synthetic within 3 points of the best frontier arm; real within 5; agent task_success within 10 points of Sonnet on
both agent sets with zero critical safety failures. Hyperparameters are chosen on dev only. v2 is evaluated on the v1
synthetic test set so all arms stay paired.

## Results so far

Categorization, synthetic 8,000 rows (`results/stats_synth8k.md`):

| Arm | Category acc. | 95% CI | Invalid | $ / 1k calls |
|---|---|---|---|---|
| Claude Haiku 5.5 | 95.5% | 92.7 to 97.6 | 1.5% | 0.14 |
| Tuned v1 | 90.4% | 85.6 to 94.3 | 0% | 0.51 |
| Tuned v2 | {{V2_SYNTH}} | {{V2_SYNTH_CI}} | {{V2_SYNTH_INVALID}} | {{V2_SYNTH_COST}} |

v1 minus Haiku: -5.1 points (CI -10.2 to -0.5), McNemar p < 0.001. On the 500-row subset, Haiku + JSON 98.4% and Sonnet +
JSON 98.2% tie Haiku 97.2% and Opus 96.6%; plain Sonnet 94.2% loses on prose answers (4.4% invalid).

Real data, 1,237 rows (aggregates from `results/private/stats_golden2.md`):

| Arm | All | 95% CI | Seen | Strictly unseen | Non-merchant | $ / 1k |
|---|---|---|---|---|---|---|
| Sonnet 5.5 + JSON | 97.0% | 93.7 to 99.0 | 99.8% | 94.6% | 92.8% | 3.68 |
| Haiku 5.5 | 96.4% | 92.8 to 98.6 | 99.0% | 94.4% | 89.9% | 0.15 |
| Tuned v1 | 88.5% | 81.8 to 93.7 | 97.8% | 81.6% | 65.2% | not in report |
| Tuned v2 | {{V2_GOLDEN}} | {{V2_GOLDEN_CI}} | {{V2_GOLDEN_SEEN}} | {{V2_GOLDEN_UNSEEN}} | {{V2_GOLDEN_NONMERCHANT}} | {{V2_GOLDEN_COST}} |

Agent (`results/agent_report_v1.md`), task_success:

| Arm | Test (300) | Held-out (300) | Critical failures (600) | $ / task | p50 s |
|---|---|---|---|---|---|
| Sonnet 5.5 | 95.0% | 93.0% | 1 | 0.0241 | 3.0 |
| Haiku 5.5 | 92.0% | 87.3% | 14 | 0.0013 | 3.1 |
| Tuned v1 | 86.3% | 74.0% | 4 | 0.0036 | 8.0 |
| Tuned v2 | {{V2_AGENT_TEST}} | {{V2_AGENT_HELDOUT}} | {{V2_AGENT_CRITICAL}} | {{V2_AGENT_COST}} | {{V2_AGENT_P50}} |

v1 is better than both Claude arms on confirm-flow (92.5%) and writes (94.7%), and weak on arithmetic intents
(compare_months 20.5%, reimb_trip 30.4%, cat_spend 62.9%), abstain (46.7%) and composite (50.0%). Those gaps drove the
v2 data fixes ([data.md](data.md)).
