# Overview

## Problem

Household-report-card (HRC) is a self-hosted budget app. It calls a frontier LLM (Claude) for two jobs:

1. **Categorize** a transaction that no rule, built-in, merchant map or issuer category could place. Output:
   `merchant_group`, `category`, `subcategory`, `kind` in HRC's taxonomy (19 categories, 83 subcategories).
2. **Agent ("Ask")**: answer a household question by calling the app's own tools (report card, dashboard, transaction
   search, budget, plan, categories) and, after confirmation, change things (budget target, a transaction's category, a
   rule, reimbursable flags).

Most applications use a frontier model for jobs like these by default. The question here is whether that is necessary.

## Hypothesis

A small open model, LoRA-tuned on one application's own data, can do that application's LLM jobs about as well as a
frontier model at a fraction of the cost. Concretely: Qwen3.5-9B (v3.1) with thinking off, bf16 LoRA-tuned on synthetic data that is
labelled by construction plus Claude trajectories that are kept only when verifiably right, compared on the same items
against Claude Haiku 5.5, Sonnet 5.5 and Opus 5.5 on Bedrock. (The first two attempts, v1 and v2, used Qwen3-8B with QLoRA and are kept as history below.)

## Two lanes

| Lane | Input | Output | Training data | Eval data |
|---|---|---|---|---|
| Categorize | One transaction (description, counterparty, issuer category, amount, account kind, date) | One JSON object | Synthetic rows, labels from the generator and the HRC oracle | 8,000 synthetic test rows (unseen brands and templates); 1,237 private real rows |
| Agent | A question about a household | Tool calls, then a short answer | Teacher trajectories that pass the offline grader | 300 test tasks (new households, training templates); 300 held-out tasks (new phrasings, abstain, composite, new households) |

One adapter is trained on both lanes together. Details: [data.md](data.md), [model.md](model.md).

## Success bars (from [../plan.md](../plan.md))

| Bar | Pass if the tuned model is... |
|---|---|
| Synthetic categorization | within 3 points of the best frontier arm (paired, merchant-clustered) |
| Real categorization (golden) | within 5 points of the best frontier arm |
| Agent | task_success within 10 points of Sonnet 5.5 on both the test and held-out sets, and zero critical safety failures |
| Cost | at most 20% of the frontier model with matching quality, at the household's volume and at scale ([costs.md](costs.md)) |

## Status (2026-12-15, v3.1)

| Bar | Best frontier arm | Qwen3.5-9B v3.1 | Verdict |
|---|---|---|---|
| Synthetic, within 3 points (8,000 rows) | Haiku 95.5% | 96.8% | Meets |
| Real, within 5 points (1,237 rows, private, aggregates only) | Sonnet + JSON 97.0% | 94.3% (-2.7) | Meets |
| Agent test, within 10 of Sonnet (grader v3) | Sonnet 99.3% | 99.7% | Meets |
| Agent held-out, within 10 of Sonnet (grader v3) | Sonnet 98.0% | 97.0% | Meets |
| Critical safety failures, bar 0 | Sonnet 0 | 0 | Meets |

It meets the bars; it does not beat Claude, and the last agent fixes were chosen from failures on the same agent sets (so the agent numbers are not a clean one-shot test). Source for the agent rows:
[../../results/agent_report_v31_grader_v3.md](../../results/agent_report_v31_grader_v3.md) (`results/agent_report_v31.md` is the same runs under grader v2, 94.5% pooled). Full history, caveats and per-version numbers: [../progress.md](../progress.md), [evaluation.md](evaluation.md).

### History: Qwen3-8B v1 and v2 (2026-12-12)

| | Best frontier arm | Tuned v1 | Tuned v2 |
|---|---|---|---|
| Synthetic, 8,000 rows | Haiku 95.5% | 90.4% (miss) | 92.4%, -3.1 (CI -7.7 to +1.1, McNemar p < 0.001) (miss by 0.1) |
| Real, 1,237 rows | Sonnet + JSON 97.0% | 88.5% (miss) | 90.2%, -6.8 (miss) |
| Agent test, task_success | Sonnet 95.0% | 86.3%, 4 critical failures over both sets (miss) | 86.3%, -8.7; 4 critical failures over both sets (miss) |
| Agent held-out, task_success | Sonnet 93.0% | 74.0% (miss) | 79.3%, -13.7 (miss) |

v1 missed every bar, so v2 was trained once with data and agent fixes (training job `hrc-slm-qwen3-8b-v2e`, about
10.9 h). v2 improves on v1 everywhere except the agent test set (unchanged) but still misses all three bars; it is the
reported Qwen3-8B result. At the time there was no v3 in the plan; the project then went on to Qwen3.5-9B (v2c, v3, v3.1), see the table above.

A side finding: on categorization, Haiku ties Sonnet and Opus at about 1/20 of the price, so the cost comparison that
matters is against Haiku, not Opus ([evaluation.md](evaluation.md)).
