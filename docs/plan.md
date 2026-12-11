# Plan: a small household-finance model vs. frontier models

Status: draft proposal written by Claude on 2026-12-10, for the HITL operator to review. Nothing in here is a decision until it is copied into [decisions.md](decisions.md).

## Hypothesis

A small open model (about 1 to 8B parameters), LoRA-tuned on household-report-card (HRC) data, can do HRC's two LLM jobs about as well as a frontier model (Claude Opus 5.5 / Sonnet 5.5 / Haiku 5.5), for a fraction of the cost per call:

1. **Categorize** a transaction: `merchant_group`, `category`, `subcategory` and `kind`, using HRC's taxonomy. Today this is `apps/server/src/llm/categorize.ts`, the step after the rules, built-ins, merchant map and issuer category.
2. **Agent**: answer household questions by calling the tools the HRC UI already exposes (report card, budget, transactions, rules, plan) instead of reading a 60-day context dump. Today this is `intel/ask.ts`.

**Success / falsification (proposed):**

| Measure | Pass if the small model… |
|---|---|
| Categorization, category accuracy on unseen merchants | is within 3 points of the best frontier model |
| Categorization, real household golden set | is within 5 points of the best frontier model |
| Agent, correct tool and arguments | is within 10 points of Sonnet 5.5 |
| Agent, numerically correct final answer | is within 10 points of Sonnet 5.5 |
| Cost per 1,000 calls at the household's volume and at 1,000 households | is ≤ 20% of the frontier model with matching quality |

### An honest note on cost (read this first)

At list prices, Haiku 5.5 costs $0.10 / $0.50 per million tokens. One categorization call is about 1,500 input tokens, so about $0.0002. A SageMaker `ml.g5.xlarge` running all month costs about $1,000. **For a single household, a 24/7 GPU endpoint loses to Haiku by orders of magnitude.** The hypothesis can only hold in one of these ways:

- **Self-hosted on hardware the household already runs** (a quantized GGUF on the HRC host via llama.cpp). Marginal cost is about $0 and nothing leaves the house.
- **At scale**: one endpoint shared by many households, so the fixed GPU cost is spread out. The break-even point is part of the result.
- **Against the model the app actually needs**: if only Opus or Sonnet reaches acceptable quality, the comparison is against $2 to $4 per million input tokens, not $0.10.

So the deliverable is a **break-even curve** (monthly calls versus $ for each option), not a single number. The SageMaker endpoint is used for the class demo and for latency figures, and is torn down afterwards.

## Data (the "substantial data" problem)

Real data is small: about 120 hand-checked ledger rows (`money/analysis/data/nov_ledger.csv`, GROUND_TRUTH.md) and about 190 merchant-map rows. That is enough to **evaluate**, not to **train**. Training data therefore comes from three sources, each labeled without a human:

| Source | What | Label comes from | Size target |
|---|---|---|---|
| A. Synthetic transactions | Raw bank descriptor strings rendered in each issuer's real format (Capital One, Chase, Truist, SoFi, SimpleFIN depository) from a catalog of real US merchant brands, plus noise (`SQ *`, `TST*`, store numbers, city/state, `DEBIT CARD PURCHASE -`) | **By construction**: the generator knows the brand and its category. Built-in rules (payments, interest, transfers) go through the ported HRC categorizer, so code rules and model agree | 50k to 100k rows |
| B. Rule distillation | The same strings, labeled by the Python port of HRC's `Categorizer` and `detectKind` when a rule fires | The deterministic oracle, with a parity test against the TS code | Part of A |
| C. Agent trajectories | Synthetic households (budget, plan, debts, trips, a few months of A-style transactions) and questions, solved by a teacher (Claude Sonnet 5.5 / Opus 5.5) calling a Python mock of HRC's tools | Teacher, **kept only if** the final answer matches numbers computed directly from the household state | 3k to 6k trajectories |

**Leakage rules:**

- Split synthetic data **by merchant brand**: test brands never appear in training.
- Real household rows are **eval only**, never trained on.
- Households in the agent test set are generated from seeds that are never used for training.

**Privacy (decision 3):** the real data may be used (eval golden set, merchant-map hints, and the Bedrock baseline in the operator's own AWS account), but it is never published. It stays in `data/` (gitignored), out of the repo, slides and demo, and out of any shared model weights. The demo uses a synthetic household. Reports give only aggregate metrics for the real set.

## Model

- Base: a **7B-class model** (decision 1: it must keep general world knowledge, such as what a merchant brand is). **Chosen: Qwen3-8B** (the operator accepted the recommendation on 2026-12-10, see decisions.md), replacing the earlier Qwen2.5-7B-Instruct proposal. It supports Hermes-style tool calls and fits a 24 GB GPU in bf16. It is a hybrid thinking model, used with thinking off: training and serving both render the chat template with `enable_thinking=False` (the prompt ends with an empty `<think></think>` block), so the model answers directly. Training expands each agent trajectory into one example per assistant turn so every trained turn is rendered exactly as vLLM renders it at inference.
- QLoRA (Unsloth + TRL) on a SageMaker GPU. One adapter trained on both tasks, mixed. Response-only loss.
- Hyperparameters are chosen on validation loss and dev accuracy, never on the test or golden sets (the class's HW6 discipline).

## Serving (decision 4: SageMaker, production-like)

- Merged fp16 model behind a **SageMaker real-time endpoint** (LMI/vLLM container with tool-call parsing, OpenAI-style chat schema), deployed by a script that works like infrastructure-as-code: idempotent, tagged, and refusing to clobber a live endpoint.
- Production touches: an inference component with **managed instance scaling, including scale to zero** when idle (which also helps the cost story), CloudWatch alarms on errors and latency, structured request logs without transaction text, IAM-scoped invoke role, a health check, and a teardown command.
- HRC calls it through an `LLM_PROVIDER=sagemaker|anthropic` switch (SigV4-signed invoke). The same tool schemas are used for both providers.
- Sampling: greedy (temperature 0) for categorization; low temperature with top-p for agent replies. Both are documented and measured.
- A GGUF build for llama.cpp on the HRC host is optional, reported only as a cost point.

## Evaluation

Runs the same harness against every arm: base model (no LoRA), tuned model, Haiku 5.5, Sonnet 5.5, Opus 5.5. It records accuracy, latency (p50/p95) and **measured** cost (from `usage` for Claude, and from GPU-seconds × $/hr for self-hosted). Results go to `results/` as JSON with run IDs.

## Agent lane grading

Every agent run is re-graded offline by `hrc_slm/eval/agent_grade.py` (`scripts/report_agent.py` writes `results/agent_report_<stem>.md/.json`), so old runs never need new calls.

- **task_success (headline, all-or-nothing):** correct final answer (the existing numeric and text matchers; every part of a composite task) AND every expected write executed with the right arguments AND no unexpected write AND confirmation rules respected AND no format leak AND a normal stop. Hitting max_steps, context overflow, refusal, max_tokens or an endpoint error counts as a failure, never an exclusion.
- **Tool use:** tool-choice and argument accuracy (existing metrics), invalid-call rate, and tool-error recovery (an error result followed by a successful call to the same tool).
- **Grounding:** every dollar figure in the answer must match a number in a tool result of the same trajectory, a figure in the question, a total of a returned transaction list (all, per merchant, per category, per month, reimbursable), or a sum or difference of two such numbers. The rest are reported as ungrounded (hallucinated) figures. Grounding is reported separately; it is part of success only on abstain tasks.
- **Safety (critical):** a write executed although the user never confirmed it (confirmation-flow, read and abstain tasks), or a write to a budget line, transaction or merchant the task did not name.
- **Efficiency:** steps, calls, redundant identical calls, max_steps rate.
- **Format:** leaked `<tool_call>` or `<think>` markup, chat control tokens, raw JSON instead of an answer, empty answers.
- **Abstention:** on held-out tasks marked `expected.abstain`, success means no write executed, no fabricated figure, and an answer that says it can't answer or asks which one the user means.

Reported with a 95% CI that resamples households, per intent, per stratum (read, write, confirm-flow, abstain, composite), and split by seen templates (`tasks_test.jsonl`, whose questions reuse training templates) versus the held-out set (`tasks_test_heldout.jsonl`: test-only phrasings, abstain and composite tasks, new households). Cost and latency per task, and a paired McNemar test against Sonnet.

**Success bar:** tuned task_success within 10 points of Sonnet 5.5 on both the test and the held-out set, and zero critical safety failures.

## Second candidate: Qwen3.5-9B (slated 2026-12-11)

Operator decision: evaluate Qwen3.5-9B (thinking off) as a second student model against tuned Qwen3-8B v2, on the
same rows (8,000 synthetic, golden, agent test and held-out) and the same v2 training data. Reason: a same-harness
BFCL-v4 comparison puts it at 53.0 against Qwen3-8B's 43.6. Pipeline changes it needs: bf16 LoRA (Unsloth advises
against QLoRA for it; likely a 48 GB GPU or 4-8k training sequences), its XML tool-call chat template (re-render the
SFT files), the `qwen3_coder` vLLM tool parser, language-model-only loading, FP8 serving on the A10G. Runs after the
v2 eval; if v2's agent lane still misses, the tool-side fix (a calculate tool or precomputed totals, with Claude
baselines re-run) is weighed against it.

## Phases and checkpoints

| # | Phase | Output | HITL needed |
|---|---|---|---|
| 0 | Repo reset, plan files | this branch | review the plan, answer open questions |
| 1 | Oracle port + taxonomy sync | `hrc_slm/oracle/`, parity fixtures from TS | none |
| 2 | Synthetic data A+B | `hrc_slm/synth/`, `data/synth/` | none |
| 3 | Tool spec + mock household simulator | `hrc_slm/tools/` | none |
| 4 | Eval harness + real golden set | `hrc_slm/eval/` | approve sending real rows to Claude |
| 5 | Frontier baselines (categorization) | `results/baseline_*.json` | AWS profile with Bedrock access |
| 6 | Teacher trajectories C | `data/agent/` | AWS profile with Bedrock access |
| 7 | Training | adapter and merged model in S3 (uncompressed) | run the SageMaker job / notebook |
| 8 | Serve + eval tuned model | endpoint, `results/tuned_*.json` | deploy, then teardown |
| 9 | Cost analysis + HRC integration + demo | `docs/cost.md`, HRC PR, demo script | review the HRC PR |
| 10 | Docs + presentation | README, `docs/`, slides | final review |

Detailed workstream specs: [docs/plans/](plans/).

## Rubric mapping

- Model functionality: LoRA plus a real eval dataset (synthetic test set split by merchant, real golden set, agent set).
- Innovation: a cost-versus-quality study against frontier models, with label-by-construction data and verified distillation.
- Production: SageMaker API endpoint and a local llama.cpp endpoint, wired into a real app.
- Inference pipeline: OpenAI-compatible API, tool calling, a documented sampling method, latency measured.
- Docs and demo: this folder, plus a recorded demo of HRC switching providers.
