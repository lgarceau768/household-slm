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

**Privacy:** real transactions are the household's own financial data. They stay in `data/` (gitignored), never go into the repo or a public model, and are sent to a frontier API only for the baseline run, after the HITL operator approves.

## Model

- Proposed base: **Qwen3-4B-Instruct-2507** (Apache-2.0, native tool calling, fits a 24 GB GPU in bf16 and a laptop at Q4). Stretch: a 1.7B model for categorization only, to see how small it can go.
- QLoRA (Unsloth + TRL) on a SageMaker GPU (`ml.g5.2xlarge` or a Studio space). One adapter trained on both tasks, mixed. Response-only loss.
- Hyperparameters are chosen on validation loss and dev accuracy, never on the test or golden sets (the class's HW6 discipline).

## Serving

- **Class demo**: merged fp16 model behind SageMaker (vLLM or TGI container with tool-call parsing), with an OpenAI-compatible `/v1/chat/completions` endpoint. Greedy decoding for categorization (temperature 0), and low temperature with top-p for the agent. The sampling choice is documented and measured.
- **Real deployment**: GGUF Q4_K_M served by llama.cpp `llama-server` on the HRC host. HRC gets an `LLM_PROVIDER=local|anthropic` switch so the same app can run on either. That HRC change is a separate PR in the HRC repo.

## Evaluation

Runs the same harness against every arm: base model (no LoRA), tuned model, Haiku 5.5, Sonnet 5.5, Opus 5.5. It records accuracy, latency (p50/p95) and **measured** cost (from `usage` for Claude, and from GPU-seconds × $/hr for self-hosted). Results go to `results/` as JSON with run IDs.

## Phases and checkpoints

| # | Phase | Output | HITL needed |
|---|---|---|---|
| 0 | Repo reset, plan files | this branch | review the plan, answer open questions |
| 1 | Oracle port + taxonomy sync | `hrc_slm/oracle/`, parity fixtures from TS | none |
| 2 | Synthetic data A+B | `hrc_slm/synth/`, `data/synth/` | none |
| 3 | Tool spec + mock household simulator | `hrc_slm/tools/` | none |
| 4 | Eval harness + real golden set | `hrc_slm/eval/` | approve sending real rows to Claude |
| 5 | Frontier baselines (categorization) | `results/baseline_*.json` | Anthropic creds / budget |
| 6 | Teacher trajectories C | `data/agent/` | Anthropic creds / budget |
| 7 | Training | adapter in S3 | run the SageMaker job / notebook |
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
