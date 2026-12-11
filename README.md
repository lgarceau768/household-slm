# Household finance small-model study (LLM class final project)

**Question:** can a small open model, LoRA-tuned on one application's own data, replace a frontier model for that
application, at a fraction of the cost?

**Application:** [household-report-card](https://github.com/lgarceau768/household-report-card) (HRC), a self-hosted
budget app. It uses an LLM for two jobs: categorizing transactions that no rule, merchant map or issuer category can
place, and answering the household's questions with the app's tools ("Ask").

**Model:** Qwen3-8B with thinking off, QLoRA-tuned with Unsloth on a SageMaker training job (one adapter for both jobs),
served on a SageMaker real-time endpoint (LMI + vLLM, hermes tool calls, 16k context), compared on the same items with
Claude Haiku 5.5, Sonnet 5.5 and Opus 5.5 on Bedrock.

## Status (2026-12-11)

v1 missed every bar: real-data categorization 88.5% vs Sonnet + JSON 97.0%; synthetic 90.4% vs Haiku 95.5%; agent
task_success 86.3% vs Sonnet 95.0% on the test set and 74.0% vs 93.0% held-out, with 4 critical safety failures. v2
(data and agent fixes) is training (`hrc-slm-qwen3-8b-v2`); its evaluation follows, and its numbers are the reported
result: synthetic {{V2_SYNTH}}, real {{V2_GOLDEN}}, agent {{V2_AGENT_TEST}} / {{V2_AGENT_HELDOUT}}.

## Documentation

| Start here | |
|---|---|
| [docs/tech/](docs/tech/README.md) | Technical documentation: architecture, data, model, evaluation, API, deployment, inference pipeline and sampling, costs |
| [docs/RUNBOOK.md](docs/RUNBOOK.md) | Operator commands in order, from synthetic data to teardown |
| [docs/plan.md](docs/plan.md) | Hypothesis, bars and phases |
| [docs/progress.md](docs/progress.md) | What has run, with measured results and the bar table |
| [docs/decisions.md](docs/decisions.md), [docs/decision-log.md](docs/decision-log.md) | The operator's decisions (their words) and Claude's decisions |
| [docs/presentation-notes.md](docs/presentation-notes.md) | Slide-safe claims and wording rules |

## Quick start (offline)

```bash
uv sync
uv run pytest                       # offline: sockets are disabled
uv run ruff check .
uv run python -m hrc_slm.synth build --n 80000 --seed 7 --out data/synth/
uv run python -m hrc_slm.tools tasks --n 400 --split test --out data/agent/tasks_test.jsonl
uv run final-llm status --offline   # project board
```

Paid steps (Bedrock teacher and baselines, SageMaker training, deploy, eval, teardown) are in the runbook and need the
`aws` dependency group (`uv run --group aws ...`) and an AWS profile.

## Layout

```
hrc_slm/
  taxonomy.py  prompts.py  pricing.py  cost.py  spend.py
  oracle/   Python port of HRC's deterministic categorizer
  synth/    synthetic transactions, labels by construction, split by brand
  tools/    tool schemas, household generator and simulator, agent tasks with computed answers
  teacher/  Claude trajectories on Bedrock, kept only when graded correct
  train/    SFT builder, Unsloth QLoRA trainer, SageMaker training job
  serve/    SageMaker deploy/teardown, chat client, sampling settings
  eval/     one harness for every arm, agent runner and grader, statistics
  board/    final-llm roadmap CLI
configs/  infra/ (Terraform)  deploy/ (IAM docs, deploy records)  scripts/  tests/  docs/
```

## Privacy

Real household data never enters git: `data/`, `outputs/` and `results/private/` are ignored, and only aggregate
metrics for the real set are published. The demo uses a synthetic household.

The previous project (the PR review verdict model) is preserved on branch `archive/pr-review-model`.
