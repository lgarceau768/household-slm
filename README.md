# Household finance small-model study (LLM class final project)

**Question:** can a small open model, LoRA-tuned on one application's own data, replace a frontier model for that application, at a fraction of the cost?

**Application:** [household-report-card](https://github.com/lgarceau768/household-report-card) (HRC), a self-hosted budget app. It uses an LLM for two jobs: categorizing transactions that no rule, merchant map or issuer category can place, and answering the household's questions ("Ask Claude").

Base model: Qwen3-8B (thinking off), LoRA-tuned with Unsloth, served on SageMaker (LMI/vLLM). Status: implementation done offline; AWS steps are in [docs/RUNBOOK.md](docs/RUNBOOK.md). Start with [docs/plan.md](docs/plan.md). Decisions are in [docs/decisions.md](docs/decisions.md) and open questions in [docs/open-questions.md](docs/open-questions.md).

The previous project (the PR review verdict model) is preserved on branch `archive/pr-review-model`.

## Layout (planned)

```
hrc_slm/
  taxonomy.py   oracle/   (Python port of HRC's deterministic categorizer)
  synth/        (synthetic transactions, labels by construction)
  tools/        (HRC tool schemas, household simulator, verifiable questions)
  teacher/      (frontier-model trajectories, spend ledger, optional cap)
  eval/         (one harness for every arm: base, tuned, Haiku, Sonnet, Opus)
  train/        (Unsloth QLoRA, CUDA only)
  serve/        (SageMaker + llama.cpp, OpenAI-compatible client)
docs/  results/  tests/  scripts/
```

AWS facts used for deployment and pricing, with sources and what is still unverified: [docs/aws-facts.md](docs/aws-facts.md).

Real household data never enters git: `data/` is ignored.
