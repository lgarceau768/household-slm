<div align="center">

<img src="docs/assets/hero.svg" alt="Small-model study: can a small tuned model replace a frontier model?" width="100%">

<br>

<img alt="Python" src="https://img.shields.io/badge/Python-uv-16181d?style=flat-square&logo=python&logoColor=white">
<img alt="Qwen3-8B" src="https://img.shields.io/badge/model-Qwen3--8B_QLoRA-16181d?style=flat-square">
<img alt="SageMaker" src="https://img.shields.io/badge/serving-SageMaker_vLLM-16181d?style=flat-square&logo=amazonaws&logoColor=white">
<img alt="Baselines" src="https://img.shields.io/badge/baselines-Haiku_·_Sonnet_·_Opus_5.5-16181d?style=flat-square">
<img alt="Status" src="https://img.shields.io/badge/status-2026--12--12-d4a84b?style=flat-square">

</div>

---

# 🏠 Household finance small-model study (LLM class final project)

> **The HRC app on AWS needs the model endpoint turned on for categorize/Ask to work:** `uv run hrc-demo up` (about $1.52/h), and `uv run hrc-demo down` after.

**Question:** can a small open model, LoRA-tuned on one application's own data, replace a frontier model for that
application, at a fraction of the cost?

<table>
<tr>
<td width="33%" valign="top">

### 🎯 The application
**Application:** [household-report-card](https://github.com/lgarceau768/household-report-card) (HRC), a self-hosted
budget app. It uses an LLM for two jobs: categorizing transactions that no rule, merchant map or issuer category can
place, and answering the household's questions with the app's tools ("Ask").

</td>
<td width="33%" valign="top">

### 🧠 The model
**Model:** Qwen3-8B with thinking off, QLoRA-tuned with Unsloth on a SageMaker training job (one adapter for both jobs),
served on a SageMaker real-time endpoint (LMI + vLLM, hermes tool calls, 16k context), compared on the same items with
Claude Haiku 5.5, Sonnet 5.5 and Opus 5.5 on Bedrock.

</td>
<td width="33%" valign="top">

### 🔒 The data
Real household data never enters git: only aggregate metrics for the real set are published. The demo uses a synthetic household.

</td>
</tr>
</table>

## 📊 Results at a glance

Tuned v2 (`hrc-slm-qwen3-8b-v2e`) against the best frontier arm. It misses all three bars.

| Test set | Best frontier arm | Tuned v2 |
|---|---|---|
| Synthetic, 8,000 rows | Haiku 95.5% | 92.4% |
| Real, 1,237 rows | Sonnet + JSON 97.0% | 90.2% |
| Agent test | Sonnet 95.0% | 86.3% |
| Agent held-out | Sonnet 93.0% | 79.3% |

## 🚦 Status (2026-12-12)

v1 missed every bar, so v2 was trained once with data and agent fixes (`hrc-slm-qwen3-8b-v2e`). v2 is the reported
Qwen3-8B result: it improves on v1 everywhere except the agent test set (unchanged) but still misses all three bars.

| | Best frontier arm | Tuned v1 | Tuned v2 (95% CI) |
|---|---|---|---|
| Synthetic, 8,000 rows | Haiku 95.5% | 90.4% | 92.4% (88.0 to 95.9), -3.1 vs Haiku: miss by 0.1 |
| Real, 1,237 rows | Sonnet + JSON 97.0% | 88.5% | 90.2% (83.8 to 95.1), -6.8: miss |
| Agent test / held-out | Sonnet 95.0% / 93.0% | 86.3% / 74.0% | 86.3% / 79.3%, 4 critical failures: miss |

Qwen3.5-9B (LoRA) and an untuned Qwen4-35B-A3B are the next candidates.

## 📚 Documentation

| Start here | |
|---|---|
| [docs/tech/](docs/tech/README.md) | Technical documentation: architecture, data, model, evaluation, API, deployment, inference pipeline and sampling, costs |
| [docs/RUNBOOK.md](docs/RUNBOOK.md) | Operator commands in order, from synthetic data to teardown |
| [docs/plan.md](docs/plan.md) | Hypothesis, bars and phases |
| [docs/progress.md](docs/progress.md) | What has run, with measured results and the bar table |
| [docs/decisions.md](docs/decisions.md), [docs/decision-log.md](docs/decision-log.md) | The operator's decisions (their words) and Claude's decisions |
| [docs/presentation-notes.md](docs/presentation-notes.md) | Slide-safe claims and wording rules |

## Technical documentation (rubric III)

| Rubric item | Where |
|---|---|
| Model | [docs/tech/model.md](docs/tech/model.md), data in [docs/tech/data.md](docs/tech/data.md) |
| Inference pipeline | [docs/tech/inference-pipeline.md](docs/tech/inference-pipeline.md), [docs/tech/pipeline-v3.md](docs/tech/pipeline-v3.md) (v3 rules, grader v3, probes v3) |
| API | [docs/tech/api.md](docs/tech/api.md) (OpenAI chat-completions body, tool calling, the HRC app contract, `LLM_BASE_URL`) |
| Deployment process | [docs/tech/production.md](docs/tech/production.md) (CloudFront, ALB, Fargate, EFS, SageMaker in any North-American region), [docs/tech/deployment.md](docs/tech/deployment.md), [infra/README.md](infra/README.md) |
| Sampling method | [docs/tech/sampling.md](docs/tech/sampling.md) (per lane, with the reasons) |
| Evaluation and cost | [docs/tech/evaluation.md](docs/tech/evaluation.md), [docs/tech/costs.md](docs/tech/costs.md) |

Index with the architecture diagram: [docs/tech/README.md](docs/tech/README.md). Results for the v3 models and MiniCPM5 are marked `{{PLACEHOLDER}}` until they are measured.

## ⚡ Quick start (offline)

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

<details>
<summary><b>🗺️ Layout</b></summary>

<br>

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

</details>

## 🔐 Privacy

Real household data never enters git: `data/`, `outputs/` and `results/private/` are ignored, and only aggregate
metrics for the real set are published. The demo uses a synthetic household.

The previous project (the PR review verdict model) is preserved on branch `archive/pr-review-model`.
