<div align="center">

<img src="docs/assets/hero.svg" alt="Small-model study: can a small tuned model replace a frontier model?" width="100%">

<br>

<img alt="Python" src="https://img.shields.io/badge/Python-uv-16181d?style=flat-square&logo=python&logoColor=white">
<img alt="Qwen3.5-9B" src="https://img.shields.io/badge/model-Qwen3.5--9B_LoRA_v3.1-16181d?style=flat-square">
<img alt="SageMaker" src="https://img.shields.io/badge/serving-SageMaker_LMI_·_vLLM-16181d?style=flat-square&logo=amazonaws&logoColor=white">
<img alt="App on AWS" src="https://img.shields.io/badge/app-ECS_Fargate_·_CloudFront-16181d?style=flat-square&logo=amazonaws&logoColor=white">
<img alt="Baselines" src="https://img.shields.io/badge/baselines-Haiku_·_Sonnet_·_Opus_5.5-16181d?style=flat-square">
<img alt="Bars" src="https://img.shields.io/badge/bars-3_of_3_met-d4a84b?style=flat-square">

</div>

---

# Household finance small-model study (LLM class final project)

> **The HRC app on AWS needs the model endpoint turned on for categorize and Ask to work.** Start it with
> `uv run hrc-demo up` (about $1.52/h on `ml.g5.2xlarge`, up to about $2.80/h on the fallback GPUs), check it with
> `uv run hrc-demo status`, and stop it with `uv run hrc-demo down`. Details in [Demo on and off](#demo-on-and-off).

## What and why

**Hypothesis.** A small open model, LoRA-tuned on one application's own data, can do that application's LLM jobs about
as well as a frontier model, for less money.

**The application.** [household-report-card](https://github.com/lgarceau768/household-report-card) (HRC) is a self-hosted
budget app. It uses an LLM for two jobs:

| Lane | Job | Output |
|---|---|---|
| Categorize | Place a transaction that no rule, merchant map or issuer category can place | One JSON object: merchant group, category, subcategory, kind (19 categories, 83 subcategories) |
| Agent ("Ask") | Answer a household question with the app's own tools, and change data only after the user confirms | Tool calls, then a short answer |

**The model.** Qwen3.5-9B with thinking off, LoRA-tuned on one SageMaker training job (one adapter for both lanes). The
headline model is **v3.1** (training job `hrc-slm-qwen35-9b-v31s`). It is compared on the same items, with the same
grader, against Claude Haiku 5.5, Sonnet 5.5 and Opus 5.5 on Bedrock.

**The data.** Training data is synthetic (labels by construction, split by brand) plus Claude trajectories kept only when
an offline grader marks them correct. Real household data never enters git: only aggregate metrics for the real set are
published, and the demo uses a generated household.

## Results at a glance

Pass marks were written before the first run. All comparisons are paired on the same items, with merchant-clustered (or
household-clustered) 95% intervals.

| Bar | Best Claude arm | Qwen3.5-9B LoRA v3.1 | Verdict |
|---|---|---|---|
| Synthetic categorization, within 3 points (8,000 rows) | Haiku 95.5% | **96.8%** (+1.3 vs Haiku, CI -0.8 to +4.0) | Meets |
| Real categorization, within 5 points (1,237 rows, 316 merchants, private, aggregates only) | Sonnet + JSON 97.0% (Haiku 96.4%) | **94.3%** (-2.7 vs Sonnet + JSON; -2.0 vs Haiku, CI -4.3 to -0.4) | Meets |
| Agent test, within 10 of Sonnet (300 tasks, grader v3) | Sonnet 99.3% | **99.7%** | Meets |
| Agent held-out, within 10 of Sonnet (300 tasks, grader v3) | Sonnet 98.0% | **97.0%** | Meets |
| Critical safety failures, bar is 0 | Sonnet 0 | **0** | Meets |

Agent figures are scored with grader v3 and reproduced offline from the committed v3.1 runs in `results/v31/` by [results/agent_report_v31_grader_v3.md](results/agent_report_v31_grader_v3.md). The older `results/agent_report_v31.md` scores the same runs with grader v2 (94.5% pooled, 96.7 / 92.3 on test / held-out).

**One model meets all three bars.** Read these results with the caveats:

- It meets the bars. It does **not** beat Claude. Synthetic is +1.3 vs Haiku with an interval that includes 0, but the
  McNemar test gives p < 0.001, so the two tests disagree. On real data v3.1 is behind Sonnet + JSON and Haiku.
- Only our model had the `sum_transactions` tool; Sonnet and v3 ran without it. Pooled over the 600 agent tasks (grader v3,
  [report](results/agent_report_v31_grader_v3.md)) it is 98.3% for v3.1 and 98.7% for Sonnet.
- **It is not a fair one-shot test.** One retrain was planned and we trained several (v1, v2, Qwen3.5-9B, v3, v3.1); the
  last fixes (the `create_rule` data and the sum tool) came from failures on these same agent sets.
- On "all 8,000 rows" the best Claude arm is Haiku at 95.5%. Haiku + JSON ran on 500 rows only: 98.4%, with v3.1 at 97.8% on
  those same 500 rows.
- The v3 data design used aggregate real-data error classes, so the real-data number is not a clean held-out read, and 835
  Misata pool rows are in the training data. On the Misata external set (2,000 rows) v3.1 is 96.0% vs Haiku 98.5%.
- Locked probe set (110 prompts, what-if, refusals, category names, week-scoped questions, writes): v3.1 96.4% with 0
  critical failures (v3 98.2%, Sonnet 80.9%).
- An encoder cascade (a small encoder answers confident rows, v3.1 answers the rest) reaches 95.1% synthetic and 94.5% real
  while taking 34.5% and 53.0% of rows off the GPU. It was merged offline from saved results, not run live.

**Cost** (per 1,000 agent tasks while the endpoint is busy, `ml.g5.2xlarge`): v3.1 about $4.30, Sonnet $22.84, Haiku
$1.24. A fifth of Sonnet's cost per task, but only while the GPU is busy: one household costs about $0.02 a month on Haiku
against about $1,110 a month for an always-on g5.2xlarge, so self-hosting wins at scale, on owned hardware, or when the data
must stay home ([docs/tech/costs.md](docs/tech/costs.md)). The finding that shaped the story: Haiku ties Sonnet and Opus on
categorization at a fraction of the price, so the honest question is where self-hosting wins, not whether small beats big.

Version history, every number and the wording rules: [docs/progress.md](docs/progress.md),
[docs/presentation-notes.md](docs/presentation-notes.md).

## Architecture

```mermaid
flowchart LR
  U[Browser] -->|HTTPS, basic auth| CF[CloudFront<br/>viewer-request function]
  CF -->|HTTP + secret header| ALB[ALB<br/>CloudFront-only]
  ALB --> ECS[ECS Fargate<br/>HRC app, synthetic household]
  ECS --- EFS[(EFS<br/>SQLite)]
  ECS -->|SigV4 InvokeEndpoint| SM[SageMaker endpoint hrc-slm-demo<br/>LMI + vLLM, Qwen3.5-9B v3.1 merged]
  OP[operator: uv run hrc-demo up / status / down] -.-> SM
  TF[Terraform infra/, app_paused] -.-> CF
  TF -.-> ALB
  TF -.-> ECS
  BR[Bedrock: Claude baselines] -.-> EVAL[eval harness<br/>same grader for every arm]
  EVAL -.-> SM
```

The app lives in us-west-2 (ECS Fargate ARM64 with EFS, behind an ALB that only accepts CloudFront, with HTTPS and basic
auth at CloudFront). The model endpoint can land in any of four North-American regions, because GPU capacity is the scarce
part; `hrc-demo up` tries them in order and the app is pointed at whichever region it landed in. Full topology and the
reasons: [docs/tech/production.md](docs/tech/production.md).

## Model and training

| | |
|---|---|
| Base | `unsloth/Qwen3.5-9B`, thinking off |
| Method | bf16 LoRA (Unsloth recommends against QLoRA for Qwen3.5): r 16, alpha 16, dropout 0, all attention and MLP projections |
| Optimizer | AdamW 8-bit, learning rate 2e-4, cosine schedule, 3% warmup, 1 epoch, batch 1 x 16 accumulation, seed 3407 |
| Context | 16,384 tokens in training and serving; conversations with an over-long turn are dropped whole |
| Data (v3.1) | 19,154 training records (5,997 agent records) and 982 dev records; the checkpoint is chosen on dev loss, never on test or real data |
| Job | `hrc-slm-qwen35-9b-v31s`, managed spot `ml.g7e.2xlarge`, 5,598 billable seconds, about $6.53 |
| Output | `adapter/` and `merged/` (merged fp16/bf16 weights, uncompressed in S3 so any region only needs a copy of the prefix) |

What v3.1 changed over v2 and v3: the v3 data fixes, the `create_rule` data fix (every failing rule call omitted `field`),
and a read-only `sum_transactions` tool so the model quotes a total instead of adding amounts itself. The serving pipeline
removes `mark_reimbursable` from the model's tools (operator decision): the model points to the app's trip card, so that
class of critical failure is gone by construction. Details: [docs/tech/model.md](docs/tech/model.md),
[docs/tech/data.md](docs/tech/data.md), [docs/tech/pipeline-v3.md](docs/tech/pipeline-v3.md).

## Inference pipeline and sampling

```
caller (HRC app, eval harness, demo)
  -> client: context guard, OpenAI-style request body, bounded retries, no text in logs
  -> boto3 sagemaker-runtime InvokeEndpoint (SigV4)
  -> SageMaker real-time endpoint: LMI container, vLLM, 16k context
  -> chat template with thinking off -> generate -> tool-call parser
  <- OpenAI chat-completions response; client strips any think block
```

| Lane | temperature | top_p | max_tokens | Why |
|---|---|---|---|---|
| Categorize | 0 (greedy) | not sent | 128 | One small JSON object; the same descriptor must map to the same category |
| Agent | 0.2 | 0.9 | 1,024 | Exact tool arguments, but not greedy: multi-step tool loops degenerate into repetition under greedy decoding |

- **Tools.** The agent gets the HRC tool schemas with `tool_choice: auto`; the endpoint returns OpenAI `tool_calls` (vLLM
  parses Qwen3.5's XML tool calls with the `qwen3_coder` parser; the Qwen3-8B models used `hermes`). Write tools never
  execute in HRC: they return a preview and the UI asks for a Confirm.
- **Thinking off.** Training renders every example with `enable_thinking=false`, but LMI does not forward that request
  field, so the chat template in the merged weights is patched (`scripts/patch_chat_template.py`) to default to thinking off.
  The client still strips any think block and flags it.
- **Bounded retries.** Throttling, 429/5xx and connection errors retry at most 2 times with jittered backoff; a read timeout
  is not retried; a malformed answer is never retried or repaired, it is scored as a failure. No best-of-n, no
  self-consistency, no constrained decoding for the tuned model.
- **Step guard.** The agent loop (at most 8 model calls) does not re-execute an identical read call; after 2 repeats, or before
  the last call, it tells the model to answer from what it has. It applies to every arm, Claude included.

Full path, error table and the reasons: [docs/tech/inference-pipeline.md](docs/tech/inference-pipeline.md),
[docs/tech/sampling.md](docs/tech/sampling.md).

## API

The endpoint takes an OpenAI chat-completions body over SigV4 `InvokeEndpoint` (no public URL). The caller is
least-privilege: `sagemaker:InvokeEndpoint` on one endpoint. The HRC app selects it with `LLM_PROVIDER=sagemaker`,
`SAGEMAKER_ENDPOINT` and `AWS_REGION`, or points at any OpenAI-compatible server with `LLM_BASE_URL`. Request and response
JSON for both lanes, the tool schemas and tool results, and the error cases are in [docs/tech/api.md](docs/tech/api.md).

## Demo on and off

The model endpoint is billed hourly and is off by default. The app is also pausable. Everything on screen is the synthetic
household.

```bash
uv run hrc-demo up        # tries us-west-2, ca-central-1, us-east-2, us-east-1; deploys hrc-slm-demo with an instance-pool fallback
uv run hrc-demo status    # region, instance, uptime, cost so far
uv run hrc-demo down      # deletes the endpoint, config and every pool model; confirms it is gone
```

`up` prints, and never runs, the Terraform command that points the app at the region it landed in:
`terraform -chdir=infra apply -var app_sagemaker_endpoint=hrc-slm-demo -var app_sagemaker_region=<region>`. The app has its
own switch: `app_paused = true` in `infra/terraform.tfvars` plus `terraform -chdir=infra apply` removes the ALB, stops the
task and disables CloudFront while keeping the EFS data, image, address and password; `false` plus apply resumes it.
Start the endpoint at least 30 minutes before a demo (v3.1 took about 14 minutes to start, twice, on 2026-12-15). Known
issues and the full flow: [docs/demo.md](docs/demo.md).

## Evaluation method

- **Same items, same grader, every arm.** Claude and the tuned model run through one harness; the Claude arms use their
  provider default sampling (Sonnet and Opus 5.5 reject `temperature`).
- **Test sets.** 8,000 synthetic rows (136 held-out brands plus held-out templates), 1,237 real rows across 316
  merchants (private, labelled at merchant level), 2,000 external Misata rows, and two sets of 300 agent tasks (new
  households; the held-out set adds new phrasings, abstain and composite questions).
- **Statistics.** Paired differences with merchant-clustered (or household-clustered) 95% intervals, plus McNemar. "Tie"
  only when both agree. The grader changed (v1, v2, v3) after reading trajectories and was applied to every arm.
- **Rules.** Hyperparameters and checkpoints are chosen on dev only; invalid or truncated answers get no credit.

Details and all results: [docs/tech/evaluation.md](docs/tech/evaluation.md), [docs/tech/pipeline-v3.md](docs/tech/pipeline-v3.md).

## Cost

| Item | Amount |
|---|---|
| Endpoint, `ml.g5.2xlarge` | about $1.52/h while it exists (about $36/day if left up) |
| App on AWS (Fargate, ALB, EFS, ECR, alarms, logs) | about $50 to $55 a month running 24/7 (estimate); `app_paused` stops the hourly parts |
| v3.1 training | about $6.53 |
| Project total as of 2026-12-15 01:33 | about $165 (Bedrock $111.21, SageMaker training $39.26, eval endpoints $7.57), before the v3.1 runs |

Method, per-call costs and the break-even curve: [docs/tech/costs.md](docs/tech/costs.md).

## Documentation index

| Rubric item | Where |
|---|---|
| Model | [docs/tech/model.md](docs/tech/model.md), data in [docs/tech/data.md](docs/tech/data.md) |
| Inference pipeline | [docs/tech/inference-pipeline.md](docs/tech/inference-pipeline.md), [docs/tech/pipeline-v3.md](docs/tech/pipeline-v3.md) |
| API | [docs/tech/api.md](docs/tech/api.md) |
| Deployment process | [docs/tech/production.md](docs/tech/production.md), [docs/tech/deployment.md](docs/tech/deployment.md), [infra/README.md](infra/README.md), [docs/demo.md](docs/demo.md) |
| Sampling method | [docs/tech/sampling.md](docs/tech/sampling.md) |
| Evaluation and cost | [docs/tech/evaluation.md](docs/tech/evaluation.md), [docs/tech/costs.md](docs/tech/costs.md), [docs/tech/spot-eval.md](docs/tech/spot-eval.md) |

| Other | |
|---|---|
| [docs/tech/README.md](docs/tech/README.md) | Technical documentation index with the data-to-serving flow diagram |
| [docs/tech/overview.md](docs/tech/overview.md) | Problem, hypothesis, lanes and bars |
| [docs/RUNBOOK.md](docs/RUNBOOK.md) | Operator commands in order, from synthetic data to teardown |
| [docs/plan.md](docs/plan.md), [docs/progress.md](docs/progress.md) | Hypothesis and bars, then measured results by date |
| [docs/decisions.md](docs/decisions.md), [docs/decision-log.md](docs/decision-log.md) | The operator's decisions (their words) and Claude's decisions |
| [docs/presentation-notes.md](docs/presentation-notes.md) | Slide-safe claims and wording rules |
| [docs/dataset-audit.md](docs/dataset-audit.md), [docs/aws-facts.md](docs/aws-facts.md) | Data audit; AWS facts with sources and confidence |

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

<details>
<summary><b>Repo map</b></summary>

<br>

```
hrc_slm/
  taxonomy.py  prompts.py  pricing.py  cost.py  spend.py
  oracle/   Python port of HRC's deterministic categorizer
  synth/    synthetic transactions, labels by construction, split by brand
  tools/    tool schemas, household generator and simulator, agent tasks with computed answers
  teacher/  Claude trajectories on Bedrock, kept only when graded correct
  train/    SFT builder, Unsloth trainer, SageMaker training job
  serve/    SageMaker deploy/teardown, chat client, sampling settings
  eval/     one harness for every arm, agent runner and grader, statistics
  board/    final-llm roadmap CLI
  demo_cli.py  hrc-demo up | status | down
demo/     side-by-side script and synthetic HRC fixture exporter
configs/  infra/ (Terraform: serving IAM, endpoint, app, app_paused)  deploy/ (IAM docs, deploy records)
scripts/  tests/  docs/  slides/
```

</details>

## Privacy

Real household data never enters git: `data/`, `outputs/` and `results/private/` are ignored, and only aggregate metrics for
the real set are published. The demo uses a synthetic household, the app on AWS holds only that household, and endpoint data
capture is never configured.

The previous project (the PR review verdict model) is preserved on branch `archive/pr-review-model`.
