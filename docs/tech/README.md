# Technical documentation

The system documentation for the household-slm project: a LoRA-tuned Qwen3.5-9B (thinking off; the current model is v3.1, after two Qwen3-8B attempts), that tries to do the two
LLM jobs of household-report-card (HRC) as well as Claude, for less money. Every command below was checked against the
code's `--help` on 2026-12-11. The v3 and v3.1 Qwen3.5-9B results (2026-12-15) are filled in from `results/`; the headline agent numbers are reproduced in [../../results/agent_report_v31_grader_v3.md](../../results/agent_report_v31_grader_v3.md). Numbers marked `{{LIKE_THIS}}` are not measured yet (the Mac fallback and a few older items; MiniCPM5 is not run). The main session fills them in; `grep -rn "{{" docs/tech` lists them.

| Doc | What it covers |
|---|---|
| [overview.md](overview.md) | Problem, hypothesis, the two lanes, success bars, current status |
| [data.md](data.md) | Taxonomy, HRC oracle port, synthetic generator, splits, agent tasks and households, teacher distillation and filters, private golden set, v1 vs v2 data, the v3 data recipe |
| [model.md](model.md) | Qwen3.5-9B v3.1 (bf16 LoRA r16/alpha16), chat template with thinking off, per-turn rendering, training jobs (Qwen3-8B v1, v2 as history; Qwen3.5-9B v2c, v3, v3.1), reference candidates |
| [evaluation.md](evaluation.md) | Arms, categorization metrics, agent grading (`agent_grade`), clustered CIs, McNemar, bars, results |
| [api.md](api.md) | Request/response JSON for both lanes, the 10 tool schemas (v2: with `mark_reimbursable`; v3.1: without it, plus `sum_transactions`), tool results, the HRC app contract (sampling per lane, `LLM_BASE_URL`), error cases |
| [deployment.md](deployment.md) | SageMaker LMI/vLLM endpoint (`hrc-slm-demo`, `hrc-demo up\|status\|down`), 16k context, autoscaling, alarms, Terraform, teardown, cost watch |
| [inference-pipeline.md](inference-pipeline.md) | The request path end to end, including the sampling method (written by the inference-pipeline work item) |
| [sampling.md](sampling.md) | Short summary of the sampling settings, with the reasons |
| [costs.md](costs.md) | The cost method, what was spent, cost per call, and the break-even model |
| [pipeline-v3.md](pipeline-v3.md) | Pipeline v3 (no `mark_reimbursable` tool, category normalization, step guard), grader v3, probes v3, v3 and v3.1 agent results |
| [spot-eval.md](spot-eval.md) | Evaluating inside a managed-spot training job instead of an endpoint: command, image choice, how results land, cost per run |
| [production.md](production.md) | The AWS deployment: CloudFront + basic auth, ALB, ECS Fargate + EFS, SageMaker in any North-American region via InstancePools, `hrc-demo`, startup-time log, running cost |

Other docs: operator commands in order are in [../RUNBOOK.md](../RUNBOOK.md); the original plan in [../plan.md](../plan.md);
measured progress in [../progress.md](../progress.md); the data audit in [../dataset-audit.md](../dataset-audit.md); AWS
facts with sources and confidence in [../aws-facts.md](../aws-facts.md); HRC wiring in
[../hrc-integration.md](../hrc-integration.md); Claude's own decisions in [../decision-log.md](../decision-log.md) and the
operator's in [../decisions.md](../decisions.md).

## Architecture

```mermaid
flowchart LR
  subgraph Offline data
    TAX[taxonomy.py<br/>19 categories, 83 subcategories] --> SYN
    ORA[oracle/<br/>port of HRC categorizer] --> SYN
    SYN[synth/<br/>labels by construction<br/>split by brand] --> SFT
    HH[tools/household.py<br/>synthetic households] --> TASKS[tools/questions.py<br/>tasks with computed answers]
    TASKS --> TEACH[teacher/<br/>Claude Haiku/Sonnet on Bedrock<br/>kept only if graded correct]
    SIM[tools/sim.py<br/>10 tools, HRC grading maths] --> TEACH
    TEACH --> SFT[train/format.py<br/>build-sft]
  end
  subgraph AWS
    SFT --> JOB[SageMaker training job<br/>Unsloth bf16 LoRA, managed spot ml.g7e]
    JOB --> S3[(S3: adapter/ + merged/<br/>uncompressed bf16)]
    S3 --> EP[SageMaker endpoint<br/>LMI + vLLM, qwen3_coder tool parser<br/>16k context]
    BR[Bedrock: Claude Haiku / Sonnet / Opus]
  end
  subgraph Clients
    CL[serve/client.py<br/>SigV4 invoke, context guard,<br/>think strip, XML/hermes parsing] --> EP
    EVAL[eval/<br/>same harness for every arm] --> CL
    EVAL --> BR
    HRCAPP[HRC server<br/>LLM_PROVIDER=sagemaker] --> EP
  end
  EVAL --> RES[(results/*.json)] --> REP[report_stats.py / report_agent.py<br/>cost_curve.py]
```

Code map:

| Path | Role |
|---|---|
| `hrc_slm/taxonomy.py`, `hrc_slm/oracle/` | HRC taxonomy and a Python port of HRC's deterministic categorizer (parity-tested against the TS code) |
| `hrc_slm/synth/` | Synthetic transaction generator (`python -m hrc_slm.synth`) |
| `hrc_slm/tools/` | Tool schemas, household generator, tool simulator, agent task generator (`python -m hrc_slm.tools`) |
| `hrc_slm/teacher/` | Teacher distillation over Bedrock (`python -m hrc_slm.teacher`) |
| `hrc_slm/train/` | SFT file builder, Unsloth trainer, SageMaker training job launcher (`python -m hrc_slm.train`) |
| `hrc_slm/serve/` | Deploy/teardown, SageMaker chat client, sampling settings (`python -m hrc_slm.serve`) |
| `hrc_slm/eval/` | Eval harness, agent runner and grader, statistics (`python -m hrc_slm.eval`) |
| `hrc_slm/prompts.py` | The one source of prompts, chat-template kwargs and the categorize parser |
| `hrc_slm/pricing.py`, `hrc_slm/cost.py`, `hrc_slm/spend.py` | Prices, cost model, Bedrock spend ledger |
| `scripts/` | Offline reports (`report_stats.py`, `report_agent.py`, `cost_curve.py`), golden-set builder, read-only AWS cost watch |
| `infra/` | Terraform for the serving IAM, endpoint, alarms and optional budget |
| `configs/` | Training configs, v2 category prior, cost assumptions |
