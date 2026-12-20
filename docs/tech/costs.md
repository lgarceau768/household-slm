# Costs

Method and formulas: [../cost-method.md](../cost-method.md) (`hrc_slm/cost.py`, assumptions in `configs/cost.yaml`). Prices
and their confidence: [../aws-facts.md](../aws-facts.md) and `hrc_slm/pricing.py`. Bedrock figures are list-price
estimates from token usage; reconcile against the AWS bill.

## Method in brief

Detail and formulas: [../cost-method.md](../cost-method.md) (`hrc_slm/cost.py`, `scripts/cost_curve.py`, assumptions in `configs/cost.yaml`). Every cost in this project is derived, not read from a bill, unless it says otherwise:

1. **Claude arms**: tokens measured in each result file (`predictions[].usage`, summed over all turns of an agent task) times list price per 1M tokens (`hrc_slm/pricing.py`). Bedrock spend is also logged call by call in `data/spend/ledger.jsonl` (no prompt text), which enforces the per-purpose `--cap`.
2. **Self-hosted arms**: GPU $/hour of the instance that actually came up (the deploy record) times measured seconds per call; with concurrency, latency divided by concurrency. Idle time is not in this figure, it is in the break-even curve.
3. **Training**: job hours times the instance rate, from the job's billable time.
4. **Break-even**: a per-lane curve (x = calls or tasks per month, y = USD per month) comparing Claude per-call cost against an always-on or scale-to-zero endpoint with a target utilization and amortized training, answering "at what volume does self-hosting win". Result with the recorded runs: one household costs about $0.02 a month on Haiku against about $1,110 for an always-on g5.2xlarge, so self-hosting wins only at scale or on hardware already owned (`results/cost_curve.md`).
5. **Reconcile** against AWS Cost Explorer, which is what the project totals below use for endpoints. The cost watch (`scripts/aws_cost_watch.py`) lists live burn.

Gaps: Haiku 5.5 price confidence is medium; scale-to-zero cold starts are not priced; the local GGUF line is an electricity-only estimate.

## Prices used

| Item | Price | Confidence |
|---|---|---|
| Claude Haiku 5.5 (Bedrock, global) | $0.10 in / $0.50 out per 1M tokens | medium |
| Claude Sonnet 5.5 | $2.00 / $10.00 | medium-high |
| Claude Opus 5.5 | $4.00 / $20.00 | medium-high |
| ml.g5.2xlarge (endpoint and training) | $1.52 / hour | medium (endpoint); training rate unverified |

## Project spend so far

| Step | Cost |
|---|---|
| Teacher trajectories v1 (Bedrock) | about $12.5 |
| Teacher trajectories v2 (Bedrock) | $16.1 |
| Training v1, about 4.3 h on ml.g5.2xlarge | about $6.5 |
| Training v2 (`hrc-slm-qwen3-8b-v2e`), about 10.9 h on ml.g5.2xlarge | about $16.50 |
| Stopped first v2 attempt (`-v2`, step 389 of 1,397) | about $4.40 |
| v1 eval endpoint, about 1.1 h InService | about $1.70 |
| Frontier baselines (Bedrock) | see the spend ledger `data/spend/ledger.jsonl` (purpose `baseline`) |
| v2 eval endpoint, about 1.1 h on ml.g5.2xlarge (created 06:30, torn down 07:33 UTC 2026-12-12) | about $1.60 |

## v3 iteration spend (2026-12-14 to 2026-12-15)

| Item | Cost | Source |
|---|---|---|
| Teacher trajectories for sft_v3 (Bedrock) | $11.41 | [../plans/retrain-v3.md](../plans/retrain-v3.md) |
| Pipeline-v3 agent eval: Bedrock Haiku and Sonnet | $14.07 | [../worklog.md](../worklog.md) |
| Pipeline-v3 agent eval: Montreal endpoint (`ml.g6e.xlarge`, $2.6054/h) | about $3 | worklog |
| Training v3 (`hrc-slm-qwen35-9b-v3`, `hrc-slm-qwen35-4b-v3`) | Managed spot, us-west-2. 9B on `ml.g7e.2xlarge`: 7,459 s total, billable 4,846 s, about $5.66 (estimate was $10 to $13, [../plans/retrain-v3.md](../plans/retrain-v3.md)). 4B on `ml.g6e.xlarge`: 9,911 s, about $7.17 | worklog, `deploy/records/` |
| MiniCPM5 reference endpoint | estimate $5 to $6.5, cap $10 (not run, nothing billed) | [../plans/minicpm5-reference.md](../plans/minicpm5-reference.md) |
| HRC app on AWS | about $1.70/day | [production.md](production.md) |
| Project total as of 2026-12-15 01:33 | about $165 (Bedrock $111.21, training $39.26, eval endpoints $7.57) | worklog |

## Cost per call

| Arm | Categorize, $ / 1k calls (synthetic) | Agent, $ / task |
|---|---|---|
| Haiku 5.5 | 0.14 | 0.0013 |
| Haiku 5.5 + JSON | about 0.19 | n/a |
| Sonnet 5.5 | about 2.76 | 0.0241 |
| Opus 5.5 | about 5.54 | not run |
| Tuned v1 (SageMaker) | 0.51 | 0.0036 |
| Tuned v2 (SageMaker) | 0.50 | 0.0038 |

The self-hosted figure is GPU $/hour x measured seconds per call (`serve/arm.py`), measured on one ml.g5.2xlarge
with 8 concurrent requests; it falls with load and excludes idle time. The Claude figures are list price per token.

Qwen3.5-9B v2c: measured at 1.52 s latency per categorize call at concurrency 8 and 10.19 s per agent task serially (`results/cost_curve.md`), $0.0047 per agent task on the g5.2xlarge price (`results/agent_report_qwen35.md`);
pipeline-v3 Montreal runs cost $0.0041 per task at the g6e.xlarge price (`results/agent_report_pipeline_v3.md`). Final pipeline v3, grader v3 (`results/v3/`), per 1k tasks: Sonnet $22 to $24, Haiku $1.2 to $1.3, Qwen3.5-9B v3 $4.3 to $4.7, Qwen3.5-4B v3 $3.5 to $3.7 (g5.2xlarge, eager mode). That is $0.0043 to $0.0047 per task for the 9B and $0.0035 to $0.0037 for the 4B. Median latency (concurrency 4): 9B about 10 s, 4B about 8 s, Claude about 2.8 s. MiniCPM5: not run.

## Break-even

A 24/7 GPU endpoint costs about $1,100/month, while one household's categorization traffic on Haiku costs cents. So the
self-hosted model can only win (a) at scale, with one endpoint shared by many households, (b) on hardware the household
already runs (marginal cost near $0, data stays home), or (c) against the model the app would actually need. The
deliverable is a curve, not one number:

```bash
uv run python scripts/cost_curve.py --results results --config configs/cost.yaml --out results/cost --selfhosted tuned
```

(`results/cost/` is a local output, not committed; [`results/cost_curve.md`](../../results/cost_curve.md) is the committed summary.) It writes `results/cost/monthly_cost.csv`, `break_even.csv`, `arms.csv`, `report.md` and two charts (PNG with
matplotlib, else Vega-Lite JSON): monthly cost vs household count for Bedrock Haiku/Sonnet/Opus and SageMaker always-on /
scale-to-zero, and quality vs $ per 1k calls. Volumes (150 categorize calls and 40 agent questions per household per month),
utilization and active hours are assumptions in `configs/cost.yaml`. Break-even household counts:
about 334,000 (categorization; never for the agent) vs Haiku, about 3,000 categorization / 1,250 agent households vs Sonnet.
