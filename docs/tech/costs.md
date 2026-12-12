# Costs

Method and formulas: [../cost-method.md](../cost-method.md) (`hrc_slm/cost.py`, assumptions in `configs/cost.yaml`). Prices
and their confidence: [../aws-facts.md](../aws-facts.md) and `hrc_slm/pricing.py`. Bedrock figures are list-price
estimates from token usage; reconcile against the AWS bill.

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

## Break-even

A 24/7 GPU endpoint costs about $1,100/month, while one household's categorization traffic on Haiku costs cents. So the
self-hosted model can only win (a) at scale, with one endpoint shared by many households, (b) on hardware the household
already runs (marginal cost near $0, data stays home), or (c) against the model the app would actually need. The
deliverable is a curve, not one number:

```bash
uv run python scripts/cost_curve.py --results results --config configs/cost.yaml --out results/cost --selfhosted tuned
```

It writes `results/cost/monthly_cost.csv`, `break_even.csv`, `arms.csv`, `report.md` and two charts (PNG with
matplotlib, else Vega-Lite JSON): monthly cost vs household count for Bedrock Haiku/Sonnet/Opus and SageMaker always-on /
scale-to-zero, and quality vs $ per 1k calls. Volumes (150 categorize calls and 40 agent questions per household per month),
utilization and active hours are assumptions in `configs/cost.yaml`. Break-even household counts:
about 334,000 (categorization; never for the agent) vs Haiku, about 3,000 categorization / 1,250 agent households vs Sonnet.
