# Cost method

Code: `hrc_slm/cost.py` (run via `scripts/cost_curve.py`). Assumptions: `configs/cost.yaml`. Outputs: `results/cost/`.

```bash
uv run python scripts/cost_curve.py --results results --config configs/cost.yaml --out results/cost --selfhosted tuned
```

## Inputs

1. `results/*.json` from the eval harness (top level only; the latest `runid` per task and arm wins). Used fields: `task` (`categorize` or `agent`), `arm`, `runid`, `predictions[].usage` (token counts), `predictions[].latency_s`, optional top-level `wall_seconds` (total serial wall time of a self-hosted run), and a quality metric in `metrics.overall` (`category_acc` for categorize; `answer_numeric_acc` for agent). One prediction record is one "call" (for agent, one question, whose usage is summed over all its model turns).
2. `hrc_slm/pricing.py`: Claude list prices per 1M tokens and SageMaker $/hr. Bedrock on-demand is assumed to match the list prices; verify before quoting.
3. `configs/cost.yaml`: every assumption below. Claude arms are recognised by `claude` plus `haiku|sonnet|opus` in the arm name (so Bedrock IDs like `anthropic.claude-opus-5-5` work). The self-hosted arm is the non-Claude arm whose name contains `--selfhosted`.

A frontier model missing results for either task is excluded (with a warning) rather than guessed.

## Formulas

Let `N` = households, `c_t` = calls per household per month for task `t` (categorize, ask), `H` = hours per month (730).

**Frontier (Bedrock).** Mean tokens per call `u_t` (input, output, cache read/write) come from the result file.

```
usd_call_t   = cost_claude(model, u_t)           # tokens x list price, cache multipliers as in pricing.py
monthly(N)   = N x sum_t c_t x usd_call_t
```

**Self-hosted service time.** `s_t` = instance seconds per call: `wall_seconds / n` if the result has it, else the mean of the per-call latencies (serial, so conservative: batching would raise throughput), else `capacity_seconds_per_call` from the config (assumed; a warning is printed). Capacity of one instance is `1/s_t` requests per second at 100% busy.

**Training, amortized.**

```
training_monthly = gpu_hours x rate(training.instance) / amortize_months
```

**SageMaker endpoint.** Busy seconds per month and the instances needed to carry them at the target utilization `rho` (headroom for peaks):

```
busy_s   = N x sum_t c_t x s_t
f        = 1                              (always-on)
f        = 1 - (1 - f1)^N                 (scale-to-zero; f1 = active_hours_fraction)
up_hours = H x f
k        = max(ceil(busy_s / (up_hours x 3600 x rho)), floor)    floor = min_instances (always-on), 1 (scale-to-zero)
monthly  = k x up_hours x rate(endpoint.instance) + training_monthly
```

Scale-to-zero reasoning: one household keeps the endpoint up for fraction `f1` of the month. With N households whose active windows are independent, the endpoint is up whenever at least one is active, so the union is `1-(1-f1)^N`. It converges to always-on quickly, which is the honest result for a shared endpoint. Cold-start latency and its cost are not modelled (but should be reported from the live measurement).

**Break-even.** For each frontier model and endpoint mode, the smallest `N` in `1..max_households` such that SageMaker monthly cost <= frontier monthly cost for every `N'` from `N` up to `max_households` (the curves are step functions, so a first crossing could reverse). `n/a` in the table means no such N within the range.

**Quality vs $/1k calls scatter.** One point per (task, arm). Quality is the metric above. Frontier $/1k = `1000 x cost_claude(...)`. Self-hosted $/1k = marginal GPU `rate x s_t x 1000 / 3600 / rho` plus `training_monthly` spread over the monthly calls of `reference_households` (all tasks).

## Outputs (`results/cost/`)

- `monthly_cost.csv`: $/month per option for each swept household count (`bedrock_haiku|sonnet|opus`, `sagemaker_always_on`, `sagemaker_scale_to_zero`).
- `break_even.csv`, `arms.csv` (quality, $/1k calls, tokens, latency p50/p95), `report.md` (all tables plus warnings).
- `monthly_vs_households.png` and `quality_vs_cost.png` if matplotlib is installed. Otherwise `*.vl.json` Vega-Lite specs with inline data are written instead (matplotlib is not in the project dependencies).

## Limits

Assumed, not measured, unless noted: calls per household, training GPU-hours, active-hours fraction, target utilization. Prices are list prices dated in `pricing.py`. No data transfer, storage, CloudWatch, or operator time. A llama.cpp host (marginal cost about $0) is not modelled here.
