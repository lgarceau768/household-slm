# Re-scoring report (saved results, merchant-clustered)

Bootstrap: 2000 reps, seed 0, resampling merchants. Reference arm: `bedrock:claude-haiku-5-5`.

| Arm | n | Acc % | 95% CI | Merchant-macro % | Clusters | Invalid % |
|---|---|---|---|---|---|---|
| bedrock:claude-haiku-5-5+json | 500 | 98.4 | 97.1 to 99.4 | 96.6 | 132 | 0.0 |
| bedrock:claude-haiku-5-5 | 500 | 97.2 | 94.7 to 99.0 | 95.5 | 132 | 1.0 |
| bedrock:claude-opus-5-5 | 500 | 96.6 | 93.1 to 99.2 | 95.2 | 132 | 2.2 |
| bedrock:claude-sonnet-5-5+json | 500 | 98.2 | 96.9 to 99.2 | 95.1 | 132 | 0.0 |
| bedrock:claude-sonnet-5-5 | 500 | 94.2 | 91.5 to 96.4 | 90.3 | 132 | 4.4 |

## Corrected strata (accuracy %, n)

| Arm | Seen | Strict-unseen | Non-merchant |
|---|---|---|---|
| bedrock:claude-haiku-5-5+json | 96.2 (n=26) | 98.2 (n=389) | 100.0 (n=85) |
| bedrock:claude-haiku-5-5 | 96.2 (n=26) | 97.7 (n=389) | 95.3 (n=85) |
| bedrock:claude-opus-5-5 | 96.2 (n=26) | 95.9 (n=389) | 100.0 (n=85) |
| bedrock:claude-sonnet-5-5+json | 96.2 (n=26) | 97.9 (n=389) | 100.0 (n=85) |
| bedrock:claude-sonnet-5-5 | 88.5 (n=26) | 95.1 (n=389) | 91.8 (n=85) |

## Paired vs `bedrock:claude-haiku-5-5` (shared ids)

| Arm | n | Diff (pts) | Diff 95% CI | Arm-only right | Ref-only right | McNemar p |
|---|---|---|---|---|---|---|
| bedrock:claude-haiku-5-5+json | 500 | +1.20 | -0.60 to +3.65 | 9 | 3 | 0.146 |
| bedrock:claude-opus-5-5 | 500 | -0.60 | -4.79 to +3.05 | 11 | 14 | 0.690 |
| bedrock:claude-sonnet-5-5+json | 500 | +1.00 | -0.88 to +3.37 | 10 | 5 | 0.302 |
| bedrock:claude-sonnet-5-5 | 500 | -3.00 | -5.56 to -0.39 | 4 | 19 | 0.003 |
