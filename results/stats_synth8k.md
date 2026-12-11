# Re-scoring report (saved results, merchant-clustered)

Bootstrap: 2000 reps, seed 0, resampling merchants. Reference arm: `bedrock:claude-haiku-5-5`.

| Arm | n | Acc % | 95% CI | Merchant-macro % | Clusters | Invalid % |
|---|---|---|---|---|---|---|
| bedrock:claude-haiku-5-5 | 8000 | 95.5 | 92.7 to 97.6 | 94.6 | 145 | 1.5 |
| sagemaker:hrc-slm-tuned | 8000 | 90.4 | 85.6 to 94.3 | 90.8 | 145 | 0.0 |

## Corrected strata (accuracy %, n)

| Arm | Seen | Strict-unseen | Non-merchant |
|---|---|---|---|
| bedrock:claude-haiku-5-5 | 91.5 (n=351) | 95.8 (n=6315) | 95.4 (n=1334) |
| sagemaker:hrc-slm-tuned | 88.6 (n=351) | 91.9 (n=6315) | 84.1 (n=1334) |

## Paired vs `bedrock:claude-haiku-5-5` (shared ids)

| Arm | n | Diff (pts) | Diff 95% CI | Arm-only right | Ref-only right | McNemar p |
|---|---|---|---|---|---|---|
| sagemaker:hrc-slm-tuned | 8000 | -5.09 | -10.23 to -0.45 | 252 | 659 | 0.000 |
