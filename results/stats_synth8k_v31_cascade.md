# Re-scoring report (saved results, merchant-clustered)

Bootstrap: 2000 reps, seed 0, resampling merchants. Reference arm: `bedrock:claude-haiku-5-5`.

| Arm | n | Acc % | 95% CI | Merchant-macro % | Clusters | Invalid % |
|---|---|---|---|---|---|---|
| bedrock:claude-haiku-5-5 | 8000 | 95.5 | 92.7 to 97.6 | 94.6 | 145 | 1.5 |
| cascade:encoder:modernbert-base-v2@0.98+sagemaker:hrc-slm-qwen35-9b-v31s | 8000 | 95.1 | 92.7 to 97.1 | 93.7 | 145 | 0.0 |
| sagemaker:hrc-slm-qwen35-9b-v31s | 8000 | 96.8 | 94.8 to 98.4 | 95.5 | 145 | 0.0 |

## Corrected strata (accuracy %, n)

| Arm | Seen | Strict-unseen | Non-merchant |
|---|---|---|---|
| bedrock:claude-haiku-5-5 | 91.5 (n=351) | 95.8 (n=6315) | 95.4 (n=1334) |
| cascade:encoder:modernbert-base-v2@0.98+sagemaker:hrc-slm-qwen35-9b-v31s | 91.2 (n=351) | 94.4 (n=6315) | 99.3 (n=1334) |
| sagemaker:hrc-slm-qwen35-9b-v31s | 91.2 (n=351) | 96.6 (n=6315) | 99.3 (n=1334) |

## Paired vs `bedrock:claude-haiku-5-5` (shared ids)

| Arm | n | Diff (pts) | Diff 95% CI | Arm-only right | Ref-only right | McNemar p |
|---|---|---|---|---|---|---|
| cascade:encoder:modernbert-base-v2@0.98+sagemaker:hrc-slm-qwen35-9b-v31s | 8000 | -0.40 | -2.17 to +1.47 | 193 | 225 | 0.129 |
| sagemaker:hrc-slm-qwen35-9b-v31s | 8000 | +1.30 | -0.75 to +4.01 | 246 | 142 | 0.000 |
