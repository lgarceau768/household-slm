# Re-scoring report (saved results, merchant-clustered)

Bootstrap: 2000 reps, seed 0, resampling merchants. Reference arm: `bedrock:claude-haiku-5-5`.

| Arm | n | Acc % | 95% CI | Merchant-macro % | Clusters | Invalid % |
|---|---|---|---|---|---|---|
| bedrock:claude-haiku-5-5 | 8000 | 95.5 | 92.7 to 97.6 | 94.6 | 145 | 1.5 |
| cascade:encoder:modernbert-base-v2@0.98+sagemaker:hrc-slm-tuned-v2 | 8000 | 91.5 | 87.2 to 95.0 | 91.0 | 145 | 0.2 |
| cascade:encoder:modernbert-base-v2@0.98+sagemaker:hrc-slm-tuned | 8000 | 91.4 | 88.1 to 94.5 | 90.1 | 145 | 0.0 |
| encoder:modernbert-base-v2 | 8000 | 69.0 | 63.1 to 74.5 | 65.9 | 145 | 0.0 |
| sagemaker:hrc-slm-qwen35-9b-v31s | 8000 | 96.8 | 94.8 to 98.4 | 95.5 | 145 | 0.0 |
| sagemaker:hrc-slm-tuned-qwen35-4b-v3 | 8000 | 95.2 | 92.3 to 97.5 | 94.2 | 145 | 0.0 |
| sagemaker:hrc-slm-tuned-qwen35-v3 | 8000 | 97.5 | 95.9 to 98.9 | 96.3 | 145 | 0.0 |
| sagemaker:hrc-slm-tuned-qwen35 | 8000 | 94.2 | 90.8 to 96.9 | 93.5 | 145 | 0.0 |
| sagemaker:hrc-slm-tuned-v2 | 8000 | 92.4 | 88.0 to 95.9 | 92.3 | 145 | 0.2 |
| sagemaker:hrc-slm-tuned | 8000 | 90.4 | 85.6 to 94.3 | 90.8 | 145 | 0.0 |

## Corrected strata (accuracy %, n)

| Arm | Seen | Strict-unseen | Non-merchant |
|---|---|---|---|
| bedrock:claude-haiku-5-5 | 91.5 (n=351) | 95.8 (n=6315) | 95.4 (n=1334) |
| cascade:encoder:modernbert-base-v2@0.98+sagemaker:hrc-slm-tuned-v2 | 89.2 (n=351) | 90.2 (n=6315) | 98.4 (n=1334) |
| cascade:encoder:modernbert-base-v2@0.98+sagemaker:hrc-slm-tuned | 87.7 (n=351) | 90.1 (n=6315) | 98.5 (n=1334) |
| encoder:modernbert-base-v2 | 76.9 (n=351) | 62.9 (n=6315) | 95.7 (n=1334) |
| sagemaker:hrc-slm-qwen35-9b-v31s | 91.2 (n=351) | 96.6 (n=6315) | 99.3 (n=1334) |
| sagemaker:hrc-slm-tuned-qwen35-4b-v3 | 89.5 (n=351) | 94.6 (n=6315) | 99.5 (n=1334) |
| sagemaker:hrc-slm-tuned-qwen35-v3 | 90.6 (n=351) | 97.5 (n=6315) | 99.6 (n=1334) |
| sagemaker:hrc-slm-tuned-qwen35 | 91.2 (n=351) | 93.4 (n=6315) | 99.0 (n=1334) |
| sagemaker:hrc-slm-tuned-v2 | 84.6 (n=351) | 92.1 (n=6315) | 96.0 (n=1334) |
| sagemaker:hrc-slm-tuned | 88.6 (n=351) | 91.9 (n=6315) | 84.1 (n=1334) |

## Paired vs `bedrock:claude-haiku-5-5` (shared ids)

| Arm | n | Diff (pts) | Diff 95% CI | Arm-only right | Ref-only right | McNemar p |
|---|---|---|---|---|---|---|
| cascade:encoder:modernbert-base-v2@0.98+sagemaker:hrc-slm-tuned-v2 | 8000 | -4.00 | -8.05 to -0.50 | 202 | 522 | 0.000 |
| cascade:encoder:modernbert-base-v2@0.98+sagemaker:hrc-slm-tuned | 8000 | -4.11 | -7.38 to -1.13 | 196 | 525 | 0.000 |
| encoder:modernbert-base-v2 | 8000 | -26.50 | -32.16 to -21.44 | 88 | 2208 | 0.000 |
| sagemaker:hrc-slm-qwen35-9b-v31s | 8000 | +1.30 | -0.75 to +4.01 | 246 | 142 | 0.000 |
| sagemaker:hrc-slm-tuned-qwen35-4b-v3 | 8000 | -0.34 | -3.61 to +3.06 | 273 | 300 | 0.277 |
| sagemaker:hrc-slm-tuned-qwen35-v3 | 8000 | +2.01 | +0.10 to +4.78 | 266 | 105 | 0.000 |
| sagemaker:hrc-slm-tuned-qwen35 | 8000 | -1.30 | -4.77 to +2.12 | 239 | 343 | 0.000 |
| sagemaker:hrc-slm-tuned-v2 | 8000 | -3.10 | -7.72 to +1.10 | 253 | 501 | 0.000 |
| sagemaker:hrc-slm-tuned | 8000 | -5.09 | -10.23 to -0.45 | 252 | 659 | 0.000 |
