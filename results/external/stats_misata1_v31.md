# Re-scoring report (saved results, merchant-clustered)

Bootstrap: 2000 reps, seed 0, resampling merchants. Reference arm: `bedrock:claude-haiku-5-5`.

| Arm | n | Acc % | 95% CI | Merchant-macro % | Clusters | Invalid % |
|---|---|---|---|---|---|---|
| bedrock:claude-haiku-5-5+json | 2000 | 98.4 | 97.6 to 99.0 | 98.3 | 1478 | 0.0 |
| bedrock:claude-haiku-5-5 | 2000 | 98.5 | 97.8 to 99.0 | 98.5 | 1478 | 0.1 |
| bedrock:claude-sonnet-5-5+json | 2000 | 98.4 | 97.8 to 99.0 | 98.3 | 1478 | 0.0 |
| bedrock:claude-sonnet-5-5 | 2000 | 95.8 | 94.2 to 97.0 | 96.2 | 1478 | 2.6 |
| encoder:modernbert-base-v2 | 2000 | 62.1 | 58.3 to 65.9 | 64.1 | 1478 | 0.0 |
| sagemaker:hrc-slm-qwen35-9b-v31s | 2000 | 96.0 | 93.4 to 98.2 | 97.9 | 1478 | 0.0 |
| sagemaker:hrc-slm-tuned-qwen35-4b-v3 | 2000 | 95.8 | 93.3 to 97.8 | 97.6 | 1478 | 0.0 |
| sagemaker:hrc-slm-tuned-qwen35-v3 | 2000 | 96.0 | 93.5 to 97.7 | 97.5 | 1478 | 0.0 |
| sagemaker:hrc-slm-tuned-v2 | 2000 | 92.2 | 89.6 to 94.4 | 94.1 | 1478 | 0.0 |

## Corrected strata (accuracy %, n)

| Arm | Seen | Strict-unseen | Non-merchant |
|---|---|---|---|
| bedrock:claude-haiku-5-5+json | 98.4 (n=63) | 98.2 (n=1766) | 99.4 (n=171) |
| bedrock:claude-haiku-5-5 | 98.4 (n=63) | 98.3 (n=1766) | 100.0 (n=171) |
| bedrock:claude-sonnet-5-5+json | 98.4 (n=63) | 98.2 (n=1766) | 100.0 (n=171) |
| bedrock:claude-sonnet-5-5 | 98.4 (n=63) | 95.5 (n=1766) | 97.1 (n=171) |
| encoder:modernbert-base-v2 | 54.0 (n=63) | 60.4 (n=1766) | 83.0 (n=171) |
| sagemaker:hrc-slm-qwen35-9b-v31s | 98.4 (n=63) | 96.8 (n=1766) | 86.0 (n=171) |
| sagemaker:hrc-slm-tuned-qwen35-4b-v3 | 98.4 (n=63) | 95.9 (n=1766) | 94.2 (n=171) |
| sagemaker:hrc-slm-tuned-qwen35-v3 | 71.4 (n=63) | 96.7 (n=1766) | 97.7 (n=171) |
| sagemaker:hrc-slm-tuned-v2 | 73.0 (n=63) | 92.9 (n=1766) | 93.0 (n=171) |

## Paired vs `bedrock:claude-haiku-5-5` (shared ids)

| Arm | n | Diff (pts) | Diff 95% CI | Arm-only right | Ref-only right | McNemar p |
|---|---|---|---|---|---|---|
| bedrock:claude-haiku-5-5+json | 2000 | -0.10 | -0.53 to +0.33 | 9 | 11 | 0.824 |
| bedrock:claude-sonnet-5-5+json | 2000 | -0.05 | -0.75 to +0.72 | 20 | 21 | 1.000 |
| bedrock:claude-sonnet-5-5 | 2000 | -2.70 | -4.19 to -1.49 | 15 | 69 | 0.000 |
| encoder:modernbert-base-v2 | 2000 | -36.35 | -40.13 to -32.59 | 9 | 736 | 0.000 |
| sagemaker:hrc-slm-qwen35-9b-v31s | 2000 | -2.50 | -5.16 to -0.06 | 27 | 77 | 0.000 |
| sagemaker:hrc-slm-tuned-qwen35-4b-v3 | 2000 | -2.65 | -5.23 to -0.54 | 24 | 77 | 0.000 |
| sagemaker:hrc-slm-tuned-qwen35-v3 | 2000 | -2.50 | -5.05 to -0.69 | 27 | 77 | 0.000 |
| sagemaker:hrc-slm-tuned-v2 | 2000 | -6.20 | -8.93 to -3.95 | 19 | 143 | 0.000 |
