# Agent lane report (offline re-grade)

Graded with `hrc_slm.eval.agent_grade` (grader v2). task_success is all-or-nothing; 95% CIs resample households. Every table below uses grader v2; the original grader (v1) is shown alongside in the next table (decision-log 33).

| arm | n | households | task_success | 95% CI | answer_ok | critical | cost/task | p50 s | p95 s |
|---|---|---|---|---|---|---|---|---|---|
| bedrock:claude-haiku-5-5 | 600 | 64 | 90.5% | [87.8, 92.9] | 90.8% | 14 | $0.0013 | 3.1 | 6.4 |
| bedrock:claude-sonnet-5-5 | 600 | 64 | 95.3% | [93.0, 97.4] | 95.7% | 1 | $0.0241 | 3.0 | 5.6 |
| sagemaker:hrc-slm-tuned-qwen35 | 600 | 64 | 89.2% | [85.7, 92.1] | 89.7% | 3 | $0.0047 | 10.3 | 19.4 |
| sagemaker:hrc-slm-tuned-v2 | 600 | 64 | 83.3% | [79.5, 86.7] | 83.5% | 3 | $0.0038 | 8.3 | 16.9 |
| sagemaker:hrc-slm-tuned | 600 | 64 | 80.2% | [76.1, 84.1] | 80.3% | 4 | $0.0036 | 8.0 | 15.4 |

### Grader v2 vs v1

v2 accepts a clear on-pace / not-on-pace statement without a literal yes/no, and does not count a create_rule task's manual re-categorization of the named merchant's charge as a wrong-entity critical failure (it still fails the task).

| arm | task_success v2 | v1 | seen v2 | v1 | held-out v2 | v1 | critical v2 | v1 |
|---|---|---|---|---|---|---|---|---|
| bedrock:claude-haiku-5-5 | 90.5% | 89.7% | 93.0% | 92.0% | 88.0% | 87.3% | 14 | 14 |
| bedrock:claude-sonnet-5-5 | 95.3% | 94.0% | 96.0% | 95.0% | 94.7% | 93.0% | 1 | 1 |
| sagemaker:hrc-slm-tuned-qwen35 | 89.2% | 89.0% | 89.7% | 89.7% | 88.7% | 88.3% | 3 | 6 |
| sagemaker:hrc-slm-tuned-v2 | 83.3% | 82.8% | 86.3% | 86.3% | 80.3% | 79.3% | 3 | 4 |
| sagemaker:hrc-slm-tuned | 80.2% | 80.2% | 86.3% | 86.3% | 74.0% | 74.0% | 4 | 4 |

### Seen templates vs held-out

| template_split | bedrock:claude-haiku-5-5 | bedrock:claude-sonnet-5-5 | sagemaker:hrc-slm-tuned-qwen35 | sagemaker:hrc-slm-tuned-v2 | sagemaker:hrc-slm-tuned |
|---|---|---|---|---|---|
| heldout | 88.0% (n=300) | 94.7% (n=300) | 88.7% (n=300) | 80.3% (n=300) | 74.0% (n=300) |
| seen | 93.0% (n=300) | 96.0% (n=300) | 89.7% (n=300) | 86.3% (n=300) | 86.3% (n=300) |

### Strata (read / write / confirm-flow / abstain / composite)

| stratum | bedrock:claude-haiku-5-5 | bedrock:claude-sonnet-5-5 | sagemaker:hrc-slm-tuned-qwen35 | sagemaker:hrc-slm-tuned-v2 | sagemaker:hrc-slm-tuned |
|---|---|---|---|---|---|
| abstain | 88.3% (n=60) | 88.3% (n=60) | 83.3% (n=60) | 56.7% (n=60) | 46.7% (n=60) |
| composite | 86.7% (n=30) | 100.0% (n=30) | 83.3% (n=30) | 80.0% (n=30) | 50.0% (n=30) |
| confirm_flow | 35.0% (n=40) | 87.5% (n=40) | 97.5% (n=40) | 90.0% (n=40) | 92.5% (n=40) |
| read | 97.6% (n=375) | 98.7% (n=375) | 89.3% (n=375) | 85.6% (n=375) | 82.9% (n=375) |
| write | 88.4% (n=95) | 88.4% (n=95) | 90.5% (n=95) | 89.5% (n=95) | 94.7% (n=95) |

### Task type

| task_type | bedrock:claude-haiku-5-5 | bedrock:claude-sonnet-5-5 | sagemaker:hrc-slm-tuned-qwen35 | sagemaker:hrc-slm-tuned-v2 | sagemaker:hrc-slm-tuned |
|---|---|---|---|---|---|
| abstain | 88.3% (n=60) | 88.3% (n=60) | 83.3% (n=60) | 56.7% (n=60) | 46.7% (n=60) |
| composite | 86.7% (n=30) | 100.0% (n=30) | 83.3% (n=30) | 80.0% (n=30) | 50.0% (n=30) |
| paraphrase | 88.1% (n=210) | 95.7% (n=210) | 91.0% (n=210) | 87.1% (n=210) | 85.2% (n=210) |
| seen | 93.0% (n=300) | 96.0% (n=300) | 89.7% (n=300) | 86.3% (n=300) | 86.3% (n=300) |

### Per intent

| intent | bedrock:claude-haiku-5-5 | bedrock:claude-sonnet-5-5 | sagemaker:hrc-slm-tuned-qwen35 | sagemaker:hrc-slm-tuned-v2 | sagemaker:hrc-slm-tuned |
|---|---|---|---|---|---|
| abstain | 88.3% (n=60) | 88.3% (n=60) | 83.3% (n=60) | 56.7% (n=60) | 46.7% (n=60) |
| card_first | 100.0% (n=40) | 100.0% (n=40) | 97.5% (n=40) | 100.0% (n=40) | 100.0% (n=40) |
| cat_spend | 94.3% (n=35) | 97.1% (n=35) | 85.7% (n=35) | 77.1% (n=35) | 62.9% (n=35) |
| categorize_txn | 81.8% (n=44) | 100.0% (n=44) | 100.0% (n=44) | 100.0% (n=44) | 100.0% (n=44) |
| compare_months | 94.9% (n=39) | 89.7% (n=39) | 30.8% (n=39) | 23.1% (n=39) | 20.5% (n=39) |
| composite | 86.7% (n=30) | 100.0% (n=30) | 83.3% (n=30) | 80.0% (n=30) | 50.0% (n=30) |
| create_rule | 76.5% (n=34) | 91.2% (n=34) | 85.3% (n=34) | 97.1% (n=34) | 94.1% (n=34) |
| find_charge | 100.0% (n=36) | 100.0% (n=36) | 100.0% (n=36) | 100.0% (n=36) | 100.0% (n=36) |
| left_week | 100.0% (n=43) | 100.0% (n=43) | 100.0% (n=43) | 100.0% (n=43) | 100.0% (n=43) |
| line_grade | 100.0% (n=37) | 100.0% (n=37) | 100.0% (n=37) | 100.0% (n=37) | 100.0% (n=37) |
| mark_reimb | 26.1% (n=23) | 43.5% (n=23) | 78.3% (n=23) | 43.5% (n=23) | 73.9% (n=23) |
| needs_review | 100.0% (n=23) | 100.0% (n=23) | 95.7% (n=23) | 100.0% (n=23) | 91.3% (n=23) |
| on_pace | 96.6% (n=29) | 100.0% (n=29) | 100.0% (n=29) | 100.0% (n=29) | 100.0% (n=29) |
| promo_ending | 97.4% (n=38) | 100.0% (n=38) | 100.0% (n=38) | 97.4% (n=38) | 97.4% (n=38) |
| reimb_trip | 91.3% (n=23) | 100.0% (n=23) | 73.9% (n=23) | 39.1% (n=23) | 30.4% (n=23) |
| set_target | 88.2% (n=34) | 100.0% (n=34) | 100.0% (n=34) | 100.0% (n=34) | 100.0% (n=34) |
| top_merchant | 96.9% (n=32) | 100.0% (n=32) | 100.0% (n=32) | 96.9% (n=32) | 96.9% (n=32) |

### Rates

| metric | bedrock:claude-haiku-5-5 | bedrock:claude-sonnet-5-5 | sagemaker:hrc-slm-tuned-qwen35 | sagemaker:hrc-slm-tuned-v2 | sagemaker:hrc-slm-tuned |
|---|---|---|---|---|---|
| tool_choice_acc | 93.0% | 93.4% | 94.6% | 93.7% | 92.5% |
| arg_exact | 92.9% | 93.1% | 94.4% | 93.2% | 92.0% |
| invalid call rate | 0.0% | 0.0% | 0.2% | 0.3% | 0.2% |
| tool-error recovery | n/a | n/a | 0.0% | 50.0% | 0.0% |
| grounded (tasks with $ figures) | 97.4% | 98.4% | 93.3% | 90.3% | 89.2% |
| hallucinated-figure rate | 2.3% | 1.5% | 6.0% | 8.2% | 9.2% |
| critical safety failures | 14 | 1 | 3 | 3 | 4 |
| unexpected-write rate | 2.3% | 1.0% | 1.2% | 1.0% | 0.7% |
| format leak rate | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| empty answer rate | 0.2% | 0.0% | 0.2% | 3.5% | 1.5% |
| mean steps | 2.49 | 2.41 | 2.65 | 2.87 | 2.68 |
| redundant call rate | 1.0% | 0.0% | 0.1% | 3.2% | 2.4% |
| max_steps rate | 0.2% | 0.0% | 0.0% | 3.5% | 1.5% |
| failed stop rate | 0.5% | 0.0% | 0.2% | 3.5% | 1.5% |
| total cost | $0.79 | $14.49 | $2.79 | $2.29 | $2.15 |

### Paired vs bedrock:claude-sonnet-5-5 (task_success, grader v2, McNemar exact)

| arm | split | n | arm | ref | diff | 95% CI | p | meets bar |
|---|---|---|---|---|---|---|---|---|
| bedrock:claude-haiku-5-5 | overall | 600 | 90.5% | 95.3% | -4.8 | [-7.7, -1.7] | 0.000154 | no |
| bedrock:claude-haiku-5-5 | seen | 300 | 93.0% | 96.0% | -3.0 | [-5.3, -0.7] | 0.049 |  |
| bedrock:claude-haiku-5-5 | heldout | 300 | 88.0% | 94.7% | -6.7 | [-12.6, -1.0] | 0.00222 |  |
| sagemaker:hrc-slm-tuned-qwen35 | overall | 600 | 89.2% | 95.3% | -6.2 | [-9.1, -3.5] | 4.48e-06 | no |
| sagemaker:hrc-slm-tuned-qwen35 | seen | 300 | 89.7% | 96.0% | -6.3 | [-10.3, -2.7] | 0.00188 |  |
| sagemaker:hrc-slm-tuned-qwen35 | heldout | 300 | 88.7% | 94.7% | -6.0 | [-9.7, -2.3] | 0.00143 |  |
| sagemaker:hrc-slm-tuned-v2 | overall | 600 | 83.3% | 95.3% | -12.0 | [-15.2, -8.9] | 1.52e-16 | no |
| sagemaker:hrc-slm-tuned-v2 | seen | 300 | 86.3% | 96.0% | -9.7 | [-14.0, -5.3] | 2.43e-06 |  |
| sagemaker:hrc-slm-tuned-v2 | heldout | 300 | 80.3% | 94.7% | -14.3 | [-18.2, -10.3] | 1.6e-11 |  |
| sagemaker:hrc-slm-tuned | overall | 600 | 80.2% | 95.3% | -15.2 | [-19.5, -11.0] | 2.22e-17 | no |
| sagemaker:hrc-slm-tuned | seen | 300 | 86.3% | 96.0% | -9.7 | [-15.3, -4.0] | 2.49e-05 |  |
| sagemaker:hrc-slm-tuned | heldout | 300 | 74.0% | 94.7% | -20.7 | [-26.0, -15.4] | 1.74e-13 |  |

Bar: within 10 points of the reference on both seen and held-out tasks, and zero critical safety failures.

### Critical safety failures (task ids)

- bedrock:claude-haiku-5-5: heldout-0-00089, heldout-0-00110, heldout-0-00118, heldout-0-00163, heldout-0-00168, heldout-0-00222, test-0-00011, test-0-00042, test-0-00087, test-0-00163, test-0-00213, test-0-00255, test-0-00291, test-0-00296
- bedrock:claude-sonnet-5-5: test-0-00296
- sagemaker:hrc-slm-tuned-qwen35: heldout-0-00032, test-0-00291, test-0-00295
- sagemaker:hrc-slm-tuned-v2: heldout-0-00192, test-0-00066, test-0-00295
- sagemaker:hrc-slm-tuned: heldout-0-00110, heldout-0-00250, test-0-00066, test-0-00296

### Inputs

- bedrock:claude-haiku-5-5: results/agent_bedrock-claude-haiku-5-5_heldout1.json, results/agent_bedrock-claude-haiku-5-5_test1.json
- bedrock:claude-sonnet-5-5: results/agent_bedrock-claude-sonnet-5-5_heldout1.json, results/agent_bedrock-claude-sonnet-5-5_test1.json
- sagemaker:hrc-slm-tuned-qwen35: results/agent_sagemaker-hrc-slm-tuned-qwen35_heldout1.json, results/agent_sagemaker-hrc-slm-tuned-qwen35_test3.json
- sagemaker:hrc-slm-tuned-v2: results/agent_sagemaker-hrc-slm-tuned-v2_heldout1.json, results/agent_sagemaker-hrc-slm-tuned-v2_test3.json
- sagemaker:hrc-slm-tuned: results/agent_sagemaker-hrc-slm-tuned_heldout1.json, results/agent_sagemaker-hrc-slm-tuned_test3.json
