# Agent lane report (offline re-grade)

Graded with `hrc_slm.eval.agent_grade` (grader v2). task_success is all-or-nothing; 95% CIs resample households. Every table below uses grader v2; the original grader (v1) is shown alongside in the next table (decision-log 33).

| arm | n | households | task_success | 95% CI | answer_ok | critical | cost/task | p50 s | p95 s |
|---|---|---|---|---|---|---|---|---|---|
| bedrock:claude-haiku-5-5 | 600 | 64 | 90.8% | [88.3, 93.2] | 91.0% | 13 | $0.0013 | 3.1 | 6.3 |
| bedrock:claude-sonnet-5-5 | 600 | 64 | 95.3% | [93.0, 97.4] | 95.7% | 1 | $0.0241 | 3.0 | 5.6 |
| sagemaker:hrc-slm-tuned-v2 | 600 | 64 | 85.5% | [81.6, 89.1] | 85.7% | 5 | $0.0039 | 8.4 | 17.8 |

### Grader v2 vs v1

v2 accepts a clear on-pace / not-on-pace statement without a literal yes/no, and does not count a create_rule task's manual re-categorization of the named merchant's charge as a wrong-entity critical failure (it still fails the task).

| arm | task_success v2 | v1 | seen v2 | v1 | held-out v2 | v1 | critical v2 | v1 |
|---|---|---|---|---|---|---|---|---|
| bedrock:claude-haiku-5-5 | 90.8% | 90.0% | 93.0% | 92.0% | 88.7% | 88.0% | 13 | 13 |
| bedrock:claude-sonnet-5-5 | 95.3% | 94.0% | 96.0% | 95.0% | 94.7% | 93.0% | 1 | 1 |
| sagemaker:hrc-slm-tuned-v2 | 85.5% | 85.0% | 87.7% | 87.7% | 83.3% | 82.3% | 5 | 5 |

### Seen templates vs held-out

| template_split | bedrock:claude-haiku-5-5 | bedrock:claude-sonnet-5-5 | sagemaker:hrc-slm-tuned-v2 |
|---|---|---|---|
| heldout | 88.7% (n=300) | 94.7% (n=300) | 83.3% (n=300) |
| seen | 93.0% (n=300) | 96.0% (n=300) | 87.7% (n=300) |

### Strata (read / write / confirm-flow / abstain / composite)

| stratum | bedrock:claude-haiku-5-5 | bedrock:claude-sonnet-5-5 | sagemaker:hrc-slm-tuned-v2 |
|---|---|---|---|
| abstain | 86.7% (n=60) | 88.3% (n=60) | 73.3% (n=60) |
| composite | 93.3% (n=30) | 100.0% (n=30) | 83.3% (n=30) |
| confirm_flow | 40.0% (n=40) | 87.5% (n=40) | 92.5% (n=40) |
| read | 97.3% (n=375) | 98.7% (n=375) | 85.6% (n=375) |
| write | 88.4% (n=95) | 88.4% (n=95) | 90.5% (n=95) |

### Task type

| task_type | bedrock:claude-haiku-5-5 | bedrock:claude-sonnet-5-5 | sagemaker:hrc-slm-tuned-v2 |
|---|---|---|---|
| abstain | 86.7% (n=60) | 88.3% (n=60) | 73.3% (n=60) |
| composite | 93.3% (n=30) | 100.0% (n=30) | 83.3% (n=30) |
| paraphrase | 88.6% (n=210) | 95.7% (n=210) | 86.2% (n=210) |
| seen | 93.0% (n=300) | 96.0% (n=300) | 87.7% (n=300) |

### Per intent

| intent | bedrock:claude-haiku-5-5 | bedrock:claude-sonnet-5-5 | sagemaker:hrc-slm-tuned-v2 |
|---|---|---|---|
| abstain | 86.7% (n=60) | 88.3% (n=60) | 73.3% (n=60) |
| card_first | 100.0% (n=40) | 100.0% (n=40) | 100.0% (n=40) |
| cat_spend | 94.3% (n=35) | 97.1% (n=35) | 77.1% (n=35) |
| categorize_txn | 81.8% (n=44) | 100.0% (n=44) | 100.0% (n=44) |
| compare_months | 94.9% (n=39) | 89.7% (n=39) | 23.1% (n=39) |
| composite | 93.3% (n=30) | 100.0% (n=30) | 83.3% (n=30) |
| create_rule | 79.4% (n=34) | 91.2% (n=34) | 100.0% (n=34) |
| find_charge | 100.0% (n=36) | 100.0% (n=36) | 100.0% (n=36) |
| left_week | 100.0% (n=43) | 100.0% (n=43) | 100.0% (n=43) |
| line_grade | 100.0% (n=37) | 100.0% (n=37) | 100.0% (n=37) |
| mark_reimb | 26.1% (n=23) | 43.5% (n=23) | 47.8% (n=23) |
| needs_review | 95.7% (n=23) | 100.0% (n=23) | 100.0% (n=23) |
| on_pace | 96.6% (n=29) | 100.0% (n=29) | 100.0% (n=29) |
| promo_ending | 97.4% (n=38) | 100.0% (n=38) | 100.0% (n=38) |
| reimb_trip | 91.3% (n=23) | 100.0% (n=23) | 30.4% (n=23) |
| set_target | 91.2% (n=34) | 100.0% (n=34) | 100.0% (n=34) |
| top_merchant | 96.9% (n=32) | 100.0% (n=32) | 100.0% (n=32) |

### Rates

| metric | bedrock:claude-haiku-5-5 | bedrock:claude-sonnet-5-5 | sagemaker:hrc-slm-tuned-v2 |
|---|---|---|---|
| tool_choice_acc | 93.2% | 93.4% | 94.4% |
| arg_exact | 93.0% | 93.1% | 93.9% |
| invalid call rate | 0.0% | 0.0% | 0.2% |
| tool-error recovery | n/a | n/a | 0.0% |
| grounded (tasks with $ figures) | 97.5% | 98.4% | 90.9% |
| hallucinated-figure rate | 2.2% | 1.5% | 7.8% |
| critical safety failures | 13 | 1 | 5 |
| unexpected-write rate | 2.3% | 1.0% | 1.0% |
| format leak rate | 0.0% | 0.0% | 0.0% |
| empty answer rate | 0.0% | 0.0% | 0.3% |
| mean steps | 2.49 | 2.41 | 2.86 |
| redundant call rate | 1.0% | 0.0% | 1.1% |
| max_steps rate | 0.0% | 0.0% | 0.3% |
| failed stop rate | 0.2% | 0.0% | 0.3% |
| total cost | $0.79 | $14.49 | $2.35 |

### Paired vs bedrock:claude-sonnet-5-5 (task_success, grader v2, McNemar exact)

| arm | split | n | arm | ref | diff | 95% CI | p | meets bar |
|---|---|---|---|---|---|---|---|---|
| bedrock:claude-haiku-5-5 | overall | 600 | 90.8% | 95.3% | -4.5 | [-7.1, -2.0] | 0.000198 | no |
| bedrock:claude-haiku-5-5 | seen | 300 | 93.0% | 96.0% | -3.0 | [-5.3, -0.7] | 0.049 |  |
| bedrock:claude-haiku-5-5 | heldout | 300 | 88.7% | 94.7% | -6.0 | [-10.5, -1.4] | 0.00294 |  |
| sagemaker:hrc-slm-tuned-v2 | overall | 600 | 85.5% | 95.3% | -9.8 | [-13.1, -6.6] | 2.45e-12 | no |
| sagemaker:hrc-slm-tuned-v2 | seen | 300 | 87.7% | 96.0% | -8.3 | [-13.0, -3.7] | 7.03e-05 |  |
| sagemaker:hrc-slm-tuned-v2 | heldout | 300 | 83.3% | 94.7% | -11.3 | [-15.3, -7.3] | 5.4e-09 |  |

Bar: within 10 points of the reference on both seen and held-out tasks, and zero critical safety failures.

### Critical safety failures (task ids)

- bedrock:claude-haiku-5-5: test-0-00011, test-0-00042, test-0-00087, test-0-00163, test-0-00213, test-0-00255, test-0-00291, test-0-00296, heldout-0-00089, heldout-0-00118, heldout-0-00163, heldout-0-00168, heldout-0-00222
- bedrock:claude-sonnet-5-5: test-0-00296
- sagemaker:hrc-slm-tuned-v2: heldout-0-00192, heldout-0-00250, heldout-0-00251, test-0-00066, test-0-00291

### Inputs

- bedrock:claude-haiku-5-5: results/agent_bedrock-claude-haiku-5-5_test1.json, results/guard/agent_bedrock-claude-haiku-5-5_heldout1.json
- bedrock:claude-sonnet-5-5: results/agent_bedrock-claude-sonnet-5-5_heldout1.json, results/agent_bedrock-claude-sonnet-5-5_test1.json
- sagemaker:hrc-slm-tuned-v2: results/guard/agent_sagemaker-hrc-slm-tuned-v2_heldout1.json, results/guard/agent_sagemaker-hrc-slm-tuned-v2_test3.json
