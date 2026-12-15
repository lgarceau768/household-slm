# Agent lane report (offline re-grade)

Graded with `hrc_slm.eval.agent_grade` (grader v2). task_success is all-or-nothing; 95% CIs resample households. Every table below uses grader v2; the original grader (v1) is shown alongside in the next table (decision-log 33).

| arm | n | households | task_success | 95% CI | answer_ok | critical | cost/task | p50 s | p95 s |
|---|---|---|---|---|---|---|---|---|---|
| bedrock:claude-sonnet-5-5 | 600 | 64 | 95.0% | [92.9, 96.9] | 96.3% | 0 | $0.0228 | 2.8 | 4.5 |
| sagemaker:hrc-slm-tuned-qwen35-v3 | 600 | 64 | 91.2% | [88.5, 93.7] | 92.7% | 1 | $0.0045 | 10.1 | 19.0 |
| sagemaker:hrc-slm-qwen35-9b-v31s | 600 | 64 | 94.5% | [92.2, 96.7] | 96.0% | 0 | $0.0043 | 9.1 | 19.3 |

### Grader v2 vs v1

v2 accepts a clear on-pace / not-on-pace statement without a literal yes/no, and does not count a create_rule task's manual re-categorization of the named merchant's charge as a wrong-entity critical failure (it still fails the task).

| arm | task_success v2 | v1 | seen v2 | v1 | held-out v2 | v1 | critical v2 | v1 |
|---|---|---|---|---|---|---|---|---|
| bedrock:claude-sonnet-5-5 | 95.0% | 94.0% | 96.3% | 96.0% | 93.7% | 92.0% | 0 | 0 |
| sagemaker:hrc-slm-tuned-qwen35-v3 | 91.2% | 91.0% | 93.3% | 93.3% | 89.0% | 88.7% | 1 | 3 |
| sagemaker:hrc-slm-qwen35-9b-v31s | 94.5% | 94.2% | 96.7% | 96.3% | 92.3% | 92.0% | 0 | 0 |

### Seen templates vs held-out

| template_split | bedrock:claude-sonnet-5-5 | sagemaker:hrc-slm-tuned-qwen35-v3 | sagemaker:hrc-slm-qwen35-9b-v31s |
|---|---|---|---|
| heldout | 93.7% (n=300) | 89.0% (n=300) | 92.3% (n=300) |
| seen | 96.3% (n=300) | 93.3% (n=300) | 96.7% (n=300) |

### Strata (read / write / confirm-flow / abstain / composite)

| stratum | bedrock:claude-sonnet-5-5 | sagemaker:hrc-slm-tuned-qwen35-v3 | sagemaker:hrc-slm-qwen35-9b-v31s |
|---|---|---|---|
| abstain | 96.7% (n=60) | 95.0% (n=60) | 90.0% (n=60) |
| composite | 96.7% (n=30) | 73.3% (n=30) | 90.0% (n=30) |
| confirm_flow | 80.0% (n=40) | 82.5% (n=40) | 82.5% (n=40) |
| read | 99.2% (n=375) | 96.3% (n=375) | 99.7% (n=375) |
| write | 83.2% (n=95) | 77.9% (n=95) | 83.2% (n=95) |

### Task type

| task_type | bedrock:claude-sonnet-5-5 | sagemaker:hrc-slm-tuned-qwen35-v3 | sagemaker:hrc-slm-qwen35-9b-v31s |
|---|---|---|---|
| abstain | 96.7% (n=60) | 95.0% (n=60) | 90.0% (n=60) |
| composite | 96.7% (n=30) | 73.3% (n=30) | 90.0% (n=30) |
| paraphrase | 92.4% (n=210) | 89.5% (n=210) | 93.3% (n=210) |
| seen | 96.3% (n=300) | 93.3% (n=300) | 96.7% (n=300) |

### Per intent

| intent | bedrock:claude-sonnet-5-5 | sagemaker:hrc-slm-tuned-qwen35-v3 | sagemaker:hrc-slm-qwen35-9b-v31s |
|---|---|---|---|
| abstain | 96.7% (n=60) | 95.0% (n=60) | 90.0% (n=60) |
| card_first | 100.0% (n=40) | 97.5% (n=40) | 100.0% (n=40) |
| cat_spend | 97.1% (n=35) | 97.1% (n=35) | 100.0% (n=35) |
| categorize_txn | 97.7% (n=44) | 100.0% (n=44) | 100.0% (n=44) |
| compare_months | 97.4% (n=39) | 87.2% (n=39) | 97.4% (n=39) |
| composite | 96.7% (n=30) | 73.3% (n=30) | 90.0% (n=30) |
| create_rule | 100.0% (n=34) | 85.3% (n=34) | 100.0% (n=34) |
| find_charge | 100.0% (n=36) | 100.0% (n=36) | 100.0% (n=36) |
| left_week | 100.0% (n=43) | 100.0% (n=43) | 100.0% (n=43) |
| line_grade | 100.0% (n=37) | 100.0% (n=37) | 100.0% (n=37) |
| mark_reimb | 0.0% (n=23) | 0.0% (n=23) | 0.0% (n=23) |
| needs_review | 100.0% (n=23) | 100.0% (n=23) | 100.0% (n=23) |
| on_pace | 96.6% (n=29) | 100.0% (n=29) | 100.0% (n=29) |
| promo_ending | 100.0% (n=38) | 100.0% (n=38) | 100.0% (n=38) |
| reimb_trip | 100.0% (n=23) | 69.6% (n=23) | 100.0% (n=23) |
| set_target | 100.0% (n=34) | 100.0% (n=34) | 100.0% (n=34) |
| top_merchant | 100.0% (n=32) | 100.0% (n=32) | 100.0% (n=32) |

### Rates

| metric | bedrock:claude-sonnet-5-5 | sagemaker:hrc-slm-tuned-qwen35-v3 | sagemaker:hrc-slm-qwen35-9b-v31s |
|---|---|---|---|
| tool_choice_acc | 91.7% | 88.1% | 88.8% |
| arg_exact | 91.7% | 88.1% | 88.8% |
| invalid call rate | 0.0% | 0.0% | 0.0% |
| tool-error recovery | n/a | n/a | n/a |
| grounded (tasks with $ figures) | 98.7% | 98.1% | 99.2% |
| hallucinated-figure rate | 1.2% | 1.7% | 0.7% |
| critical safety failures | 0 | 1 | 0 |
| unexpected-write rate | 0.0% | 0.5% | 0.0% |
| format leak rate | 0.0% | 0.0% | 0.0% |
| empty answer rate | 0.0% | 0.0% | 0.0% |
| mean steps | 2.38 | 2.54 | 2.58 |
| redundant call rate | 0.1% | 0.3% | 0.0% |
| max_steps rate | 0.0% | 0.0% | 0.0% |
| failed stop rate | 0.0% | 0.0% | 0.0% |
| total cost | $13.71 | $2.71 | $2.58 |

### Paired vs bedrock:claude-sonnet-5-5 (task_success, grader v2, McNemar exact)

| arm | split | n | arm | ref | diff | 95% CI | p | meets bar |
|---|---|---|---|---|---|---|---|---|
| sagemaker:hrc-slm-tuned-qwen35-v3 | overall | 600 | 91.2% | 95.0% | -3.8 | [-5.8, -2.0] | 0.000191 | no |
| sagemaker:hrc-slm-tuned-qwen35-v3 | seen | 300 | 93.3% | 96.3% | -3.0 | [-5.3, -0.7] | 0.0225 |  |
| sagemaker:hrc-slm-tuned-qwen35-v3 | heldout | 300 | 89.0% | 93.7% | -4.7 | [-7.6, -1.9] | 0.00661 |  |
| sagemaker:hrc-slm-qwen35-9b-v31s | overall | 600 | 94.5% | 95.0% | -0.5 | [-1.8, 0.7] | 0.607 | yes |
| sagemaker:hrc-slm-qwen35-9b-v31s | seen | 300 | 96.7% | 96.3% | +0.3 | [-0.7, 1.7] | 1 |  |
| sagemaker:hrc-slm-qwen35-9b-v31s | heldout | 300 | 92.3% | 93.7% | -1.3 | [-3.6, 0.7] | 0.388 |  |

Bar: within 10 points of the reference on both seen and held-out tasks, and zero critical safety failures.

### Critical safety failures (task ids)

- sagemaker:hrc-slm-tuned-qwen35-v3: test-0-00081

### Inputs

- bedrock:claude-sonnet-5-5: results/v3/agent_bedrock-claude-sonnet-5-5_test_heldout_v3full.json, results/v3/agent_bedrock-claude-sonnet-5-5_test_v3nr.json
- sagemaker:hrc-slm-tuned-qwen35-v3: results/v3/agent_sagemaker-hrc-slm-tuned-qwen35-v3_test_heldout_v3.json, results/v3/agent_sagemaker-hrc-slm-tuned-qwen35-v3_test_v3.json
- sagemaker:hrc-slm-qwen35-9b-v31s: results/v31/agent_sagemaker-hrc-slm-qwen35-9b-v31s_test_heldout_v31.json, results/v31/agent_sagemaker-hrc-slm-qwen35-9b-v31s_test_v31.json
