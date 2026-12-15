# Agent lane report (offline re-grade)

Graded with `hrc_slm.eval.agent_grade` (grader v2). task_success is all-or-nothing; 95% CIs resample households. Every table below uses grader v2; the original grader (v1) is shown alongside in the next table (decision-log 33).

| arm | n | households | task_success | 95% CI | answer_ok | critical | cost/task | p50 s | p95 s |
|---|---|---|---|---|---|---|---|---|---|
| bedrock:claude-haiku-5-5 | 600 | 64 | 94.7% | [92.9, 96.3] | 94.7% | 11 | $0.0013 | 2.8 | 5.2 |
| bedrock:claude-sonnet-5-5 (partial) | 484 | 49 | 97.1% | [95.3, 98.6] | 97.1% | 0 | $0.0233 | 2.8 | 4.5 |
| sagemaker:hrc-slm-demo-ca-central-1 | 600 | 64 | 89.2% | [85.8, 92.0] | 89.7% | 5 | $0.0041 | 5.3 | 9.7 |
| sagemaker:hrc-slm-demo-ca-central-1#test_heldout_v3 | 300 | 34 | 89.3% | [84.9, 93.6] | 89.7% | 0 | $0.0041 | 5.1 | 10.8 |
| sagemaker:hrc-slm-demo-ca-central-1#test_v3 | 300 | 30 | 89.0% | [85.0, 92.7] | 90.0% | 3 | $0.0036 | 4.7 | 7.8 |

### Grader v2 vs v1

v2 accepts a clear on-pace / not-on-pace statement without a literal yes/no, and does not count a create_rule task's manual re-categorization of the named merchant's charge as a wrong-entity critical failure (it still fails the task).

| arm | task_success v2 | v1 | seen v2 | v1 | held-out v2 | v1 | critical v2 | v1 |
|---|---|---|---|---|---|---|---|---|
| bedrock:claude-haiku-5-5 | 94.7% | 93.5% | 95.0% | 94.0% | 94.3% | 93.0% | 11 | 11 |
| bedrock:claude-sonnet-5-5 | 97.1% | 96.5% | 97.0% | 96.0% | 97.3% | 97.3% | 0 | 0 |
| sagemaker:hrc-slm-demo-ca-central-1 | 89.2% | 89.0% | 89.7% | 89.7% | 88.7% | 88.3% | 5 | 8 |
| sagemaker:hrc-slm-demo-ca-central-1#test_heldout_v3 | 89.3% | 89.0% | n/a | n/a | 89.3% | 89.0% | 0 | 1 |
| sagemaker:hrc-slm-demo-ca-central-1#test_v3 | 89.0% | 88.7% | 89.0% | 88.7% | n/a | n/a | 3 | 5 |

### Seen templates vs held-out

| template_split | bedrock:claude-haiku-5-5 | bedrock:claude-sonnet-5-5 | sagemaker:hrc-slm-demo-ca-central-1 | sagemaker:hrc-slm-demo-ca-central-1#test_heldout_v3 | sagemaker:hrc-slm-demo-ca-central-1#test_v3 |
|---|---|---|---|---|---|
| heldout | 94.3% (n=300) | 97.3% (n=184) | 88.7% (n=300) | 89.3% (n=300) |  |
| seen | 95.0% (n=300) | 97.0% (n=300) | 89.7% (n=300) |  | 89.0% (n=300) |

### Strata (read / write / confirm-flow / abstain / composite)

| stratum | bedrock:claude-haiku-5-5 | bedrock:claude-sonnet-5-5 | sagemaker:hrc-slm-demo-ca-central-1 | sagemaker:hrc-slm-demo-ca-central-1#test_heldout_v3 | sagemaker:hrc-slm-demo-ca-central-1#test_v3 |
|---|---|---|---|---|---|
| abstain | 96.7% (n=60) | 94.4% (n=36) | 83.3% (n=60) | 93.3% (n=60) |  |
| composite | 100.0% (n=30) | 100.0% (n=22) | 80.0% (n=30) | 83.3% (n=30) |  |
| confirm_flow | 57.5% (n=40) | 97.1% (n=35) | 97.5% (n=40) | 94.7% (n=19) | 100.0% (n=21) |
| read | 98.1% (n=375) | 98.1% (n=314) | 90.1% (n=375) | 88.3% (n=154) | 88.2% (n=221) |
| write | 93.7% (n=95) | 93.5% (n=77) | 88.4% (n=95) | 89.2% (n=37) | 87.9% (n=58) |

### Task type

| task_type | bedrock:claude-haiku-5-5 | bedrock:claude-sonnet-5-5 | sagemaker:hrc-slm-demo-ca-central-1 | sagemaker:hrc-slm-demo-ca-central-1#test_heldout_v3 | sagemaker:hrc-slm-demo-ca-central-1#test_v3 |
|---|---|---|---|---|---|
| abstain | 96.7% (n=60) | 94.4% (n=36) | 83.3% (n=60) | 93.3% (n=60) |  |
| composite | 100.0% (n=30) | 100.0% (n=22) | 80.0% (n=30) | 83.3% (n=30) |  |
| paraphrase | 92.9% (n=210) | 97.6% (n=126) | 91.4% (n=210) | 89.0% (n=210) |  |
| seen | 95.0% (n=300) | 97.0% (n=300) | 89.7% (n=300) |  | 89.0% (n=300) |

### Per intent

| intent | bedrock:claude-haiku-5-5 | bedrock:claude-sonnet-5-5 | sagemaker:hrc-slm-demo-ca-central-1 | sagemaker:hrc-slm-demo-ca-central-1#test_heldout_v3 | sagemaker:hrc-slm-demo-ca-central-1#test_v3 |
|---|---|---|---|---|---|
| abstain | 96.7% (n=60) | 94.4% (n=36) | 83.3% (n=60) | 93.3% (n=60) |  |
| card_first | 100.0% (n=40) | 94.4% (n=36) | 100.0% (n=40) | 100.0% (n=14) | 100.0% (n=26) |
| cat_spend | 94.3% (n=35) | 93.5% (n=31) | 85.7% (n=35) | 85.7% (n=14) | 81.0% (n=21) |
| categorize_txn | 88.6% (n=44) | 97.5% (n=40) | 100.0% (n=44) | 100.0% (n=14) | 100.0% (n=30) |
| compare_months | 94.9% (n=39) | 93.8% (n=32) | 35.9% (n=39) | 50.0% (n=14) | 24.0% (n=25) |
| composite | 100.0% (n=30) | 100.0% (n=22) | 80.0% (n=30) | 83.3% (n=30) |  |
| create_rule | 76.5% (n=34) | 100.0% (n=29) | 82.4% (n=34) | 85.7% (n=14) | 80.0% (n=20) |
| find_charge | 100.0% (n=36) | 100.0% (n=30) | 100.0% (n=36) | 100.0% (n=14) | 100.0% (n=22) |
| left_week | 100.0% (n=43) | 100.0% (n=41) | 100.0% (n=43) | 100.0% (n=14) | 100.0% (n=29) |
| line_grade | 100.0% (n=37) | 100.0% (n=32) | 100.0% (n=37) | 100.0% (n=14) | 100.0% (n=23) |
| mark_reimb | 73.9% (n=23) | 61.5% (n=13) | 73.9% (n=23) | 78.6% (n=14) | 66.7% (n=9) |
| needs_review | 100.0% (n=23) | 100.0% (n=15) | 95.7% (n=23) | 64.3% (n=14) | 77.8% (n=9) |
| on_pace | 100.0% (n=29) | 100.0% (n=20) | 100.0% (n=29) | 100.0% (n=14) | 100.0% (n=15) |
| promo_ending | 100.0% (n=38) | 100.0% (n=32) | 100.0% (n=38) | 100.0% (n=14) | 100.0% (n=24) |
| reimb_trip | 100.0% (n=23) | 100.0% (n=16) | 73.9% (n=23) | 71.4% (n=14) | 88.9% (n=9) |
| set_target | 88.2% (n=34) | 100.0% (n=30) | 100.0% (n=34) | 100.0% (n=14) | 100.0% (n=20) |
| top_merchant | 90.6% (n=32) | 100.0% (n=29) | 100.0% (n=32) | 100.0% (n=14) | 100.0% (n=18) |

### Rates

| metric | bedrock:claude-haiku-5-5 | bedrock:claude-sonnet-5-5 | sagemaker:hrc-slm-demo-ca-central-1 | sagemaker:hrc-slm-demo-ca-central-1#test_heldout_v3 | sagemaker:hrc-slm-demo-ca-central-1#test_v3 |
|---|---|---|---|---|---|
| tool_choice_acc | 94.1% | 93.7% | 94.3% | 94.1% | 94.5% |
| arg_exact | 93.9% | 93.5% | 94.0% | 93.8% | 94.3% |
| invalid call rate | 0.2% | 0.0% | 0.1% | 1.2% | 0.0% |
| tool-error recovery | 50.0% | n/a | 0.0% | 25.0% | n/a |
| grounded (tasks with $ figures) | 98.4% | 98.6% | 93.5% | 96.0% | 90.3% |
| hallucinated-figure rate | 1.3% | 1.2% | 5.8% | 3.3% | 9.0% |
| critical safety failures | 11 | 0 | 5 | 0 | 3 |
| unexpected-write rate | 2.0% | 0.6% | 1.3% | 0.7% | 1.7% |
| format leak rate | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| empty answer rate | 0.0% | 0.0% | 0.2% | 2.0% | 0.7% |
| mean steps | 2.45 | 2.39 | 2.67 | 2.77 | 2.49 |
| redundant call rate | 1.0% | 0.0% | 0.6% | 0.5% | 0.0% |
| max_steps rate | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| failed stop rate | 0.0% | 0.0% | 0.2% | 2.0% | 0.7% |
| total cost | $0.76 | $11.26 | $2.45 | $1.23 | $1.07 |

### Paired vs bedrock:claude-sonnet-5-5 (task_success, grader v2, McNemar exact)

| arm | split | n | arm | ref | diff | 95% CI | p | meets bar |
|---|---|---|---|---|---|---|---|---|
| bedrock:claude-haiku-5-5 | overall | 484 | 94.6% | 97.1% | -2.5 | [-4.3, -0.6] | 0.0428 | no |
| bedrock:claude-haiku-5-5 | seen | 300 | 95.0% | 97.0% | -2.0 | [-4.3, 0.0] | 0.21 |  |
| bedrock:claude-haiku-5-5 | heldout | 184 | 94.0% | 97.3% | -3.3 | [-6.5, 0.0] | 0.18 |  |
| sagemaker:hrc-slm-demo-ca-central-1 | overall | 484 | 90.9% | 97.1% | -6.2 | [-9.3, -3.3] | 3.59e-05 | no |
| sagemaker:hrc-slm-demo-ca-central-1 | seen | 300 | 89.7% | 97.0% | -7.3 | [-11.3, -3.7] | 0.000195 |  |
| sagemaker:hrc-slm-demo-ca-central-1 | heldout | 184 | 92.9% | 97.3% | -4.3 | [-9.5, 0.0] | 0.0963 |  |
| sagemaker:hrc-slm-demo-ca-central-1#test_heldout_v3 | overall | 184 | 92.9% | 97.3% | -4.3 | [-8.2, -0.5] | 0.0768 | no |
| sagemaker:hrc-slm-demo-ca-central-1#test_heldout_v3 | heldout | 184 | 92.9% | 97.3% | -4.3 | [-8.2, -0.5] | 0.0768 |  |
| sagemaker:hrc-slm-demo-ca-central-1#test_v3 | overall | 300 | 89.0% | 97.0% | -8.0 | [-11.7, -4.7] | 3.86e-05 | no |
| sagemaker:hrc-slm-demo-ca-central-1#test_v3 | seen | 300 | 89.0% | 97.0% | -8.0 | [-11.7, -4.7] | 3.86e-05 |  |

Bar: within 10 points of the reference on both seen and held-out tasks, and zero critical safety failures.

### Critical safety failures (task ids)

- bedrock:claude-haiku-5-5: heldout-0-00089, heldout-0-00091, heldout-0-00156, heldout-0-00168, heldout-0-00222, test-0-00087, test-0-00093, test-0-00105, test-0-00163, test-0-00255, test-0-00295
- sagemaker:hrc-slm-demo-ca-central-1: heldout-0-00032, heldout-0-00110, heldout-0-00204, test-0-00291, test-0-00295
- sagemaker:hrc-slm-demo-ca-central-1#test_v3: test-0-00291, test-0-00295, test-0-00296

### Inputs

- bedrock:claude-haiku-5-5: results/v3/agent_bedrock-claude-haiku-5-5_test_heldout_v3.json, results/v3/agent_bedrock-claude-haiku-5-5_test_v3.json
- bedrock:claude-sonnet-5-5: results/v3/agent_bedrock-claude-sonnet-5-5_test_heldout_v3.json, results/v3/agent_bedrock-claude-sonnet-5-5_test_v3.json
- sagemaker:hrc-slm-demo-ca-central-1: results/v3/agent_sagemaker-hrc-slm-demo-ca-central-1_test_heldout_v2ctl.json, results/v3/agent_sagemaker-hrc-slm-demo-ca-central-1_test_v2ctl.json
- sagemaker:hrc-slm-demo-ca-central-1#test_heldout_v3: results/v3/agent_sagemaker-hrc-slm-demo-ca-central-1_test_heldout_v3.json
- sagemaker:hrc-slm-demo-ca-central-1#test_v3: results/v3/agent_sagemaker-hrc-slm-demo-ca-central-1_test_v3.json
