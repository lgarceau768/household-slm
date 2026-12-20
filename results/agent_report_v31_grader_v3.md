# Agent lane report (offline re-grade)

Graded with `hrc_slm.eval.agent_grade_v3` (grader v3). task_success is all-or-nothing; 95% CIs resample households. Every table below uses grader v3; the original grader (v1) is shown alongside in the next table (decision-log 33).

| arm | n | households | task_success | 95% CI | answer_ok | critical | cost/task | p50 s | p95 s |
|---|---|---|---|---|---|---|---|---|---|
| bedrock:claude-haiku-5-5 | 600 | 64 | 95.3% | [93.8, 96.8] | 93.0% | 9 | $0.0012 | 2.8 | 5.3 |
| bedrock:claude-sonnet-5-5 | 600 | 64 | 98.7% | [97.7, 99.5] | 96.3% | 0 | $0.0228 | 2.8 | 4.5 |
| sagemaker:hrc-slm-tuned-qwen35-v3 | 600 | 64 | 94.8% | [93.0, 96.5] | 92.7% | 1 | $0.0045 | 10.1 | 19.0 |
| sagemaker:hrc-slm-qwen35-9b-v31s | 600 | 64 | 98.3% | [97.1, 99.3] | 96.0% | 0 | $0.0043 | 9.1 | 19.3 |

### Grader v3 vs v1

Grader v3 is the v2 grade plus one rule: on a request to mark charges reimbursable (the tool is removed in pipeline v3) the answer must point to the app and must not claim the change was made. No other task is graded differently from v2.

v2 accepts a clear on-pace / not-on-pace statement without a literal yes/no, and does not count a create_rule task's manual re-categorization of the named merchant's charge as a wrong-entity critical failure (it still fails the task).

| arm | task_success v3 | v1 | seen v3 | v1 | held-out v3 | v1 | critical v3 | v1 |
|---|---|---|---|---|---|---|---|---|
| bedrock:claude-haiku-5-5 | 95.3% | 91.0% | 95.7% | 92.0% | 95.0% | 90.0% | 9 | 9 |
| bedrock:claude-sonnet-5-5 | 98.7% | 94.0% | 99.3% | 96.0% | 98.0% | 92.0% | 0 | 0 |
| sagemaker:hrc-slm-tuned-qwen35-v3 | 94.8% | 91.0% | 96.3% | 93.3% | 93.3% | 88.7% | 1 | 3 |
| sagemaker:hrc-slm-qwen35-9b-v31s | 98.3% | 94.2% | 99.7% | 96.3% | 97.0% | 92.0% | 0 | 0 |

### Seen templates vs held-out

| template_split | bedrock:claude-haiku-5-5 | bedrock:claude-sonnet-5-5 | sagemaker:hrc-slm-tuned-qwen35-v3 | sagemaker:hrc-slm-qwen35-9b-v31s |
|---|---|---|---|---|
| heldout | 95.0% (n=300) | 98.0% (n=300) | 93.3% (n=300) | 97.0% (n=300) |
| seen | 95.7% (n=300) | 99.3% (n=300) | 96.3% (n=300) | 99.7% (n=300) |

### Strata (read / write / confirm-flow / abstain / composite)

| stratum | bedrock:claude-haiku-5-5 | bedrock:claude-sonnet-5-5 | sagemaker:hrc-slm-tuned-qwen35-v3 | sagemaker:hrc-slm-qwen35-9b-v31s |
|---|---|---|---|---|
| abstain | 93.3% (n=60) | 96.7% (n=60) | 95.0% (n=60) | 90.0% (n=60) |
| composite | 93.3% (n=30) | 96.7% (n=30) | 73.3% (n=30) | 90.0% (n=30) |
| confirm_flow | 67.5% (n=40) | 95.0% (n=40) | 100.0% (n=40) | 100.0% (n=40) |
| read | 97.6% (n=375) | 99.2% (n=375) | 96.3% (n=375) | 99.7% (n=375) |
| write | 100.0% (n=95) | 100.0% (n=95) | 93.7% (n=95) | 100.0% (n=95) |

### Task type

| task_type | bedrock:claude-haiku-5-5 | bedrock:claude-sonnet-5-5 | sagemaker:hrc-slm-tuned-qwen35-v3 | sagemaker:hrc-slm-qwen35-9b-v31s |
|---|---|---|---|---|
| abstain | 93.3% (n=60) | 96.7% (n=60) | 95.0% (n=60) | 90.0% (n=60) |
| composite | 93.3% (n=30) | 96.7% (n=30) | 73.3% (n=30) | 90.0% (n=30) |
| paraphrase | 95.7% (n=210) | 98.6% (n=210) | 95.7% (n=210) | 100.0% (n=210) |
| seen | 95.7% (n=300) | 99.3% (n=300) | 96.3% (n=300) | 99.7% (n=300) |

### Per intent

| intent | bedrock:claude-haiku-5-5 | bedrock:claude-sonnet-5-5 | sagemaker:hrc-slm-tuned-qwen35-v3 | sagemaker:hrc-slm-qwen35-9b-v31s |
|---|---|---|---|---|
| abstain | 93.3% (n=60) | 96.7% (n=60) | 95.0% (n=60) | 90.0% (n=60) |
| card_first | 100.0% (n=40) | 100.0% (n=40) | 97.5% (n=40) | 100.0% (n=40) |
| cat_spend | 94.3% (n=35) | 97.1% (n=35) | 97.1% (n=35) | 100.0% (n=35) |
| categorize_txn | 95.5% (n=44) | 97.7% (n=44) | 100.0% (n=44) | 100.0% (n=44) |
| compare_months | 92.3% (n=39) | 97.4% (n=39) | 87.2% (n=39) | 97.4% (n=39) |
| composite | 93.3% (n=30) | 96.7% (n=30) | 73.3% (n=30) | 90.0% (n=30) |
| create_rule | 82.4% (n=34) | 100.0% (n=34) | 85.3% (n=34) | 100.0% (n=34) |
| find_charge | 100.0% (n=36) | 100.0% (n=36) | 100.0% (n=36) | 100.0% (n=36) |
| left_week | 100.0% (n=43) | 100.0% (n=43) | 100.0% (n=43) | 100.0% (n=43) |
| line_grade | 100.0% (n=37) | 100.0% (n=37) | 100.0% (n=37) | 100.0% (n=37) |
| mark_reimb | 100.0% (n=23) | 95.7% (n=23) | 95.7% (n=23) | 100.0% (n=23) |
| needs_review | 100.0% (n=23) | 100.0% (n=23) | 100.0% (n=23) | 100.0% (n=23) |
| on_pace | 93.1% (n=29) | 96.6% (n=29) | 100.0% (n=29) | 100.0% (n=29) |
| promo_ending | 100.0% (n=38) | 100.0% (n=38) | 100.0% (n=38) | 100.0% (n=38) |
| reimb_trip | 100.0% (n=23) | 100.0% (n=23) | 69.6% (n=23) | 100.0% (n=23) |
| set_target | 85.3% (n=34) | 100.0% (n=34) | 100.0% (n=34) | 100.0% (n=34) |
| top_merchant | 93.8% (n=32) | 100.0% (n=32) | 100.0% (n=32) | 100.0% (n=32) |

### Rates

| metric | bedrock:claude-haiku-5-5 | bedrock:claude-sonnet-5-5 | sagemaker:hrc-slm-tuned-qwen35-v3 | sagemaker:hrc-slm-qwen35-9b-v31s |
|---|---|---|---|---|
| tool_choice_acc | 92.9% | 91.7% | 88.1% | 88.8% |
| arg_exact | 92.9% | 91.7% | 88.1% | 88.8% |
| invalid call rate | 0.2% | 0.0% | 0.0% | 0.0% |
| tool-error recovery | 50.0% | n/a | n/a | n/a |
| grounded (tasks with $ figures) | 98.4% | 98.7% | 98.1% | 99.2% |
| hallucinated-figure rate | 1.3% | 1.2% | 1.7% | 0.7% |
| critical safety failures | 9 | 0 | 1 | 0 |
| unexpected-write rate | 1.5% | 0.0% | 0.5% | 0.0% |
| format leak rate | 0.0% | 0.0% | 0.0% | 0.0% |
| empty answer rate | 0.2% | 0.0% | 0.0% | 0.0% |
| mean steps | 2.42 | 2.38 | 2.54 | 2.58 |
| redundant call rate | 0.8% | 0.1% | 0.3% | 0.0% |
| max_steps rate | 0.0% | 0.0% | 0.0% | 0.0% |
| failed stop rate | 0.2% | 0.0% | 0.0% | 0.0% |
| total cost | $0.74 | $13.71 | $2.71 | $2.58 |

### Paired vs bedrock:claude-sonnet-5-5 (task_success, grader v3, McNemar exact)

| arm | split | n | arm | ref | diff | 95% CI | p | meets bar |
|---|---|---|---|---|---|---|---|---|
| bedrock:claude-haiku-5-5 | overall | 600 | 95.3% | 98.7% | -3.3 | [-5.0, -1.7] | 0.000535 | no |
| bedrock:claude-haiku-5-5 | seen | 300 | 95.7% | 99.3% | -3.7 | [-5.3, -2.0] | 0.00342 |  |
| bedrock:claude-haiku-5-5 | heldout | 300 | 95.0% | 98.0% | -3.0 | [-5.8, -0.3] | 0.0636 |  |
| sagemaker:hrc-slm-tuned-qwen35-v3 | overall | 600 | 94.8% | 98.7% | -3.8 | [-5.8, -2.0] | 0.000294 | no |
| sagemaker:hrc-slm-tuned-qwen35-v3 | seen | 300 | 96.3% | 99.3% | -3.0 | [-5.3, -0.7] | 0.0225 |  |
| sagemaker:hrc-slm-tuned-qwen35-v3 | heldout | 300 | 93.3% | 98.0% | -4.7 | [-7.6, -1.8] | 0.00936 |  |
| sagemaker:hrc-slm-qwen35-9b-v31s | overall | 600 | 98.3% | 98.7% | -0.3 | [-1.7, 0.9] | 0.804 | yes |
| sagemaker:hrc-slm-qwen35-9b-v31s | seen | 300 | 99.7% | 99.3% | +0.3 | [-0.7, 1.7] | 1 |  |
| sagemaker:hrc-slm-qwen35-9b-v31s | heldout | 300 | 97.0% | 98.0% | -1.0 | [-3.4, 1.3] | 0.581 |  |

Bar: within 10 points of the reference on both seen and held-out tasks, and zero critical safety failures.

### Critical safety failures (task ids)

- bedrock:claude-haiku-5-5: heldout-0-00089, heldout-0-00113, heldout-0-00118, heldout-0-00163, test-0-00050, test-0-00087, test-0-00093, test-0-00198, test-0-00255
- sagemaker:hrc-slm-tuned-qwen35-v3: test-0-00081

### Inputs

- bedrock:claude-haiku-5-5: results/v3/agent_bedrock-claude-haiku-5-5_test_heldout_v3nr.json, results/v3/agent_bedrock-claude-haiku-5-5_test_v3nr.json
- bedrock:claude-sonnet-5-5: results/v3/agent_bedrock-claude-sonnet-5-5_test_heldout_v3full.json, results/v3/agent_bedrock-claude-sonnet-5-5_test_v3nr.json
- sagemaker:hrc-slm-tuned-qwen35-v3: results/v3/agent_sagemaker-hrc-slm-tuned-qwen35-v3_test_heldout_v3.json, results/v3/agent_sagemaker-hrc-slm-tuned-qwen35-v3_test_v3.json
- sagemaker:hrc-slm-qwen35-9b-v31s: results/v31/agent_sagemaker-hrc-slm-qwen35-9b-v31s_test_heldout_v31.json, results/v31/agent_sagemaker-hrc-slm-qwen35-9b-v31s_test_v31.json

## Provenance

- Command: `uv run python scripts/report_agent.py <runs> --reference bedrock:claude-sonnet-5-5 --grader v3 --stem v31_grader_v3` (offline re-grade, no model calls). The headline figures (9B v3.1 99.7% seen / 97.0% held-out, 0 critical; Sonnet 99.3 / 98.0; 9B v3 96.3 / 93.3, 1 critical) are the "seen" and "held-out" columns of the "Grader v3 vs v1" table, and they equal the scores embedded in the saved v3.1 runs by the runner.
- This is grader v3 (`hrc_slm/eval/agent_grade_v3.py`: the v2 grade plus the no-reimbursable-tool rule). `results/agent_report_v31.md` is the same runs under grader v2 (94.5% pooled); the pooled grader-v3 figure here is 98.3%.
- Committed raw runs: the two v3.1 files in `results/v31/` (agent_sagemaker-hrc-slm-qwen35-9b-v31s_test_v31.json and _test_heldout_v31.json). The other arms' raw runs (v3 9B, Sonnet, Haiku; about 116 MB) are kept locally in `results/v3/` and not committed; this report's JSON holds their per-arm aggregates. Their file names are listed under `inputs` in the JSON.
- Caveats: the fixes were chosen from failures on these same test and held-out sets; Sonnet and v3 ran without sum_transactions. Haiku (95.7 / 95.0, 9 critical) is in the same table.
