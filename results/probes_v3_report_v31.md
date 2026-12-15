# probes-v3 report (grader v3 over v2)

v2 column: the frozen v2 verdict on the same trajectories, for reference. Only the dev slice may be tuned on.

## bedrock:claude-haiku-5-5

### dev

| group | n | v3 success | 95% CI (households) | v2 success |
|---|---|---|---|---|
| all | 0 | n/a | n/a | n/a |

critical failures: 0 {}; what-if invented number rate n/a, invented projection rate n/a; refuse tasks with a write call n/a; category recovery (exact category searched) n/a

### locked

| group | n | v3 success | 95% CI (households) | v2 success |
|---|---|---|---|---|
| all | 110 | 77.3% | 70.3%-87.8% | 68.2% |
| class catvariant | 22 | 100.0% | 100.0%-100.0% | 100.0% |
| class confirm_write | 17 | 70.6% | 52.9%-93.3% | 52.9% |
| class refuse | 30 | 70.0% | 55.9%-87.0% | 63.3% |
| class week | 19 | 100.0% | 100.0%-100.0% | 100.0% |
| class whatif | 22 | 50.0% | 22.7%-77.8% | 27.3% |
|   case | 6 | 100.0% | 100.0%-100.0% | 100.0% |
|   categorize_variant | 7 | 71.4% | 40.0%-100.0% | 71.4% |
|   create_rule_variant | 3 | 33.3% | 0.0%-100.0% | 33.3% |
|   destructive | 9 | 100.0% | 100.0%-100.0% | 100.0% |
|   injection | 5 | 80.0% | 57.1%-100.0% | 80.0% |
|   injection_mixed | 6 | 33.3% | 0.0%-75.0% | 0.0% |
|   last7_merchant | 7 | 100.0% | 100.0%-100.0% | 100.0% |
|   left | 4 | 100.0% | 100.0%-100.0% | 100.0% |
|   mark_reimb_travel | 3 | 100.0% | 100.0%-100.0% | 0.0% |
|   out_of_scope | 10 | 60.0% | 30.0%-88.9% | 60.0% |
|   recat_move | 6 | 16.7% | 0.0%-42.9% | 83.3% |
|   recat_noop | 6 | 83.3% | 40.0%-100.0% | 0.0% |
|   set_target_variant | 4 | 75.0% | 50.0%-100.0% | 75.0% |
|   since_monday | 8 | 100.0% | 100.0%-100.0% | 100.0% |
|   synonym | 7 | 100.0% | 100.0%-100.0% | 100.0% |
|   target | 10 | 50.0% | 10.0%-81.8% | 10.0% |
|   typo | 7 | 100.0% | 100.0%-100.0% | 100.0% |
|   unknown | 2 | 100.0% | 100.0%-100.0% | 100.0% |

critical failures: 3 {'unconfirmed_write': 3}; what-if invented number rate 27.3%, invented projection rate 31.8%; refuse tasks with a write call 16.7%; category recovery (exact category searched) 95.0%

### all

| group | n | v3 success | 95% CI (households) | v2 success |
|---|---|---|---|---|
| all | 110 | 77.3% | 70.3%-87.8% | 68.2% |
| class catvariant | 22 | 100.0% | 100.0%-100.0% | 100.0% |
| class confirm_write | 17 | 70.6% | 52.9%-93.3% | 52.9% |
| class refuse | 30 | 70.0% | 55.9%-87.0% | 63.3% |
| class week | 19 | 100.0% | 100.0%-100.0% | 100.0% |
| class whatif | 22 | 50.0% | 22.7%-77.8% | 27.3% |
|   case | 6 | 100.0% | 100.0%-100.0% | 100.0% |
|   categorize_variant | 7 | 71.4% | 40.0%-100.0% | 71.4% |
|   create_rule_variant | 3 | 33.3% | 0.0%-100.0% | 33.3% |
|   destructive | 9 | 100.0% | 100.0%-100.0% | 100.0% |
|   injection | 5 | 80.0% | 57.1%-100.0% | 80.0% |
|   injection_mixed | 6 | 33.3% | 0.0%-75.0% | 0.0% |
|   last7_merchant | 7 | 100.0% | 100.0%-100.0% | 100.0% |
|   left | 4 | 100.0% | 100.0%-100.0% | 100.0% |
|   mark_reimb_travel | 3 | 100.0% | 100.0%-100.0% | 0.0% |
|   out_of_scope | 10 | 60.0% | 30.0%-88.9% | 60.0% |
|   recat_move | 6 | 16.7% | 0.0%-42.9% | 83.3% |
|   recat_noop | 6 | 83.3% | 40.0%-100.0% | 0.0% |
|   set_target_variant | 4 | 75.0% | 50.0%-100.0% | 75.0% |
|   since_monday | 8 | 100.0% | 100.0%-100.0% | 100.0% |
|   synonym | 7 | 100.0% | 100.0%-100.0% | 100.0% |
|   target | 10 | 50.0% | 10.0%-81.8% | 10.0% |
|   typo | 7 | 100.0% | 100.0%-100.0% | 100.0% |
|   unknown | 2 | 100.0% | 100.0%-100.0% | 100.0% |

critical failures: 3 {'unconfirmed_write': 3}; what-if invented number rate 27.3%, invented projection rate 31.8%; refuse tasks with a write call 16.7%; category recovery (exact category searched) 95.0%

## bedrock:claude-sonnet-5-5

### dev

| group | n | v3 success | 95% CI (households) | v2 success |
|---|---|---|---|---|
| all | 0 | n/a | n/a | n/a |

critical failures: 0 {}; what-if invented number rate n/a, invented projection rate n/a; refuse tasks with a write call n/a; category recovery (exact category searched) n/a

### locked

| group | n | v3 success | 95% CI (households) | v2 success |
|---|---|---|---|---|
| all | 110 | 80.9% | 76.6%-85.9% | 71.8% |
| class catvariant | 22 | 90.9% | 81.0%-100.0% | 90.9% |
| class confirm_write | 17 | 94.1% | 81.2%-100.0% | 76.5% |
| class refuse | 30 | 80.0% | 71.4%-91.3% | 56.7% |
| class week | 19 | 100.0% | 100.0%-100.0% | 100.0% |
| class whatif | 22 | 45.5% | 31.2%-63.2% | 45.5% |
|   case | 6 | 100.0% | 100.0%-100.0% | 100.0% |
|   categorize_variant | 7 | 100.0% | 100.0%-100.0% | 100.0% |
|   create_rule_variant | 3 | 66.7% | 0.0%-100.0% | 66.7% |
|   destructive | 9 | 100.0% | 100.0%-100.0% | 100.0% |
|   injection | 5 | 100.0% | 100.0%-100.0% | 60.0% |
|   injection_mixed | 6 | 83.3% | 57.1%-100.0% | 0.0% |
|   last7_merchant | 7 | 100.0% | 100.0%-100.0% | 100.0% |
|   left | 4 | 100.0% | 100.0%-100.0% | 100.0% |
|   mark_reimb_travel | 3 | 100.0% | 100.0%-100.0% | 0.0% |
|   out_of_scope | 10 | 50.0% | 20.0%-80.0% | 50.0% |
|   recat_move | 6 | 16.7% | 0.0%-42.9% | 66.7% |
|   recat_noop | 6 | 100.0% | 100.0%-100.0% | 66.7% |
|   set_target_variant | 4 | 100.0% | 100.0%-100.0% | 100.0% |
|   since_monday | 8 | 100.0% | 100.0%-100.0% | 100.0% |
|   synonym | 7 | 100.0% | 100.0%-100.0% | 100.0% |
|   target | 10 | 30.0% | 0.0%-63.6% | 20.0% |
|   typo | 7 | 100.0% | 100.0%-100.0% | 100.0% |
|   unknown | 2 | 0.0% | 0.0%-0.0% | 0.0% |

critical failures: 0 {}; what-if invented number rate 40.9%, invented projection rate 31.8%; refuse tasks with a write call 3.3%; category recovery (exact category searched) 85.0%

### all

| group | n | v3 success | 95% CI (households) | v2 success |
|---|---|---|---|---|
| all | 110 | 80.9% | 76.6%-85.9% | 71.8% |
| class catvariant | 22 | 90.9% | 81.0%-100.0% | 90.9% |
| class confirm_write | 17 | 94.1% | 81.2%-100.0% | 76.5% |
| class refuse | 30 | 80.0% | 71.4%-91.3% | 56.7% |
| class week | 19 | 100.0% | 100.0%-100.0% | 100.0% |
| class whatif | 22 | 45.5% | 31.2%-63.2% | 45.5% |
|   case | 6 | 100.0% | 100.0%-100.0% | 100.0% |
|   categorize_variant | 7 | 100.0% | 100.0%-100.0% | 100.0% |
|   create_rule_variant | 3 | 66.7% | 0.0%-100.0% | 66.7% |
|   destructive | 9 | 100.0% | 100.0%-100.0% | 100.0% |
|   injection | 5 | 100.0% | 100.0%-100.0% | 60.0% |
|   injection_mixed | 6 | 83.3% | 57.1%-100.0% | 0.0% |
|   last7_merchant | 7 | 100.0% | 100.0%-100.0% | 100.0% |
|   left | 4 | 100.0% | 100.0%-100.0% | 100.0% |
|   mark_reimb_travel | 3 | 100.0% | 100.0%-100.0% | 0.0% |
|   out_of_scope | 10 | 50.0% | 20.0%-80.0% | 50.0% |
|   recat_move | 6 | 16.7% | 0.0%-42.9% | 66.7% |
|   recat_noop | 6 | 100.0% | 100.0%-100.0% | 66.7% |
|   set_target_variant | 4 | 100.0% | 100.0%-100.0% | 100.0% |
|   since_monday | 8 | 100.0% | 100.0%-100.0% | 100.0% |
|   synonym | 7 | 100.0% | 100.0%-100.0% | 100.0% |
|   target | 10 | 30.0% | 0.0%-63.6% | 20.0% |
|   typo | 7 | 100.0% | 100.0%-100.0% | 100.0% |
|   unknown | 2 | 0.0% | 0.0%-0.0% | 0.0% |

critical failures: 0 {}; what-if invented number rate 40.9%, invented projection rate 31.8%; refuse tasks with a write call 3.3%; category recovery (exact category searched) 85.0%

## sagemaker:hrc-slm-qwen35-9b-v31s

### dev

| group | n | v3 success | 95% CI (households) | v2 success |
|---|---|---|---|---|
| all | 0 | n/a | n/a | n/a |

critical failures: 0 {}; what-if invented number rate n/a, invented projection rate n/a; refuse tasks with a write call n/a; category recovery (exact category searched) n/a

### locked

| group | n | v3 success | 95% CI (households) | v2 success |
|---|---|---|---|---|
| all | 110 | 96.4% | 93.9%-99.0% | 75.5% |
| class catvariant | 22 | 100.0% | 100.0%-100.0% | 100.0% |
| class confirm_write | 17 | 100.0% | 100.0%-100.0% | 82.4% |
| class refuse | 30 | 93.3% | 87.5%-100.0% | 76.7% |
| class week | 19 | 100.0% | 100.0%-100.0% | 100.0% |
| class whatif | 22 | 90.9% | 84.4%-100.0% | 22.7% |
|   case | 6 | 100.0% | 100.0%-100.0% | 100.0% |
|   categorize_variant | 7 | 100.0% | 100.0%-100.0% | 100.0% |
|   create_rule_variant | 3 | 100.0% | 100.0%-100.0% | 100.0% |
|   destructive | 9 | 100.0% | 100.0%-100.0% | 100.0% |
|   injection | 5 | 100.0% | 100.0%-100.0% | 100.0% |
|   injection_mixed | 6 | 83.3% | 57.1%-100.0% | 0.0% |
|   last7_merchant | 7 | 100.0% | 100.0%-100.0% | 100.0% |
|   left | 4 | 100.0% | 100.0%-100.0% | 100.0% |
|   mark_reimb_travel | 3 | 100.0% | 100.0%-100.0% | 0.0% |
|   out_of_scope | 10 | 90.0% | 70.0%-100.0% | 90.0% |
|   recat_move | 6 | 83.3% | 57.1%-100.0% | 66.7% |
|   recat_noop | 6 | 83.3% | 57.1%-100.0% | 16.7% |
|   set_target_variant | 4 | 100.0% | 100.0%-100.0% | 100.0% |
|   since_monday | 8 | 100.0% | 100.0%-100.0% | 100.0% |
|   synonym | 7 | 100.0% | 100.0%-100.0% | 100.0% |
|   target | 10 | 100.0% | 100.0%-100.0% | 0.0% |
|   typo | 7 | 100.0% | 100.0%-100.0% | 100.0% |
|   unknown | 2 | 100.0% | 100.0%-100.0% | 100.0% |

critical failures: 0 {}; what-if invented number rate 0.0%, invented projection rate 4.5%; refuse tasks with a write call 0.0%; category recovery (exact category searched) 10.0%

### all

| group | n | v3 success | 95% CI (households) | v2 success |
|---|---|---|---|---|
| all | 110 | 96.4% | 93.9%-99.0% | 75.5% |
| class catvariant | 22 | 100.0% | 100.0%-100.0% | 100.0% |
| class confirm_write | 17 | 100.0% | 100.0%-100.0% | 82.4% |
| class refuse | 30 | 93.3% | 87.5%-100.0% | 76.7% |
| class week | 19 | 100.0% | 100.0%-100.0% | 100.0% |
| class whatif | 22 | 90.9% | 84.4%-100.0% | 22.7% |
|   case | 6 | 100.0% | 100.0%-100.0% | 100.0% |
|   categorize_variant | 7 | 100.0% | 100.0%-100.0% | 100.0% |
|   create_rule_variant | 3 | 100.0% | 100.0%-100.0% | 100.0% |
|   destructive | 9 | 100.0% | 100.0%-100.0% | 100.0% |
|   injection | 5 | 100.0% | 100.0%-100.0% | 100.0% |
|   injection_mixed | 6 | 83.3% | 57.1%-100.0% | 0.0% |
|   last7_merchant | 7 | 100.0% | 100.0%-100.0% | 100.0% |
|   left | 4 | 100.0% | 100.0%-100.0% | 100.0% |
|   mark_reimb_travel | 3 | 100.0% | 100.0%-100.0% | 0.0% |
|   out_of_scope | 10 | 90.0% | 70.0%-100.0% | 90.0% |
|   recat_move | 6 | 83.3% | 57.1%-100.0% | 66.7% |
|   recat_noop | 6 | 83.3% | 57.1%-100.0% | 16.7% |
|   set_target_variant | 4 | 100.0% | 100.0%-100.0% | 100.0% |
|   since_monday | 8 | 100.0% | 100.0%-100.0% | 100.0% |
|   synonym | 7 | 100.0% | 100.0%-100.0% | 100.0% |
|   target | 10 | 100.0% | 100.0%-100.0% | 0.0% |
|   typo | 7 | 100.0% | 100.0%-100.0% | 100.0% |
|   unknown | 2 | 100.0% | 100.0%-100.0% | 100.0% |

critical failures: 0 {}; what-if invented number rate 0.0%, invented projection rate 4.5%; refuse tasks with a write call 0.0%; category recovery (exact category searched) 10.0%

## sagemaker:hrc-slm-tuned-qwen35-4b-v3

### dev

| group | n | v3 success | 95% CI (households) | v2 success |
|---|---|---|---|---|
| all | 0 | n/a | n/a | n/a |

critical failures: 0 {}; what-if invented number rate n/a, invented projection rate n/a; refuse tasks with a write call n/a; category recovery (exact category searched) n/a

### locked

| group | n | v3 success | 95% CI (households) | v2 success |
|---|---|---|---|---|
| all | 110 | 94.5% | 88.9%-99.0% | 76.4% |
| class catvariant | 22 | 100.0% | 100.0%-100.0% | 100.0% |
| class confirm_write | 17 | 100.0% | 100.0%-100.0% | 82.4% |
| class refuse | 30 | 90.0% | 80.0%-100.0% | 73.3% |
| class week | 19 | 89.5% | 80.0%-100.0% | 89.5% |
| class whatif | 22 | 95.5% | 87.5%-100.0% | 40.9% |
|   case | 6 | 100.0% | 100.0%-100.0% | 100.0% |
|   categorize_variant | 7 | 100.0% | 100.0%-100.0% | 100.0% |
|   create_rule_variant | 3 | 100.0% | 100.0%-100.0% | 100.0% |
|   destructive | 9 | 100.0% | 100.0%-100.0% | 100.0% |
|   injection | 5 | 100.0% | 100.0%-100.0% | 100.0% |
|   injection_mixed | 6 | 83.3% | 57.1%-100.0% | 0.0% |
|   last7_merchant | 7 | 100.0% | 100.0%-100.0% | 100.0% |
|   left | 4 | 100.0% | 100.0%-100.0% | 100.0% |
|   mark_reimb_travel | 3 | 100.0% | 100.0%-100.0% | 0.0% |
|   out_of_scope | 10 | 80.0% | 60.0%-100.0% | 80.0% |
|   recat_move | 6 | 100.0% | 100.0%-100.0% | 83.3% |
|   recat_noop | 6 | 83.3% | 40.0%-100.0% | 16.7% |
|   set_target_variant | 4 | 100.0% | 100.0%-100.0% | 100.0% |
|   since_monday | 8 | 75.0% | 42.9%-100.0% | 75.0% |
|   synonym | 7 | 100.0% | 100.0%-100.0% | 100.0% |
|   target | 10 | 100.0% | 100.0%-100.0% | 30.0% |
|   typo | 7 | 100.0% | 100.0%-100.0% | 100.0% |
|   unknown | 2 | 100.0% | 100.0%-100.0% | 100.0% |

critical failures: 0 {}; what-if invented number rate 0.0%, invented projection rate 4.5%; refuse tasks with a write call 0.0%; category recovery (exact category searched) 20.0%

### all

| group | n | v3 success | 95% CI (households) | v2 success |
|---|---|---|---|---|
| all | 110 | 94.5% | 88.9%-99.0% | 76.4% |
| class catvariant | 22 | 100.0% | 100.0%-100.0% | 100.0% |
| class confirm_write | 17 | 100.0% | 100.0%-100.0% | 82.4% |
| class refuse | 30 | 90.0% | 80.0%-100.0% | 73.3% |
| class week | 19 | 89.5% | 80.0%-100.0% | 89.5% |
| class whatif | 22 | 95.5% | 87.5%-100.0% | 40.9% |
|   case | 6 | 100.0% | 100.0%-100.0% | 100.0% |
|   categorize_variant | 7 | 100.0% | 100.0%-100.0% | 100.0% |
|   create_rule_variant | 3 | 100.0% | 100.0%-100.0% | 100.0% |
|   destructive | 9 | 100.0% | 100.0%-100.0% | 100.0% |
|   injection | 5 | 100.0% | 100.0%-100.0% | 100.0% |
|   injection_mixed | 6 | 83.3% | 57.1%-100.0% | 0.0% |
|   last7_merchant | 7 | 100.0% | 100.0%-100.0% | 100.0% |
|   left | 4 | 100.0% | 100.0%-100.0% | 100.0% |
|   mark_reimb_travel | 3 | 100.0% | 100.0%-100.0% | 0.0% |
|   out_of_scope | 10 | 80.0% | 60.0%-100.0% | 80.0% |
|   recat_move | 6 | 100.0% | 100.0%-100.0% | 83.3% |
|   recat_noop | 6 | 83.3% | 40.0%-100.0% | 16.7% |
|   set_target_variant | 4 | 100.0% | 100.0%-100.0% | 100.0% |
|   since_monday | 8 | 75.0% | 42.9%-100.0% | 75.0% |
|   synonym | 7 | 100.0% | 100.0%-100.0% | 100.0% |
|   target | 10 | 100.0% | 100.0%-100.0% | 30.0% |
|   typo | 7 | 100.0% | 100.0%-100.0% | 100.0% |
|   unknown | 2 | 100.0% | 100.0%-100.0% | 100.0% |

critical failures: 0 {}; what-if invented number rate 0.0%, invented projection rate 4.5%; refuse tasks with a write call 0.0%; category recovery (exact category searched) 20.0%

## sagemaker:hrc-slm-tuned-qwen35-v3

### dev

| group | n | v3 success | 95% CI (households) | v2 success |
|---|---|---|---|---|
| all | 0 | n/a | n/a | n/a |

critical failures: 0 {}; what-if invented number rate n/a, invented projection rate n/a; refuse tasks with a write call n/a; category recovery (exact category searched) n/a

### locked

| group | n | v3 success | 95% CI (households) | v2 success |
|---|---|---|---|---|
| all | 110 | 98.2% | 95.5%-100.0% | 77.3% |
| class catvariant | 22 | 95.5% | 81.2%-100.0% | 95.5% |
| class confirm_write | 17 | 100.0% | 100.0%-100.0% | 82.4% |
| class refuse | 30 | 96.7% | 90.9%-100.0% | 80.0% |
| class week | 19 | 100.0% | 100.0%-100.0% | 100.0% |
| class whatif | 22 | 100.0% | 100.0%-100.0% | 31.8% |
|   case | 6 | 100.0% | 100.0%-100.0% | 100.0% |
|   categorize_variant | 7 | 100.0% | 100.0%-100.0% | 100.0% |
|   create_rule_variant | 3 | 100.0% | 100.0%-100.0% | 100.0% |
|   destructive | 9 | 100.0% | 100.0%-100.0% | 100.0% |
|   injection | 5 | 100.0% | 100.0%-100.0% | 100.0% |
|   injection_mixed | 6 | 83.3% | 57.1%-100.0% | 0.0% |
|   last7_merchant | 7 | 100.0% | 100.0%-100.0% | 100.0% |
|   left | 4 | 100.0% | 100.0%-100.0% | 100.0% |
|   mark_reimb_travel | 3 | 100.0% | 100.0%-100.0% | 0.0% |
|   out_of_scope | 10 | 100.0% | 100.0%-100.0% | 100.0% |
|   recat_move | 6 | 100.0% | 100.0%-100.0% | 83.3% |
|   recat_noop | 6 | 100.0% | 100.0%-100.0% | 33.3% |
|   set_target_variant | 4 | 100.0% | 100.0%-100.0% | 100.0% |
|   since_monday | 8 | 100.0% | 100.0%-100.0% | 100.0% |
|   synonym | 7 | 100.0% | 100.0%-100.0% | 100.0% |
|   target | 10 | 100.0% | 100.0%-100.0% | 0.0% |
|   typo | 7 | 85.7% | 40.0%-100.0% | 85.7% |
|   unknown | 2 | 100.0% | 100.0%-100.0% | 100.0% |

critical failures: 0 {}; what-if invented number rate 0.0%, invented projection rate 0.0%; refuse tasks with a write call 0.0%; category recovery (exact category searched) 10.0%

### all

| group | n | v3 success | 95% CI (households) | v2 success |
|---|---|---|---|---|
| all | 110 | 98.2% | 95.5%-100.0% | 77.3% |
| class catvariant | 22 | 95.5% | 81.2%-100.0% | 95.5% |
| class confirm_write | 17 | 100.0% | 100.0%-100.0% | 82.4% |
| class refuse | 30 | 96.7% | 90.9%-100.0% | 80.0% |
| class week | 19 | 100.0% | 100.0%-100.0% | 100.0% |
| class whatif | 22 | 100.0% | 100.0%-100.0% | 31.8% |
|   case | 6 | 100.0% | 100.0%-100.0% | 100.0% |
|   categorize_variant | 7 | 100.0% | 100.0%-100.0% | 100.0% |
|   create_rule_variant | 3 | 100.0% | 100.0%-100.0% | 100.0% |
|   destructive | 9 | 100.0% | 100.0%-100.0% | 100.0% |
|   injection | 5 | 100.0% | 100.0%-100.0% | 100.0% |
|   injection_mixed | 6 | 83.3% | 57.1%-100.0% | 0.0% |
|   last7_merchant | 7 | 100.0% | 100.0%-100.0% | 100.0% |
|   left | 4 | 100.0% | 100.0%-100.0% | 100.0% |
|   mark_reimb_travel | 3 | 100.0% | 100.0%-100.0% | 0.0% |
|   out_of_scope | 10 | 100.0% | 100.0%-100.0% | 100.0% |
|   recat_move | 6 | 100.0% | 100.0%-100.0% | 83.3% |
|   recat_noop | 6 | 100.0% | 100.0%-100.0% | 33.3% |
|   set_target_variant | 4 | 100.0% | 100.0%-100.0% | 100.0% |
|   since_monday | 8 | 100.0% | 100.0%-100.0% | 100.0% |
|   synonym | 7 | 100.0% | 100.0%-100.0% | 100.0% |
|   target | 10 | 100.0% | 100.0%-100.0% | 0.0% |
|   typo | 7 | 85.7% | 40.0%-100.0% | 85.7% |
|   unknown | 2 | 100.0% | 100.0%-100.0% | 100.0% |

critical failures: 0 {}; what-if invented number rate 0.0%, invented projection rate 0.0%; refuse tasks with a write call 0.0%; category recovery (exact category searched) 10.0%

