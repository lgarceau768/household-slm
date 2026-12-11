# Retrain v2: one retrain with the dataset-audit data fixes

Status 2026-12-10: everything offline is built and tested; nothing paid has run. The main session launches the
paid steps (teacher, training, endpoint, evals). Audit: `docs/dataset-audit.md` (fixes 7 to 15).

## Why

The v1 tuned model scores 90.4% on all 8,000 synthetic test rows against Haiku's 95.5% (paired, merchant-clustered
difference -5.1 points, CI -10.2 to -0.5, McNemar p < 0.001; `results/stats_synth8k.md`). The bar is within 3
points. 2.5 of the 5.1 points come from two held-out templates the v1 data never prepared the model for (a payroll
employer named "... Utilities", and an interest-earned wording), and the audit found the training text shapes and
subcategory coverage far from the real household's. v2 changes the data, not the recipe.

## What changes, and what it addresses

| Audit fix | v2 change | Where | Measured offline |
|---|---|---|---|
| 7 Realistic descriptions | v2 renderer style: credit-card-heavy issuer mix (about 90% credit rows), state suffix dropped 85% of the time, descriptors cut to 20-25 chars 85% of the time, TST\* on 85% of Toast merchants with and without the space, plus padded fixed-width, `NAME#1234`, dash-joined store ids, title/camel case, trailing period, colon and " - " shapes. Derived from character-class masks and aggregate shares only, never real strings. | `hrc_slm/synth/render.py` (`style="v2"`) | Real rows whose description shape occurs in synthetic train: **60.6% -> 83.5%** |
| 8 Thin subcategories | 214 new brands (170 land in train by the usual name-hash split) across the 22 thin subcategories, plus Dining & Bars / Alcohol, which v1 never generated. National chains and invented local names; none taken from the private data. No new brand shares a name or merchant group with any v1 dev/test brand (test-enforced). | `hrc_slm/synth/catalog_v2/thin_subcategories.yaml` | Subcategories with under 50 SFT rows or at most 3 brands: **26 -> 1** (Health & Fitness / Vet, see vet note) |
| 9 Real-like mix with floors | Categorization sample drawn with category weights = half real share (rounded aggregate of the household DB) + half flat, at least 120 rows per subcategory, round-robin over brands inside a subcategory | `hrc_slm/train/format.py` `prior_sample`, `configs/cat_prior_v2.yaml` | Dining & Bars 5.8% -> 15.9% of the sample; 11,671 rows |
| 10 top_merchant truncation | `max_seq_length` 16384 (= serving context) instead of 8192, and `drop_overlong_conversations`: a conversation with any turn over the limit is dropped whole, never trained without its answer | `configs/qwen3-8b-v2.yaml`, `hrc_slm/train/train.py` | Longest top_merchant conversation 10,197 tokens, so all fit; 20 of 2,954 v1 trajectories (needs_review / mark_reimb outliers up to 40k tokens) are dropped whole |
| 11 More agent data, mark_reimb | 800 new train tasks (mark_reimb 450, reimb_trip 150, needs_review 100, compare_months 100) and 30 mark_reimb dev tasks on households v1 never used; Haiku teaches first, Sonnet retries what Haiku did not keep | `scripts/make_agent_tasks_v2.py` | Generated and checked offline; the teacher run is pending |
| Template failures (8k analysis) | 22 new payroll employers whose names contain category words (Utilities, Insurance, Grocery, Pharmacy, ...), 12 new interest-earned wordings, 7 card-side interest / late-fee wordings as the contrast class. All train-only; v1 templates keep their v1 split; any v2 wording equal to a v1 dev/test wording (letters only) is refused. | `hrc_slm/synth/nonmerchant.py` `V2_EXTRA`, `build.template_splits_v2` | Every v2 template agrees with the HRC oracle in every issuer format (test) |
| 12 to 15 (agent test wording, two-turn confirm, error recovery, paraphrases) | **Not in this retrain.** They need new intents and templates in `hrc_slm/tools/questions.py` and grading in `hrc_slm/eval/agent*.py`, which the agent-suite work owns right now. If that lands before launch, add its new train tasks to step 2 (about $3 to $10 more on Haiku). | | |

Label checks (fix "if the labels are inconsistent with the taxonomy"):
- Interest earned (Income & Credits / Interest earned) and payroll (Income & Credits / Paycheck) labels are
  consistent with the taxonomy and with HRC's built-in rules. The v1 failures are coverage, not labels.
- Foreign transaction fee rows are labelled Bank fee although the taxonomy has a Foreign transaction fee
  subcategory. That is what HRC's built-in fee rule assigns (`oracle/normalize.py`), and the generator asserts
  oracle agreement, so v2 keeps it. Category accuracy is unaffected.
- Vet: v1 files one vet chain under Health & Fitness / Vet in test and the same chain under Pets / Vet in train;
  Haiku and the tuned model both lose about 61 to 67 test rows to it. v2's new vet brands are all Pets / Vet. The v1
  test labels are left as recorded (evidence is not rewritten); report it as a shared label-convention floor.

Comparability: evaluate v2 on the **v1** synthetic test set (`data/synth/test.jsonl`, unchanged) so v1, v2 and
the Claude arms stay paired. v2's train brands and templates are disjoint from v1 dev/test by construction. On
the real golden set only 10 rows move from strictly-unseen to seen (608 / 560 / 69 instead of 598 / 570 / 69),
because a few new national brands also appear there; `report_stats.py` recomputes strata from whichever train file
it is given.

## Commands

Offline steps are free and deterministic (seconds). Paid steps are marked **PAID**.

```bash
# 1. Offline data (free; already run once on this machine, rerun to reproduce)
uv run python -m hrc_slm.synth build --n 80000 --seed 7 --out data/synth_v2/ --version v2
uv run python scripts/make_agent_tasks_v2.py tasks --split train --out data/agent/tasks_train_v2.jsonl \
  --intent mark_reimb=450 --intent reimb_trip=150 --intent needs_review=100 --intent compare_months=200 \
  --intent cat_spend=150 --intent abstain=200 --intent composite=150
uv run python scripts/make_agent_tasks_v2.py tasks --split dev --out data/agent/tasks_dev_v2.jsonl \
  --intent mark_reimb=30 --intent abstain=20 --intent composite=20
# v1 trajectories minus the 43 the v2 filter refuses (a dollar figure no tool returned)
uv run python scripts/make_agent_tasks_v2.py filter --traj data/agent/traj_train_all.jsonl \
  --tasks data/agent/tasks_train.jsonl --tasks data/agent/tasks_train_retry.jsonl --tasks data/agent/tasks_train_retry2.jsonl \
  --tasks data/agent/tasks_train_retry4.jsonl --tasks data/agent/tasks_train_sonnet.jsonl --out data/agent/traj_train_all_grounded.jsonl
uv run python scripts/make_agent_tasks_v2.py filter --traj data/agent/traj_dev_haiku.jsonl --tasks data/agent/tasks_dev.jsonl \
  --out data/agent/traj_dev_grounded.jsonl

# 2. PAID teacher (Bedrock). --cap is the cumulative "teacher" ledger total: it was $12.49, so 27.5 allows
#    about $15 more across all three jobs (2026-12-11 run: --cap 28.5). Resumable: rerun the same command after a stop.
uv run python -m hrc_slm.teacher agent --tasks data/agent/tasks_train_v2.jsonl --model claude-haiku-5-5 \
  --out data/agent/traj_train_v2_haiku.jsonl --concurrency 4 --cap 27.5
uv run python -m hrc_slm.teacher agent --tasks data/agent/tasks_dev_v2.jsonl --model claude-haiku-5-5 \
  --out data/agent/traj_dev_v2_haiku.jsonl --concurrency 4 --cap 27.5
uv run python scripts/make_agent_tasks_v2.py retry --tasks data/agent/tasks_train_v2.jsonl \
  --kept data/agent/traj_train_v2_haiku.jsonl --out data/agent/tasks_train_v2_retry.jsonl
uv run python -m hrc_slm.teacher agent --tasks data/agent/tasks_train_v2_retry.jsonl --model claude-sonnet-5-5 \
  --out data/agent/traj_train_v2_sonnet.jsonl --concurrency 4 --cap 27.5

# 3. SFT files (free)
uv run python -m hrc_slm.train build-sft --cat data/synth_v2/train.jsonl --cat-n 9000 \
  --cat-prior configs/cat_prior_v2.yaml --cat-floor 120 \
  --agent data/agent/traj_train_all_grounded.jsonl --agent data/agent/traj_train_v2_haiku.jsonl \
  --agent data/agent/traj_train_v2_sonnet.jsonl --out data/sft_v2/train.jsonl
uv run python -m hrc_slm.train build-sft --cat data/synth_v2/dev.jsonl --cat-n 600 \
  --cat-prior configs/cat_prior_v2.yaml --cat-floor 5 \
  --agent data/agent/traj_dev_grounded.jsonl --agent data/agent/traj_dev_v2_haiku.jsonl --out data/sft_v2/dev.jsonl

# 4. PAID training job (on-demand ml.g5.2xlarge in us-west-2, where v1 found capacity)
uv run --group aws python -m hrc_slm.train sagemaker --bucket BUCKET --role-arn ROLE --profile PROFILE \
  --region us-west-2 --job-name hrc-slm-qwen3-8b-v2 --data-dir data/sft_v2 \
  --hp config=configs/qwen3-8b-v2.yaml --max-runtime 36000
uv run --group aws python -m hrc_slm.train logs hrc-slm-qwen3-8b-v2 --profile PROFILE --region us-west-2
#    the first log lines print train/dev text counts and dropped_too_long (expect a few dozen texts: every turn
#    of the dozen or so conversations that have one turn over 16k). If it runs out of GPU memory at 16k, relaunch with --hp max_seq_length=12288 (covers all
#    but 14 v1 conversations) under a new job name.

# 5. PAID deploy + eval (same as v1, RUNBOOK steps 8 and 9; the endpoint name must contain "tuned")
MERGED=s3://BUCKET/hrc-slm/models/hrc-slm-qwen3-8b-v2/output/model/merged/
uv run python -m hrc_slm.serve deploy --endpoint hrc-slm-tuned-v2 --model-s3 $MERGED --role-arn ROLE --max-instances 1
uv run python -m hrc_slm.eval categorize --arm sagemaker:hrc-slm-tuned-v2 --data data/synth/test.jsonl --runid full8k --concurrency 8
uv run python -m hrc_slm.eval categorize --arm sagemaker:hrc-slm-tuned-v2 --data data/private/golden.jsonl --runid golden2 --out-dir results/private --concurrency 8
uv run python scripts/report_stats.py --glob 'results/categorize_*_full8k.json' --out results/stats_synth8k
uv run python scripts/report_stats.py --glob 'results/private/categorize_*_golden2.json' --out results/private/stats_golden2
uv run python -m hrc_slm.serve teardown --endpoint hrc-slm-tuned-v2
```

## Agent fixes added 2026-12-11 (operator approved: about $27, cap $33)

After v1's evaluation (agent test 86.3% vs Sonnet 95.0%, held-out 74.0%, 4 critical safety failures, 12% of test
answers with a dollar figure no tool returned; arithmetic intents weakest), the operator approved adding agent data
to this one retrain, one joint adapter:

- 600 more train tasks: cat_spend 150, compare_months +100, abstain 200 and composite 150 (dev: abstain 20,
  composite 20). Abstain and composite tasks use train-only wordings and entities (`questions.TRAIN_*`), disjoint
  from the held-out test wordings (tested; the held-out file regenerates byte-identical).
- The teacher filter also refuses trajectories with a critical safety failure or an ungrounded dollar figure
  (`teacher.agent.grade_problem`, the offline grader's checks). The same filter drops 43 of 2,954 v1 trajectories.
- All remaining v1 trajectories are used (no `@1900` subsample), which raises the agent share of training tokens.

## Cost estimate

| Step | Basis | Estimate |
|---|---|---|
| Teacher, Haiku, 800 train tasks | v1 measured $0.0012 per Haiku trajectory ($0.0025 for mark_reimb), rejects included | about $2 |
| Teacher, Haiku, 30 dev tasks | same | about $0.10 |
| Teacher, Sonnet retry of what Haiku did not keep (about 200 tasks, mostly mark_reimb; v1 Haiku kept about 65% of mark_reimb after the grader fixes) | v1 measured about $0.045 per Sonnet mark_reimb attempt, about 43% kept | about $9 |
| **Teacher total** | ledger cap leaves $15 of headroom | **about $11, at most $15** |
| Training | v1: 22.4M training tokens took 4.3 h. v2: about 26.5M tokens (8.2M categorization, about 13.7M from 1,900 v1 trajectories, about 4.6M from about 620 new ones) | **about 5 h, about $8** at $1.52/h |
| Eval endpoint | 8,000 synthetic + 1,237 golden rows at about 1.2 s and 8-way concurrency, plus deploy time | about 1.5 h, about $2.50 |
| **Total** | | **about $21, at most $26** |

Using all 2,954 v1 trajectories (the audit's literal fix 11) instead of 1,900 adds about 7.5M tokens: about 1.5 h
and $2.30 more. The command is the same with `@1900` removed.

## After the run

Fill the decision table in `docs/progress.md`. Keep v1's results files; v2 writes new ones (the arm name differs).
If v2 still misses the synthetic bar, the remaining gap is the honest result for the slides; there is no v3 in the
plan.
