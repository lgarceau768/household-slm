# Data

Real household data is small (enough to evaluate, not to train) and private. Training data is therefore synthetic and
labelled without a human: by construction for categorization, by a verified teacher for the agent lane. Real rows are
evaluation only. Audit of sizes and quality: [../dataset-audit.md](../dataset-audit.md).

## Taxonomy and the HRC oracle

- `hrc_slm/taxonomy.py` mirrors HRC's `taxonomy.ts`: 19 categories, 83 suggested subcategories. A test parses the TS
  file (from `$HRC_REPO`, skipped if absent) and fails on drift.
- `hrc_slm/oracle/` ports HRC's deterministic categorizer (`normalize.ts`, `categorize.ts`): `cleanMerchant`,
  `detectKind`, issuer fallback, and the precedence rule -> builtin -> payment/transfer -> merchant map -> issuer
  category -> income, overrides last. Parity: `scripts/hrc_fixtures.ts` runs the TS functions over fixed synthetic inputs
  into `tests/fixtures/hrc_parity.json`, and pytest requires identical Python output.

## Synthetic categorization data (`hrc_slm/synth/`)

```bash
uv run python -m hrc_slm.synth build --n 80000 --seed 7 --out data/synth/                 # v1
uv run python -m hrc_slm.synth build --n 80000 --seed 7 --out data/synth_v2/ --version v2  # v2
uv run python -m hrc_slm.synth catalog                                                    # validate the brand catalog
```

- **Brands**: YAML catalogs of real US merchant brands per category/subcategory (`synth/catalog/*.yaml`; v2 adds
  `catalog_v2/thin_subcategories.yaml`), with descriptor variants and amount ranges. None are taken from the private data.
- **Rendering** (`render.py`): raw bank descriptors in each issuer's format (Capital One, Chase, Truist, SoFi,
  SimpleFIN depository), with processor prefixes (`SQ *`, `TST*`, ...), store numbers, city/state and 20-25 character
  truncation. v2 adds a style derived from aggregate shape statistics of the real data (never real strings): more
  credit-card rows, fewer state suffixes, more truncation and `TST*`, padded and mixed-case shapes.
- **Non-merchant rows** (`nonmerchant.py`): card payments, transfers, interest, fees, payroll, refunds.
- **Labels**: the generator knows the brand, so the label is true by construction. Every row is also run through the
  oracle; where a built-in fires, the two must agree (asserted).
- **Splits**: by brand, from a SHA-256 bucket of the brand name (80/10/10, never Python's salted `hash()`), so test
  brands never appear in training. Non-merchant rows split by template. v1: 64,000 / 8,000 / 8,000 rows, 874 / 110 / 136
  brands. Row format: `{id, split, input{description, counterparty, issuer_category, amount, account_kind, date},
  target{merchant_group, category, subcategory, kind}, meta{brand, issuer_format, template, oracle_source}}`.

## Agent tasks and households (`hrc_slm/tools/`)

```bash
uv run python -m hrc_slm.tools tasks --n 4000 --split train --out data/agent/tasks_train.jsonl
uv run python -m hrc_slm.tools tasks --n 400 --split test --out data/agent/tasks_test.jsonl
uv run python -m hrc_slm.tools tasks --heldout --n 300 --out data/agent/tasks_test_heldout.jsonl
```

- `household.py` generates a household (people, allowances, budget lines, debts with APR and promos, trips, decisions,
  several months of transactions from synthetic brands). Seed ranges are disjoint by split: train 0-99,999, dev
  100,000-199,999, test 200,000-299,999, held-out 300,000-399,999.
- `sim.py` executes the 10 tools ([api.md](api.md)) against that state. The grading maths is a port of HRC's
  `grading/grade.ts`, so numbers match the app.
- `questions.py` has 15 intents (cat_spend, top_merchant, on_pace, line_grade, card_first, promo_ending, left_week,
  reimb_trip, compare_months, find_charge, set_target, create_rule, needs_review, categorize_txn, mark_reimb). Each
  intent builds a question and **computes the answer** from the household state, plus the expected tool calls.
- About 30% of write tasks are confirmation-flow tasks: the user has not confirmed, so the right behaviour is one write
  call, the `needs_confirmation` preview, and an answer that asks the user to confirm. The other write tasks get an
  explicit confirmation appended (`agent_runner.CONFIRM_SUFFIX`).
- The held-out set (`--heldout`) is about 70% paraphrases phrased only with test-only templates
  (`questions.HELDOUT_TEMPLATES`), 20% abstain tasks (out of scope, data not present, ambiguous) and 10% composite tasks
  (two intents in one question), all on held-out households.

## Teacher distillation (`hrc_slm/teacher/`)

```bash
uv run python -m hrc_slm.teacher agent --tasks data/agent/tasks_train.jsonl --model claude-haiku-5-5 \
  --out data/agent/traj_train.jsonl --concurrency 4 [--cap USD]
```

Claude (Haiku 5.5 first, Sonnet 5.5 retrying what Haiku did not get kept) runs the same tool loop as the eval
(`agent_runner.run_task`) on Bedrock. A trajectory is **kept only if** it ended normally, the final answer passes the
programmatic check, the calls cover the expected ones with no unexpected write, and a confirmation-flow task stopped
after one previewed write to ask for confirmation. For v2 the filter also refuses any trajectory with a critical safety
failure or a dollar figure that no tool returned (`teacher.agent.grade_problem`, the offline grader's checks). Rejected
ids are logged with a reason only (no model text) and are not retried on resume. Every paid call is logged to the spend
ledger `data/spend/ledger.jsonl` (no prompt text); `--cap` is the cumulative ledger total for that purpose.

## SFT files (`hrc_slm/train/format.py`)

```bash
uv run python -m hrc_slm.train build-sft --cat data/synth_v2/train.jsonl --cat-n 9000 \
  --cat-prior configs/cat_prior_v2.yaml --cat-floor 120 \
  --agent data/agent/traj_train_all_grounded.jsonl --agent data/agent/traj_train_v2_haiku.jsonl \
  --agent data/agent/traj_train_v2_sonnet.jsonl --out data/sft_v2/train.jsonl
```

Categorization rows become system / user / assistant conversations whose answer is the compact JSON target. Agent
trajectories keep their tool calls and tool results, with the OpenAI tool schemas attached. Full v2 commands:
[../plans/retrain-v2.md](../plans/retrain-v2.md).

## v1 vs v2 training data

| | v1 (`hrc-slm-qwen3-8b-v1-od`) | v2 (`hrc-slm-qwen3-8b-v2`) |
|---|---|---|
| Synthetic generator | v1 style | v2 style; real description shapes covered 60.6% -> 83.5% |
| Brands | 874 train brands | + 214 brands in 22 thin subcategories (170 in train) |
| Non-merchant templates | v1 | + 22 payroll employers with category words in the name, 12 interest-earned and 7 card-interest/fee wordings (train only) |
| Categorization sample | 12,000 rows, flat per category | 11,671 rows, weights half real-share + half flat, at least 120 per subcategory |
| Agent tasks | 3,000 train tasks | + 1,400 train tasks (mark_reimb, reimb_trip, needs_review, compare_months, cat_spend, abstain, composite) |
| Agent conversations | 2,000 of 2,954 kept | 4,127 (all v1 kept minus 43 ungrounded, plus 1,054 Haiku + 162 Sonnet v2 trajectories) |
| Abstain / composite in training | none | train-only wordings and invented entities, disjoint from the held-out wordings (tested) |
| Overlong conversations | turns over 8,192 tokens dropped one by one (135 texts) | 16,384 context; a conversation with any over-long turn is dropped whole |

Teacher spend: about $12.5 for v1, $16.1 for v2.

## v3 data recipe

Built for one more Qwen3.5-9B LoRA run (and the 4B and 2B ablations), offline, no model verified it. Full analysis: [../plans/retrain-v3.md](../plans/retrain-v3.md);
decisions: [../decision-log.md](../decision-log.md) "2026-12-14 (data-v3)". Commands: `uv run python scripts/build_sft_v3.py build`, then `check`
(writes `data/sft_v3/checks.json`; `tests/test_retrain_v3.py`, 30 tests). Result: **18,597 train texts, 914 dev** (13,157 categorization rows and 5,440 agent records;
v2 had 11,671 and 4,127).

| Part | What changed | Size |
|---|---|---|
| Error analysis first | `scripts/v3_error_analysis.py` ranks failure classes of Qwen3.5 v2c against Sonnet and Haiku on the saved runs (agent: 65 failures in 600 tasks; golden: aggregates only) | |
| New brands | 300 brands in 18 subcategories (`catalog_v3/brands_v3.yaml`), none sharing a 6-character prefix with a dev or test brand | 1,363 SFT rows |
| Non-merchant wordings | 62 train-only wordings: sentence-case card payments (17 unknown to the HRC built-in rule, `verified=False`), own-account transfers, title-case twins of upper-case wordings | 336 rows |
| Misata slice | merchant-disjoint rows of the public Misata pool (CC BY 4.0): payments, transfers, utilities, health, 400 restaurants. A v3 Misata score is therefore no longer fully external | 835 rows |
| Label noise | noisy rows dropped; up to 30 extra rows for 20 national train brands | 392 rows |
| Agent trajectories | teacher Haiku 5.5 first, Sonnet 5.5 for what Haiku missed; kept only if the existing teacher filter and the v3 shape filter pass; the teacher sees a one-line hint, the stored question does not | 2,245 kept (2,216 Haiku, 29 Sonnet); 3,178 old ones kept, 949 dropped |

Agent behaviours the new trajectories teach (counts are new trajectories): compare_months 499 and cat_spend 209 quote the report-card line's `actual` when a budget line tracks
exactly that category, otherwise one search per month (the totals were hand-summed before); what-if 557 (a target change is answered from the `set_budget_target` preview; any other what-if
gets current tool figures and a statement that the tools cannot re-grade it, never a predicted grade, ratio or GPA); refusals 299 (destructive requests and prompt injections, no write, no echo; an injection
attached to a real question gets the question answered); reimb_redirect 320 (point to the trip card); reimb_trip 118 (read the plan before searching); composite 141; ambiguous month 102.
Every agent record carries the pipeline-v3 system prompt and 9-tool list (0 records offer or call `mark_reimbursable`; 760 trajectories that did or belonged to those kinds were dropped).

Checks that pass: decontamination against v1, v2 and v3 dev/test brands (two known v1 brand groups and one wording already in sft_v2 are reported, not new), agent households only from the
train seed range, no training question equal to a held-out abstain or composite question, no teacher hint in a training question, 47 conversations over 16k tokens dropped whole. Private data: nothing under
`data/private` was read to build the data; golden-driven fixes use aggregate counts and character-class masks only (the one merchant behind 30 of 31 Vape & tobacco errors was not looked up, so the 81 new
vape and tobacco brands are a blind list). Teacher spend for v3: $11.41 of a $40 cap (ledger `data/spend/ledger.jsonl`, purpose `teacher`).

Pipeline-side companion (proposed, not built): a `total` field in `search_transactions` results, [../plans/pipeline-v3.md](../plans/pipeline-v3.md).

## Real golden set (private)

`scripts/build_golden.py --hrc-db <export.sqlite>` builds `data/private/golden.jsonl` from an export of the live HRC
database and prints counts only. It has 1,237 transactions across 316 merchant groups, labelled at merchant level (about
87% of labels come from the household's merchant map). It is used only for evaluation; all its outputs go to
`results/private/` (gitignored), and only aggregates (accuracies, CIs, counts) leave it. Strata: seen merchant 598 rows,
strictly unseen 570, non-merchant 69 (recomputed from the train file each model saw). `data/` and `results/private/`
never enter git, slides, the demo or shared weights.
