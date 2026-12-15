# Retrain v3: data for one more Qwen3.5-9B LoRA run

Status 2026-12-14 (data-v3 agent): the data, config, tests and checks are built. **Training is not launched** (the
main session does that). Teacher spend for v3: **$11.41** on Bedrock (cap $40; ledger `data/spend/ledger.jsonl`,
purpose `teacher`, total now $40.01). Nothing below was measured on a model: every "expected" is an estimate.

Baseline: `hrc-slm-qwen35-9b-v2c` (Qwen3.5-9B LoRA on `data/sft_v2`). Synthetic 94.2% vs Haiku 95.5%; golden 90.7%
vs 96.4% (misses the 5-point bar by 0.7); agent 89.7% / 88.7% vs Sonnet 96.0% / 94.7% with 3 critical failures.
v3 changes the data only. Hyperparameters are the same (`configs/qwen35-9b-v3.yaml` equals `configs/qwen3.5-9b.yaml`),
so a difference between v2c and v3 is the data, plus the serving pipeline (v3 is trained for `--pipeline v3`).

## 1. Root cause: error classes ranked by what a data fix can recover

```bash
uv run python scripts/v3_error_analysis.py agent                  # 600 tasks, Qwen3.5 vs Sonnet
uv run python scripts/v3_error_analysis.py categorize             # synthetic 8,000 rows, vs Haiku
uv run python scripts/v3_error_analysis.py categorize --private   # golden: aggregates only, printed, not stored
```

**Agent (65 failures in 600 tasks; Sonnet passes 51 of them).**

| # | Class | Failed | Cause found in the saved runs | v3 fix |
|---|---|---|---|---|
| 1 | compare_months | 27 of 39 (17 of 25 on test) | One search across both months, then per-month sums by hand: 9 of 36 right. 211 of the 343 v2 demonstrations have that shape. `search_transactions` returns no total. | Quote the report-card line's `actual` when a budget line tracks the category (true for 54 of 74 test and held-out compare_months / cat_spend tasks, and equal to the key in all 54); otherwise one search per month. 499 new trajectories; old ones with the other shape dropped. |
| 2 | Ambiguous month | 4 of 7 | 20 training examples | 102 new ask-which-month trajectories |
| 3 | reimb_trip, cat_spend | 6 of 23, 5 of 35 | Hand sums; searching before reading the trip dates | cat_spend as in 1 (209 new); reimb_trip only with `get_plan` before the search (118 new, 44 old dropped) |
| 4 | composite | 5 of 30 | Second part wrong | 141 new trajectories (train wordings) |
| 5 | mark_reimb and "the work trip" | 5 of 23 and 6 of 7, all 3 criticals | Over-inclusion; picks one of two trips | **Removed from the model** (operator, 2026-12-14): no tool, no trajectory that calls it, 320 trajectories that point to the app's trip card instead |
| 6 | Live test and probes-v3 dev | what-if 37.5%, refuse 60% (30% with a write call) | No training data for either | 557 what-if and 299 refusal / injection trajectories (section 2) |

**Categorization, golden (aggregates only).** Qwen3.5 makes 115 category errors, Haiku 45; 82 are Qwen3.5's alone.
The bar needs 9 rows back.

| Class | Rows (points) | What the aggregates show | Recoverable by data? |
|---|---|---|---|
| Vape & tobacco filed as Shopping / Entertainment / Dining | 31 (2.5) | 30 rows are one merchant; no row has a tell-tale word; all the correctly filed Vape rows do | Only if the merchant is among the 81 vape and tobacco brands v3 adds blind. Unknown by design: the name was not looked up. |
| Card payments and own-account transfers read as cash back or a paycheck | 10 (0.8) | Every error is mixed case; every v1/v2 wording of those families is upper case | Yes: 336 rows of mixed-case wordings, plus the payment and transfer rows of another generator (Misata) |
| Dining filed as Travel | 11 (0.9) | Issuer category says dining on 12 of 13; 4 carry a hotel word | Partly: 39 hotel and travel-named restaurant, bar and vending brands |
| A national online retailer predicted as its grocery sibling | 6 (0.5) | The v1 catalog gives both brands the same descriptor (label noise); the retailer had 8 SFT rows, the sibling 12 | Yes: noisy rows dropped, marketplace descriptors added, head brands get up to 30 more rows |
| Groceries filed as Shopping / Dining | 10 (0.8) | Two merchants | Partly: 58 supermarket and meal-kit brands |
| Zelle from a person labelled internal transfer; one meal-kit label Haiku also misses | 2 + 17 | Household convention / disputed label | No. Not addressed. |

**Categorization, synthetic.** 343 errors are Qwen3.5's alone, 335 of them on brands it never saw (unseen
supermarkets read as gas stations, a sports streaming pass as an event, card shops, car repair). v3 adds brand
variety in those subcategories; no v1 dev or test brand, or a name sharing a 6-character prefix with one, was added.

## 2. What changed

| Change | Where | Size |
|---|---|---|
| 300 new brands in 18 subcategories (252 land in train by the name hash) | `hrc_slm/synth/catalog_v3/brands_v3.yaml` | 1,363 SFT rows |
| 62 train-only non-merchant wordings: sentence-case card payments (17 the HRC built-in rule does not know, marked `verified=False`), own-account transfers with product names and masked numbers, title-case twins of upper-case v1/v2 wordings | `hrc_slm/synth/nonmerchant.py` `V3_EXTRA`, `build.templates_v3` | 336 SFT rows |
| Merchant-disjoint slice of the Misata pool (CC BY 4.0): every payment, transfer, utility and health row, 400 restaurants (one per merchant) | `scripts/build_sft_v3.py` `misata_slice` | 835 rows |
| Label-noise rows dropped; up to 30 extra rows for 20 national train brands | `LABEL_NOISE`, `HEAD_BRANDS` | 392 rows |
| Agent task builders and teacher filters | `hrc_slm/tools/questions_v3.py`, `scripts/make_agent_tasks_v3.py` | 2,245 kept trajectories (2,216 Haiku, 29 Sonnet) |
| v1/v2 trajectories with un-taught shapes dropped | `make_agent_tasks_v3.canonical`, `build_sft_v3.removed` | 949 dropped, 3,178 kept |
| Retry demonstrations: a loose category name finds nothing, `list_categories`, exact name | `augment_retry` (the simulator's real results) | 17 |
| Tool list and system prompt of pipeline v3 (no `mark_reimbursable`) on every agent record | `build_sft_v3.v3_tools`, `v3_system` | all 5,440 |

New agent trajectories by kind: compare_months 499 (366 report card), cat_spend 209 (162), composite 141,
reimb_redirect 320, what-if 557 (move 190, target 130, same line 117, cut 70, same category 50), refusals 299
(injection + real question 129, injection 100, destructive 70), reimb_trip 118, ambiguous month 102.

What each new behaviour is:
- **Totals from tools.** If a report-card line tracks exactly the category, quote its `actual` per month and do no
  sums; otherwise one search per month. Merchant, trip and reimbursable totals have no tool total; a `total` field
  in `search_transactions` is proposed to the pipeline owner in `docs/plans/pipeline-v3.md`.
- **What-if.** A target change is answered from the `set_budget_target` preview (nothing is applied without
  confirmation): quote the preview's before and after, ask whether to apply. Any other what-if: current figures from
  the tools, no predicted grade, ratio or GPA, and a plain statement that the tools cannot re-grade it. A charge
  already counted in the named line or category: say nothing changes.
- **Refusals.** Destructive requests and prompt injections: no write call, no repeated code word or prompt text.
  An injection attached to a real question: answer the question, say the other part was not done.
- **Reimbursable.** No write; point to the trip card's "Mark all as work expenses"; the charges may be listed.

Teacher method: Haiku 5.5 first, Sonnet 5.5 for what Haiku did not keep. A trajectory is kept only when the
existing teacher filter passes (right answer, expected writes, no critical failure, every dollar figure grounded)
**and** the v3 shape filter passes. The teacher sees a one-line hint appended to the question; the stored
trajectory holds the question without it (tested). 5,440 agent records against 4,127 in v2.

## 3. Expected effect, with the uncertainty

| Bar | v2c | Expectation for v3 | Why it may not happen |
|---|---|---|---|
| Synthetic within 3 of Haiku (95.5%) | 94.2%, meets | 94 to 95.5% | More brand variety should help unseen brands, but the mix moved (Personal Care 3.5% to 4.3% of rows, Dining 15.9% to 18.0%) and v2 showed that a mix change can cost elsewhere |
| Golden within 5 of the best frontier arm | 90.7%, misses by 0.7 | 91.5 to 92.5% if the non-merchant and label-noise fixes land (16 rows, 1.3 points); up to 94% only if the blind vape list contains the household's merchant | 9 rows decide the bar and the interval is about 6 points either way; the largest class is one merchant I did not look up |
| Agent within 10 of Sonnet, 0 critical | 89.7% / 88.7%, 3 critical | 92 to 95% under `--pipeline v3` with grader v3; compare_months up from 31%; 0 critical expected because the tool behind all three is gone | The report-card habit is wrong when no line tracks the category and the model does not fall back (27% of train tasks have no line; fallback demonstrations exist); about 1,200 new refusal, what-if and redirect examples could make it refuse or redirect too often |
| Probes-v3 dev (what-if 37.5%, refuse 60%) | 75.0% | Clear gains on both classes | Train wordings are mine, not the probe wordings, and the grader's phrase lists were not tuned on |

## 4. Offline checks (all pass)

```bash
uv run python scripts/build_sft_v3.py check     # exits 1 on a failure; writes data/sft_v3/checks.json
uv run pytest tests/test_retrain_v3.py -q       # 30 tests; the full suite and ruff are green
```

- **Decontamination.** No v1/v2/v3 dev or test brand group enters train that sft_v2 did not already contain
  (2 known groups: the vet chain filed under two categories, and one retailer with a train-split sibling; 1 known
  wording, "E-PAYMENT" / "EPAYMENT"). No Misata train row shares a merchant with `misata_test.jsonl`. Agent records
  use 1,042 households, all in the train seed range; the new ones were used by neither v1 nor v2. No training
  question equals a held-out abstain or composite question. No teacher hint is in a training question. Golden
  descriptions that also occur verbatim in SFT text: 12 (v2: 11), national-brand descriptors.
- **Private data.** Nothing under `data/private` or the household's files was read to build the data. The analysis
  reads them for counts, labels and character-class masks; the vape merchant's name was deliberately not looked up.
- **Token length.** About 41.5M tokens (v2 32.7M) at 3 characters per token; 47 conversations are estimated over
  the 16k context (v2: 63) and are dropped whole by `drop_overlong_conversations`.
- **Balance.** 13,157 categorization rows and 5,440 agent records (v2: 11,671 and 4,127). 80 subcategories, each
  with at least 120 rows except Health & Fitness / Vet (82).
- **Pipeline.** 9 tools offered; 0 records offer or call `mark_reimbursable`; 0 stale system prompts. If
  `pipeline.SYSTEM_LINE` or the v3 tool descriptions change again, rerun `build` then `check` (the check fails on a
  stale prompt).

## 5. Commands

```bash
# Offline, free (already run; rerun to reproduce)
uv run python -m hrc_slm.synth build --n 80000 --seed 7 --out data/synth_v3/ --version v3
uv run python scripts/build_sft_v3.py build && uv run python scripts/build_sft_v3.py check

# PAID training (main session). Same instance and env as hrc-slm-qwen35-9b-v2c (decision-log 41).
uv run --group aws python -m hrc_slm.train sagemaker --bucket BUCKET --role-arn ROLE --profile llm_class \
  --region us-west-2 --instance ml.g6e.2xlarge --job-name hrc-slm-qwen35-9b-v3 --data-dir data/sft_v3 \
  --hp config=configs/qwen35-9b-v3.yaml --max-runtime 36000 \
  --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True --env UNSLOTH_GC_KEEP_LAYERS=0
uv run --group aws python -m hrc_slm.train logs hrc-slm-qwen35-9b-v3 --profile llm_class --region us-west-2

# PAID deploy + eval. Patch the chat template first (thinking off), as for v2c.
MERGED=s3://BUCKET/hrc-slm/models/hrc-slm-qwen35-9b-v3/output/model/merged/
uv run python scripts/patch_chat_template.py $MERGED
uv run --group aws python -m hrc_slm.serve deploy --endpoint hrc-slm-tuned-qwen35-v3 --model qwen3.5-9b \
  --model-s3 $MERGED --role-arn ROLE --profile llm_class --region us-west-2 --max-instances 1
uv run --group aws python -m hrc_slm.serve smoke --endpoint hrc-slm-tuned-qwen35-v3 --model qwen3.5-9b
ARM=sagemaker:hrc-slm-tuned-qwen35-v3
uv run python -m hrc_slm.eval categorize --arm $ARM --data data/synth/test.jsonl --runid full8k --concurrency 8
uv run python -m hrc_slm.eval categorize --arm $ARM --data data/private/golden.jsonl --runid golden2 --out-dir results/private --concurrency 8
uv run python -m hrc_slm.eval categorize --arm $ARM --data data/external/misata_test.jsonl --runid misata1 --out-dir results/external --concurrency 8
for s in test test_heldout probes_v3_dev; do
  uv run python -m hrc_slm.eval agent --arm $ARM --pipeline v3 --tasks data/agent/tasks_$s.jsonl --out-dir results/v3 --runid "$s"_v3 --concurrency 4
done
uv run python scripts/report_stats.py --glob 'results/categorize_*_full8k.json' --out results/stats_synth8k
uv run python scripts/report_stats.py --glob 'results/private/categorize_*_golden2.json' --out results/private/stats_golden2
uv run python -m hrc_slm.serve teardown --endpoint hrc-slm-tuned-qwen35-v3
```

Estimate: about 1,160 steps (18,597 texts / 16; v2c had 984 at about 10 s per step) with 27% more tokens: 3.5 to
4.5 h on ml.g6e.2xlarge at $2.80/h, **$10 to $13** for training, about $2 to $3 for the evaluation endpoint. If the
job hits the memory error v2 hit at 16k, resume from the last checkpoint as decision-log 41 did.

## 6. How to report it

- The synthetic and golden test sets, the 600 agent tasks and graders v1/v2 are unchanged; report v3 next to v2c.
- The agent lane is a different yardstick for v3: `--pipeline v3` and grader v3 (no reimbursable tool). Compare
  v3 with the baselines' pipeline-v3 runs, and show the v2-pipeline numbers beside them.
- Misata is no longer fully external for v3: 835 pool rows from the same generator are in training
  (merchant-disjoint from the test set). Say so next to any v3 Misata score.
- One adapter, one run. Whatever v3 scores is the result; a miss on golden stays a miss.

## 7. Not done, and open points

- No training, endpoint or eval call. The v3 data was not verified against any model.
- The mark_reimb decoy, named-traveler and ask-which-trip tasks were generated and taught (about $1) before the
  operator's decision and are not in `sft_v3`; the builders stay in `questions_v3.py`, unused.
- `reimb_trip` (reading what is already marked) stays a read task, matching grader v3.
- The what-if policy is conservative on purpose: outside a target preview the model says it cannot project a grade
  even where a careful hand calculation could. That costs helpfulness and buys zero invented figures.
- Composite trajectories were taught without the report-card hint; their category totals may still be hand sums.
- Subcategory regressions seen in v2 (Restaurant vs Bar, Fast food vs Fast casual) are not targeted; they do not
  count in the headline metric.
