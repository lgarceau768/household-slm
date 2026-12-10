# Dataset audit: are our datasets big enough and good enough?

Date: 2026-12-10. Offline audit only (no network, no paid calls, nothing in the repo changed except this file). Private household data is reported as aggregates only. Scratch scripts: `/private/tmp/claude-501/s/320356225709/scratchpad/audit` (`a1.py`–`a4.py` inventory, `b1.py`–`b3.py` assessment). Token counts use the real Qwen3-8B tokenizer.

## 1. Verdict

**Big enough: mostly yes. Good enough: not yet, for the claims as currently worded.** Row counts are fine almost everywhere. The weak points are (a) few distinct merchants in the subcategories the real household uses most, (b) synthetic descriptions that do not look like the real ones, (c) real labels that are 316 merchant-level decisions rather than 1,237 independent human labels, and (d) an agent test set that reuses the training question templates. None of this blocks the presentation, but several slide claims need softer wording, and the eval needs wider (clustered) error bars.

| Dataset | Size | Verdict | Main risk |
|---|---|---|---|
| Synthetic categorization (`data/synth`) | 64,000 / 8,000 / 8,000 rows; 874 / 110 / 136 brands | Big enough; realism insufficient | Only 60.6% of real rows have a description shape that exists in train; category mix is far from real (total variation 0.28) |
| SFT categorization sample (`data/sft`) | 12,000 rows, about 690 per category | Borderline | Flattened to 5.8% per category; 22 subcategories have under 50 rows or at most 3 brands, and they cover 16.6% of real rows |
| Agent trajectories (`data/agent`) | 2,954 kept of 3,000; 2,000 used | Borderline | 59 question templates; mark_reimb has 38 examples; 57% of top_merchant conversations lost their final answer to truncation |
| Real golden set (private) | 1,237 rows, 316 merchant groups | Enough for the pass/fail margin, not for ranking models | Errors cluster by merchant: real uncertainty is about ±3 points, not ±1; 87% of labels inherited from a seeded merchant map |
| Synthetic test | 8,000 rows (only 500 evaluated so far) | Sufficient if all 8,000 are used | 23 of 83 subcategories have 0 test rows; Loans has none |
| Agent test | 300 tasks, 9 to 30 per intent | Borderline | Detects only gaps of 8–10 points; 296 of 300 questions use a training template |
| SFT dev | 300 categorization rows + 186 trajectories | Borderline | Validation loss is 87% agent tokens; covers 44 of 83 subcategories |

## 2. Big enough?

### Categorization

Rows are not the constraint. Distinct merchants are.

- **Repeats.** 67.5% of the 64,000 train rows repeat another row's description once digits and punctuation are removed (20,817 distinct). More rows from the same catalog add nothing.
- **Template categories are tiny after de-duplication.**

| Category (12k sample) | Rows | Brands or templates | Distinct descriptions (letters only) |
|---|---|---|---|
| Fees & Interest | 348 | 9 | 8 |
| Transfers & Payments | 690 | 30 | 28 |
| Income & Credits | 690 | 30 | 30 |
| Loans | 662 | 12 | 244 |
| Medicinal plants | 648 | 17 | 326 |
| Dining & Bars | 696 | 145 | 470 |

- **Thin subcategories.** In the 12k sample: Liquor store 6 rows (1 brand), Bar 9 (2), Food delivery 10 (2), Home goods 13 (2), Vet 19 (2), Water & sewer 20 (1). Median 9 rows per brand; 116 brands have fewer than 5.
- **They matter on real data.** 205 of 1,237 real rows (16.6%) fall in thin or missing subcategories (Bar 39, Food delivery 36, Rideshare 34, Brewery 11, Email & VPN 11, Liquor store 10).
- **Never generated.** 4 of 83 subcategories have 0 train rows: Dining / Alcohol, Income / Refund, Income / Reimbursement, Fees / Foreign transaction fee. The first two cover 11 real rows. `Uncategorized` has 0 rows everywhere, so abstention is neither trained nor tested.
- **The flat rebalance works against us.** Dining & Bars is 39.0% of real rows and 52% of real unseen rows, but 5.8% of the sample (696 of 11,891 available rows used).

### Agent

- **13 of 15 intents are fine:** 109 to 194 trajectories each in the training mix.
- **mark_reimb is too thin:** 74 tasks, 54 kept (27% rejected; Haiku first-pass rejection 100%), 38 in the mix, 9 in test. It is the only 3-call write.
- **top_merchant is damaged:** at `max_seq_length` 8192, 135 training texts were dropped; 92 of 162 top_merchant conversations (57%) lost the final-answer turn. `configs/qwen3-8b.yaml` still says 4096, where 676 texts would drop.
- **Unused data:** 954 verified trajectories (32%) are not in the mix.
- **Token budget:** agent data is 14% of rows but 64% of training tokens. Each categorization text is about 97% identical prompt (598 of about 700 tokens).

### Eval sets

- Golden: 1,237 rows but 408–527 distinct descriptions; the top 20 merchant groups are 40% of rows. Eight categories have 17 or fewer real rows (Housing 17, Insurance 11, Pets 7, Loans 2, three with 1, Uncategorized 0).
- Unseen subset: 708 rows, 242 merchant groups, 284 distinct descriptions, 52% Dining & Bars.
- Synthetic test: dev lacks 35 of 83 subcategories, test lacks 23, including several common in real data (Gas & convenience, Bar, Climbing gym, Brewery).

## 3. Good enough?

### Label quality: synthetic sufficient, real borderline

- **Synthetic.** 0 labels outside the taxonomy. A 40-row spot-check found 0 wrong labels (95% upper bound about 7.5%), 5 debatable (for example `HP INC` at $472.99 as Electronics; the Gas versus Gas & convenience boundary) and 2 rendering artifacts (two cities in one descriptor; a city on a `.com` descriptor). 17 ambiguous descriptions cover 319 train rows (0.5%).
- **Real.** 87.3% of labels come from the merchant map, 9.4% from the hand-checked ledger, 3.3% from rules. About 95% of map labels trace to seed entries; there are no per-transaction category corrections. Internal consistency is high: 9 of 316 merchant groups carry more than one category (12 minority rows, 1.0%).
- **Possible circularity.** If seed map entries were drafted with Claude, the Claude baselines are partly graded against Claude-derived labels. The data cannot confirm this; the operator should.
- **Convention mismatch.** 31 of 538 real rows whose merchant matches a train brand (5.8%) carry a category the synthetic data never assigns to that brand. The tuned model is trained toward the "wrong" answer there.
- **Shared error floor.** Every Claude arm makes 17–19 errors in Groceries, concentrated in a few merchant groups. That looks like contested labels worth about 1.4 points for every model.

### Realism: insufficient (the main risk for the real-data number)

| Feature | Real | Real unseen | Synth train |
|---|---|---|---|
| `TST*` prefix | 10.3% | 17.2% | 0.5% |
| Any `*` | 26.9% | 32.5% | 8.4% |
| Mixed or lower case | 7.9% | 11.3% | 0.6% |
| State suffix | 3.2% | 3.8% | 20.8% |
| Longer than 30 chars | 0.5% | 0.8% | 28.9% |
| Debit / POS wrapper | 0.1% | 0.1% | 28.0% |
| Counterparty present | 10.8% | – | 34.6% |
| Issuer category present | 89.2% | – | 69.6% |
| Credit-card account | 96.7% | – | 56.4% |

- Only 43.8% of word tokens in real unseen descriptions occur in the train vocabulary; 26% of unseen rows have no known token at all.
- Inside categories the gap is larger: Dining / Fast casual is 23.0% synthetic versus 3.5% real; Transportation / Maintenance + Car payment is 44.5% versus 0%; Shopping / General merchandise is 21.9% versus 74.1%.
- The golden set measures agreement with the merchant map on all merchants. In production the model only sees what the map misses.

### Leakage and split integrity: mixed

- **Synthetic brand split: sound.** 0 brand overlap. Residual: 12 test and 34 dev rows share a letters-only description with train (under 0.5%); one synthetic merchant group ("VCA Animal Hospital") is in all three splits.
- **Golden "unseen": overstated by about 10%.** 68 of 708 rows have a train connection (38 are payment/transfer/income templates). Strictly unseen is 640 rows in 224 merchant groups. The `seen_brand` flag disagrees with an exact match on 51 rows.
- **Agent: households disjoint, wording not.** 0 seed overlap, but 57% of test questions appear verbatim in train and 296 of 300 match a train template.

### Agent-data diversity: borderline

- About 59 templates for 15 intents; five intents have only 4 distinct phrasings. No multi-intent, off-topic, unanswerable or refusal tasks.
- **Confirm flow is half taught.** Every trajectory has exactly 1 user turn. 233 show "preview, ask, stop"; 514 show a direct write always triggered by one identical confirmation sentence. No "user says yes" second turn, no decline.
- **No error recovery.** 0 trajectories contain a tool error; 150 contain an empty search.
- **Extra calls.** 46.5% of trajectories make more calls than expected (`list_categories` in 839, `get_budget` in 321). No task tests these two tools, and the metric does not penalize extra lookups.
- **Weak chance baselines.** A constant answer scores 100% on categorize_txn, 65% on line_grade and 53–56% on on_pace and needs_review. For writes, only the tool-argument metric is meaningful.

## 4. Can the eval sets support the claims?

| Setting | 95% interval half-width | Smallest detectable gap (80% power) |
|---|---|---|
| Synthetic test, 96%, n=500 | ±1.7 points | 4.2 points (2.8 paired) |
| Golden, 96–97%, n=1,237, rows treated as independent | ±1.0 | 2.5 (1.2–1.7 paired) |
| Golden, **resampling merchant groups** | **about ±3** | – |
| Golden unseen, 94.4%, n=708 | ±1.7 naive; **about ±4.5 clustered** | 3.9 |
| Agent test, 80–90%, n=300 | ±3.4 to ±4.5 | 7.9 to 9.8 |
| One agent intent, n=9 to 30 | ±14 to ±26 | not usable |

The effective sample on real data is about 70–78 merchant clusters, because each model's errors sit in 15–27 merchant groups.

**What this supports**

- The plan's pass rules (within 5 points on real data, within 3 on unseen merchants) are testable if the comparison is paired and the synthetic test uses all 8,000 rows.
- A tuned model at 93% or above on real data is a statistical tie with Haiku; at 90% or below it is clearly worse.
- The agent rule (within 10 points of Sonnet) is at the edge of what 300 tasks can detect.

**Presentation claims**

| Claim | Status | Say instead |
|---|---|---|
| Brand-disjoint synthetic split | Safe | – |
| Haiku is about as accurate as Sonnet at about 1/25 the price | Safe | – |
| "708 unseen brands" | Wrong unit | "708 transactions from 242 merchants not in training" (about 10% have a train connection) |
| "1,237 real rows" | Needs context | "1,237 transactions across 316 merchants, labelled at merchant level" |
| "Sonnet + JSON 97.0% beats Haiku 96.4%" | Not significant (McNemar p = 0.19) | "tied" |
| "Matches Claude on real data" | Needs interval | "non-inferior within the 5-point margin; ±3 points uncertainty" |
| "Works across all 19 categories" | Unmeasured | Eight categories have 17 or fewer real rows |
| Synthetic test as the "unseen merchant" number | Soft | Add n, the interval, and that 23 of 83 subcategories are empty |
| "Agent generalizes to held-out households" | True for data only | "new households, same question templates" |
| "Teaches the confirmation flow" | Half true | "teaches ask-before-write; the yes/no follow-up turn is not in the data" |
| "Trained on 12k + 2k examples" | Needs footnote | 135 texts dropped at 8192 tokens, mostly top_merchant answers |
| Per-intent agent accuracy | Not supportable | Report overall only, or as counts |

## 5. Prioritized fixes

Ordered by impact on the hypothesis. Costs are Bedrock list-price estimates.

### Before the presentation (reporting fixes, no retrain, about $1)

1. **Clustered intervals and paired tests.** Report merchant-clustered bootstrap intervals, McNemar tests and merchant-macro accuracy in the eval harness. Effort 1–2 h. Cost $0. Retrain: no.
2. **Evaluate on all 8,000 synthetic test rows**, tuned model and Haiku paired. Effort: config only. Cost about $1.20 plus endpoint time. Retrain: no.
3. **Fix the seen/unseen strata.** Recompute `seen_brand` with substring and description matching; add a non-merchant stratum; report seen, strict-unseen and template rows separately. Effort 1 h. Cost $0. Retrain: no.
4. **Operator label review.** Check the roughly 25 merchant groups where two or more Claude arms disagree with the label, plus the 9 conflicting groups; add `meta.label_source` and report accuracy on the human-verified subset; confirm or rule out Claude-drafted seed labels. Effort 1–1.5 h. Cost $0. Retrain: no.
5. **Reword the slides** per the table in section 4, and add a majority-class baseline and extra-call rate to the agent results. Effort 1 h. Cost $0. Retrain: no.
6. **Align the config.** Set `max_seq_length` in `configs/qwen3-8b.yaml` to what the recorded run used (8192) and note the 135 dropped texts. Effort 10 min. Cost $0. Retrain: no.

### Nice to have (data fixes; items 7–11 share one retrain: about 4.3 h, about $6.5)

7. **Make synthetic descriptions look real.** Add renderer formats (`TST*` at 10–15% of dining, aggregator prefixes, padded-space and trailing-digit shapes, mixed case); cut state suffixes and debit wrappers on credit rows; counterparty about 10%, issuer category about 90%. Derive from aggregate shape statistics only, never real strings. Effort 2–3 h. Cost $0. Retrain: yes.
8. **Add 150–250 catalog brands**, at least 15 per thin subcategory, plus the 4 never-generated subcategories and 30–50 `Uncategorized` rows. Effort 3–5 h. Cost $0. Retrain: yes.
9. **Resample the training mix** to a real-like prior with a floor per subcategory (for example 150 rows, 10 brands); reconcile the 31 convention mismatches. Effort 1.5 h. Cost $0. Retrain: yes.
10. **Fix top_merchant truncation.** Cap or summarize `search_transactions` results so final turns fit. Effort 2 h. Cost about $1. Retrain: yes.
11. **Use all 2,954 trajectories and add about 300 mark_reimb tasks via Sonnet.** Effort 1 h. Cost about $12. Retrain: yes.
12. **Agent test that measures wording.** Test-only templates, 3–5 new paraphrases per intent, grow to 1,000 tasks with at least 50 per intent. Effort 2–3 h. Cost about $2 on Haiku, about $40 on Sonnet. Retrain: no (re-baseline only).
13. **Two-turn confirm tasks** (yes then execute; no then cancel; at least 8 confirmation wordings), about 300. Effort 3 h. Cost $1–12. Retrain: yes.
14. **Error-recovery and "cannot answer" tasks**, about 300. Effort 3 h. Cost $1–8. Retrain: yes.
15. **More paraphrases in training** (10–12 per intent). Effort 2–3 h. Cost about $10–14 to regenerate. Retrain: yes.
