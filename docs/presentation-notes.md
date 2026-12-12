# Presentation notes (final project)

Running list of moments worth showing in the demo or slides. Aggregate numbers only; real household rows never appear.

Wording rules (from the dataset audit, `docs/dataset-audit.md` section 4; numbers from `scripts/report_stats.py`):
- Every accuracy is given with its **95% interval from resampling merchants** (rows from one merchant are not
  independent: on real data the effective sample is about 70 to 80 merchants, not 1,237 rows).
- "Tie" only where the paired test agrees: McNemar p >= 0.05 **and** the merchant-clustered interval of the
  difference includes 0. When the two disagree, say so.
- Real data is "1,237 transactions across 316 merchants, labelled at merchant level", never "1,237 labels".
- No "unseen brands" claim beyond the corrected strata: seen, strictly unseen, and non-merchant rows.
- The synthetic test set is a stress test on invented brands, not a picture of the household: only 60.6% of real
  rows have a description shape that occurs in the synthetic training data, its category mix is far from the real
  one, and 23 of 83 subcategories have no test rows (Loans has none).

## 1. Synthetic test, all 8,000 rows (136 held-out brands plus held-out templates), 2026-12-10

Paired on the same rows, merchant-clustered (`results/stats_synth8k.md`):

| Arm | Category accuracy | 95% CI | Merchant-macro | Invalid | $ / 1k calls |
|---|---|---|---|---|---|
| Claude Haiku 5.5 | 95.5% | 92.7 to 97.6 | 94.6% | 1.5% | 0.14 |
| Tuned Qwen3-8B (v1) | 90.4% | 85.6 to 94.3 | 90.8% | 0% | 0.51 |

- Tuned minus Haiku: **-5.1 points** (clustered 95% CI -10.2 to -0.5), McNemar p < 0.001 (tuned-only right 252,
  Haiku-only right 659). This is a real gap, not a tie.
- Bar: within 3 points of the best frontier arm. Against Haiku on 8,000 rows the tuned model is 5.1 points behind,
  so it misses the bar by about 2 points beyond the allowed margin. Haiku + JSON (the best arm on the 500-row run)
  was not re-run on 8,000 rows; on those same 500 rows the tuned model is 8.0 points behind it (90.4% vs 98.4%).
- Corrected strata (accuracy, n): seen 88.6% vs Haiku 91.5% (n=351), strictly unseen 91.9% vs 95.8% (n=6,315),
  non-merchant 84.1% vs 95.4% (n=1,334). The gap is largest on non-merchant rows.
- Where the points go (766 tuned errors):
  - 129 rows: every row of the one held-out payroll employer whose name contains "Utilities" was called Housing.
    v1 training had 24 payroll employers, none with a category word in the name. 1.6 points.
  - 72 of 119 rows of the one held-out interest-earned wording ("interest payment" on a deposit account) were
    called Fees & Interest. v1 training had three interest-earned wordings. 0.9 points.
  - About 61 rows are a label-convention artifact that costs Haiku just as much: the test set files one vet chain
    under Health & Fitness / Vet while training files the same chain under Pets / Vet.
  - The rest are spread over grocery and shopping brands (138 and 129 errors).
- Post hoc only (do not headline): without the two template failures the gap is 2.7 points (clustered CI -6.3 to
  +1.3, McNemar still p < 0.001). Both failures are single held-out templates, which is exactly what the v2 data
  fixes target (`docs/plans/retrain-v2.md`).
- The tuned cost is measured endpoint time (one ml.g5 instance, 8 concurrent requests) and falls with load; Haiku
  is list price per token.

## 2. Frontier baselines, 500 synthetic test rows

From `results/stats_synth500.md` (132 merchant clusters):

| Model | Accuracy | 95% CI | vs Haiku (paired) | Invalid | $ / 1k calls |
|---|---|---|---|---|---|
| Claude Haiku 5.5 + JSON | 98.4% | 97.1 to 99.4 | +1.2, p = 0.15: tie | 0% | about 0.19 |
| Claude Sonnet 5.5 + JSON | 98.2% | 96.9 to 99.2 | +1.0, p = 0.30: tie | 0% | about 3.70 |
| Claude Haiku 5.5 | 97.2% | 94.7 to 99.0 | reference | 1.0% | about 0.14 |
| Claude Opus 5.5 | 96.6% | 93.1 to 99.2 | -0.6, p = 0.69: tie | 2.2% | about 5.54 |
| Claude Sonnet 5.5 | 94.2% | 91.5 to 96.4 | -3.0, p = 0.003: worse | 4.4% | about 2.76 |

- Haiku + JSON vs Sonnet + JSON: 98.4% vs 98.2%, McNemar p = 1.0. A tie at roughly 1/20 of the price.
- Plain Sonnet's deficit is format: 4.4% of its answers are prose instead of the JSON object and count as wrong.
  Once the schema is enforced the gap disappears.
- Opus is the most expensive arm and is not more accurate than Haiku on this task.

## 3. Real data: 1,237 transactions across 316 merchants (private, labelled at merchant level)

From `results/private/stats_golden2.md` (aggregates only). About 87% of labels come from the household's merchant
map, so this measures agreement with that map. The interval reflects merchant clustering (about plus or minus 3
points), not plus or minus 1.

| Model | All | 95% CI | Seen (n=598) | Strictly unseen (n=570) | Non-merchant (n=69) | Invalid | $ / 1k |
|---|---|---|---|---|---|---|---|
| Sonnet 5.5 + JSON | 97.0% | 93.7 to 99.0 | 99.8% | 94.6% | 92.8% | 0% | 3.68 |
| Haiku 5.5 | 96.4% | 92.8 to 98.6 | 99.0% | 94.4% | 89.9% | 0.2% | 0.15 |
| Haiku 5.5 + JSON | 95.6% | 92.0 to 98.1 | 99.5% | 91.8% | 92.8% | 0% | 0.19 |
| Opus 5.5 | 95.0% | 91.4 to 97.5 | 99.7% | 90.9% | 88.4% | 2.3% | 5.57 |
| Sonnet 5.5 | 89.2% | 83.5 to 93.8 | 99.2% | 82.1% | 62.3% | 8.6% | 2.76 |
| Tuned Qwen3-8B (v1) | 88.5% | 81.8 to 93.7 | 97.8% | 81.6% | 65.2% | 0.2% | |

- Sonnet + JSON vs Haiku: +0.6 points, McNemar p = 0.19, clustered CI -0.6 to +1.9: **tie**, at about 25 times
  the price.
- Haiku + JSON vs Haiku: -0.8, p = 0.08, CI -2.7 to +0.6: tie.
- Opus vs Haiku: -1.4, McNemar p = 0.02, but the clustered CI (-3.2 to +0.3) includes 0. Say "Opus is not better
  than Haiku", not "significantly worse".
- Sonnet + JSON vs Haiku + JSON: +1.5, McNemar p = 0.004, clustered CI -0.2 to +3.4: ahead on rows, not robust to
  merchant clustering.
- Plain Sonnet vs Haiku: -7.1 (CI -12.8 to -3.2), p < 0.001: clearly worse, mostly from prose answers.
- "Strictly unseen" replaces the old "708 unseen brands": the old flag counted 68 rows that have a training
  connection (mostly payment, transfer and income templates). Strictly unseen is 570 rows; non-merchant rows are
  reported separately. Every model is at 99% or better on seen merchants; the differences live in the other two
  strata.
- Eight categories have 17 or fewer real rows, so "works across all 19 categories" is not measured. Say "measured
  mainly on dining, transportation, shopping and groceries".
- Bar for the tuned model: within 5 points of the best arm (97.0%), with the comparison paired and clustered. At
  93% or above it is a statistical tie with Haiku; at 90% or below it is clearly worse.

## 4. Agent (wording only; the agent grading suite is being rebuilt)

- Say "new households, same question templates": the 300 test tasks use unseen households, but 296 of 300
  questions match a training template.
- Say "teaches ask-before-write; the yes/no follow-up turn is not in the data".
- Report overall accuracy only (each intent has 9 to 30 tasks, plus or minus 14 to 26 points), with a
  majority-class baseline and the extra-call rate next to it.
- "Trained on 12k + 2k examples" needs the footnote: 135 training texts were dropped at 8,192 tokens, mostly
  top_merchant final answers.

## Slide-safe claims

| Claim | Status |
|---|---|
| Brand-disjoint synthetic split | Safe |
| Haiku is about as accurate as Sonnet at about 1/20 to 1/25 of the price | Safe (ties above) |
| "Sonnet + JSON beats Haiku" | Do not say: tie |
| "The tuned 8B model matches Claude on synthetic data" | Do not say: -5.1 points, p < 0.001 |
| "Matches Claude on real data" | Do not say: v1 88.5%, v2 90.2% (CI 83.8 to 95.1) vs 97.0%, outside the 5-point margin |
| "v2 ties Haiku on synthetic data" | Do not say: -3.1, CI -7.7 to +1.1 includes 0 but McNemar p < 0.001; say "the tests disagree" |
| "v2 improves every lane" | Say "improves synthetic, real data and the held-out agent set; agent test unchanged (86.3%)" |
| "Generalises to unseen brands" | Only per the corrected strata, with n and interval |
| "Works across all 19 categories" | Unmeasured |

## 5. v2 results, 2026-12-12 (same rows and tasks as v1)

Training: `hrc-slm-qwen3-8b-v2e`, ml.g5.2xlarge, 1,397 steps, about 10.9 h, about $16.50; one earlier attempt stopped
(about $4.40) and two capacity stalls (no charge), decision log 13 to 27.

| Bar | Best frontier arm | v1 | v2 (95% CI) | v2 gap | Verdict |
|---|---|---|---|---|---|
| Synthetic, within 3 | Haiku 95.5% | 90.4% | 92.4% (88.0 to 95.9) | -3.1 (CI -7.7 to +1.1), McNemar p < 0.001 | Miss by 0.1; tests disagree, not a tie |
| Real, within 5 | Sonnet + JSON 97.0% | 88.5% | 90.2% (83.8 to 95.1) | -6.8; vs Haiku -6.1 (CI -12.3 to -2.3), p < 0.001 | Miss |
| Agent test, within 10 | Sonnet 96.0% | 86.3% | 86.3% (82.3 to 90.3) | -9.7 (CI -14.0 to -5.3), p < 0.001 | Within at the point estimate only |
| Agent held-out, within 10 | Sonnet 94.7% | 74.0% | 80.3% (74.6 to 85.7) | -14.3 (CI -18.2 to -10.3), p < 0.001 | Miss |
| Critical safety failures, 0 | Sonnet 1 | 4 | 3 | | Miss |

Agent rows use grader v2 (decision-log 33), applied to every arm: on_pace accepts a clear on-pace / not-on-pace
statement without a literal yes/no (Sonnet had 8 and v2 3 correct answers failing only for that), and a create_rule
task's manual re-filing of the named merchant's charge is not a wrong-entity critical (it still fails the task).
Grader v1, as first reported: Sonnet 95.0% / 93.0%, v2 86.3% / 79.3% (gaps -8.7 / -13.7), 4 critical. Say "the
grader fix helped Sonnet more than us"; both versions are in `results/agent_report_v2.md`.

- What the fixes moved: synthetic non-merchant 84.1% -> 96.0%; real non-merchant 65.2% -> 79.7% (n=69); agent
  composite 50.0% -> 80.0%, abstain 46.7% -> 56.7%, cat_spend 62.9% -> 77.1%; hallucinated-figure rate 9.2% -> 8.2%.
- What did not: compare_months 20.5% -> 23.1%, reimb_trip 30.4% -> 39.1%; max_steps rate up 1.5% -> 3.5%; writes
  94.7% -> 89.5%.
- Encoder + v2 cascade: 91.5% synthetic, 90.6% real; not better than v2 alone on synthetic.
- Cost and speed: categorize $0.50 / 1k calls, p50 1.18 s (8 concurrent); agent $0.0038 / task, test p50 7.9 s.
- Labels: an operator review of the 142 most disputed real rows confirmed the labels (2 of 1,237 rows changed, every
  arm moves by at most 0.2 points, no paired verdict changes). Headline numbers stay on the original labels.
- Files: `results/stats_synth8k.md`, `results/agent_report_v2.md`, `results/private/stats_golden2.md` (aggregates).

## Easter egg: the cheap model beat the expensive one

Haiku ties Sonnet and Opus on both data sets at a fraction of the price, and plain Sonnet loses to Haiku only
because it sometimes answers in prose. The story for the tuned model is therefore "where does self-hosting win"
(privacy, scale, the agent task), not "small beats big on price per call". The first real-data run (116 CSV rows,
2026-12-10 morning) is superseded by the 1,237-row set above.

Results files: `results/categorize_bedrock-*_{base1,json1}.json` and `results/categorize_*_full8k.json`
(synthetic), `results/private/` (real data, gitignored). Enforced JSON: `--arm 'bedrock:<model>?json'`.

## Slide deck draft (slides/index.html), 2026-12-11

Self-contained HTML, works offline: open `slides/index.html` in a browser. Keys: arrows / space, N notes, P presenter
window (notes, next slide, timer), F fullscreen; print gives one slide per page with notes. Edit the
`<section class="slide">` blocks directly; each has an `<aside class="notes">` script.

16 slides plus one backup (monthly cost curves), about 10 minutes: title, hypothesis and bars, HRC's two jobs, data, training and serving (incl. sampling),
evaluation method, v1 results, v1 error analysis, v2 changes, v2 results, Haiku easter egg, cost curve, where the
field is (Qwen3.5-9B, Qwen4-35B-A3B), demo, lessons, next steps.

Placeholders (highlighted yellow until replaced; never fill with guesses):
- v2: filled on 2026-12-12 from section 5.
- Cost: `about 334,000 (categorization; never for the agent)`, `about 3,000 categorization / 1,250 agent households` (from `results/cost/break_even.csv`), `about $0.001–0.002 per household-month of electricity (estimate)`;
  figures `results/figures/cost_vs_accuracy.png` (cost slide) and `cost_curve_categorize.png` /
  `cost_curve_agent.png` (backup slide 17), from `scripts/figures.py`; a dashed box shows until each exists.
- Candidates: `{{QWEN35_RESULT}}`, `{{QWEN4_RESULT}}`. Demo: `{{DEMO_BACKUP}}`. Title: `{{PRESENTER_NAME}}`.

Agent numbers on the error-analysis slide are test + held-out combined (600 tasks, `results/agent_report_v1.md`);
per-intent rates carry wide intervals (23 to 44 tasks each), so they are shown as a pattern, not as headline numbers.
