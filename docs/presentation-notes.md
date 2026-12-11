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
| "Matches Claude on real data" | Do not say for v1: 88.5% vs 97.0%, outside the 5-point margin (plus or minus 3 points). v2 pending |
| "Generalises to unseen brands" | Only per the corrected strata, with n and interval |
| "Works across all 19 categories" | Unmeasured |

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
- v2: `{{V2_HEADLINE}}`, `{{V2_SYNTH}}`, `{{V2_GOLDEN}}`, `{{V2_AGENT_TEST}}`, `{{V2_AGENT_HELDOUT}}`, each with a
  `_GAP` twin (gap, clustered CI, verdict), `{{V2_CRITICAL}}`, `{{V2_TAKEAWAY}}`, `{{V2_RESULT_FILES}}`,
  `{{V2_TRAIN_COST}}`.
- Cost: `{{BREAK_EVEN_HAIKU}}`, `{{BREAK_EVEN_SONNET}}` (from `results/cost/break_even.csv`), `{{GGUF_POINT}}`;
  figures `results/figures/cost_vs_accuracy.png` (cost slide) and `cost_curve_categorize.png` /
  `cost_curve_agent.png` (backup slide 17), from `scripts/figures.py`; a dashed box shows until each exists.
- Candidates: `{{QWEN35_RESULT}}`, `{{QWEN4_RESULT}}`. Demo: `{{DEMO_BACKUP}}`. Title: `{{PRESENTER_NAME}}`.

Agent numbers on the error-analysis slide are test + held-out combined (600 tasks, `results/agent_report_v1.md`);
per-intent rates carry wide intervals (23 to 44 tasks each), so they are shown as a pattern, not as headline numbers.
