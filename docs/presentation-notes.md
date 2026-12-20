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
| "Qwen3.5-9B passes the bars" | Do not say: it meets synthetic (94.2%, -1.3 vs Haiku, tests disagree) and both agent gap bars at the point estimate; it misses real data (90.7%, -6.3 vs the best arm) and the zero-critical rule (3) |
| "Qwen3.5-9B matches Claude on synthetic data" | Do not say: -1.3 points, CI -4.8 to +2.1, but McNemar p < 0.001; say "within the 3-point bar, tests disagree" |
| "The encoder cascade beats the tuned model" | Do not say: 91.5% vs v2 alone 92.4% on synthetic; say "takes 34.5% to 53.0% of rows off the GPU at about the same accuracy" |
| "Independent data confirms we are close to Claude" | Do not say: on Misata tuned v2 is 92.2% vs Haiku 98.5% (-6.2); say "same ranking as our own sets" |

## v3.1, the headline model (2026-12-15): what to say and not say

| Claim | Status |
|---|---|
| "One model meets all three bars" | Safe. Synthetic 96.8%, real 94.3%, agent 99.7% / 97.0%, 0 critical failures |
| "It beats Claude" | Do not say. Synthetic +1.3 vs Haiku: CI -0.8 to +4.0 but McNemar p < 0.001, so the tests disagree. Real data is 2.7 behind Sonnet + JSON and 2.0 behind Haiku (CI -4.3 to -0.4) |
| "Level with Sonnet on the agent" | Safe with the caveat: 98.3% vs 98.7% on 600 tasks, but only our model had the sum tool |
| "A fifth of Sonnet's cost" | Only per agent task while the endpoint is busy ($4.30 vs $22.84 per 1,000). Haiku is $1.24 |
| "A fair one-shot test" | Do not say. One retrain was planned, we did several, and the last fixes came from failures on these same agent sets |
| "Best Claude on synthetic is 95.5%" | Say "on all 8,000 rows". Haiku + JSON ran on 500 rows only: 98.4%, v3.1 97.8% on the same rows |
| "The cascade works" | Safe: 95.1% synthetic, 94.5% real, 34.5% and 53.0% of rows off the GPU; merged offline, not run live |
| "We tested Gemma" | Say "smoke test only": it trains on our data; a full run was about 10 h and $35 to $50 in total, so we stopped. No accuracy number |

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

## 6. Qwen3.5-9B (same v2 data, same rows and tasks), 2026-12-13

From `docs/progress.md`, `results/stats_synth8k.md`, `results/agent_report_qwen35.md`, `results/private/stats_golden2.md`.

- Synthetic 94.2% (CI 90.8 to 96.9) vs Haiku 95.5%: -1.3 (CI -4.8 to +2.1), McNemar p < 0.001: within the bar, tests disagree.
- Real data 90.7% (CI 83.9 to 95.7): -5.7 vs Haiku (CI -11.9 to -1.6), -6.3 vs Sonnet + JSON: misses the 5-point bar.
- Agent (grader v2): test 89.7%, held-out 88.7% vs Sonnet 96.0% / 94.7%: -6.3 (CI -10.3 to -2.7) / -6.0 (CI -9.7 to -2.3); overall 89.2% vs 95.3%. 3 critical (Sonnet 1, Haiku 14). Abstain 83.3%, composite 83.3%, compare_months 30.8%, hallucinated-figure rate 6.0%.
- Cost and speed (g5.2xlarge, eager mode): categorize $0.64 / 1k calls, p50 1.5 s; agent $0.0047 / task, p50 10.3 s.
- Criticals: all three are over-inclusive `mark_reimbursable` writes (`docs/plans/qwen35-criticals.md`); one is an ambiguous task.

## 7. Encoder cascade and the external (Misata) set

- Encoder alone 69.0% synthetic, 85.0% real; cascade with v2 91.5% (CI 87.2 to 95.0) synthetic, 90.6% (CI 84.3 to 95.4) real; the encoder answers 34.5% (synthetic) and 53.0% (real) of rows at threshold 0.98 (`results/categorize_cascade-*v2_full8k.json`).
- Misata (2,000 rows, 1,472 merchants, CC BY 4.0; `results/external/stats_misata1.md`): Haiku 98.5%, Haiku + JSON 98.4%, Sonnet + JSON 98.4%, Sonnet 95.8% (2.6% invalid), tuned v2 92.2% (-6.2 vs Haiku, CI -8.9 to -4.0), encoder 62.1%. 9B v3 and v3.1: 96.0% each (v3.1 -2.5 vs Haiku, CI -5.2 to -0.1); v3.1 cascade 95.7%, 19% of rows off the GPU. 835 other Misata rows are in v3 and v3.1 training.

## Easter egg: the cheap model beat the expensive one

Haiku ties Sonnet and Opus on both data sets at a fraction of the price, and plain Sonnet loses to Haiku only
because it sometimes answers in prose. The story for the tuned model is therefore "where does self-hosting win"
(privacy, scale, the agent task), not "small beats big on price per call". The first real-data run (116 CSV rows,
2026-12-10 morning) is superseded by the 1,237-row set above.

Results files: `results/categorize_bedrock-*_{base1,json1}.json` and `results/categorize_*_full8k.json`
(synthetic), `results/private/` (real data, gitignored). Enforced JSON: `--arm 'bedrock:<model>?json'`.

## 8. Live test, pipeline v3, probes, no reimbursable tool (2026-12-14)

All from results files and plans; the v3 retrain results (2026-12-15) are filled in below and in the deck; MiniCPM5 is not run (MINICPM5_RESULT stays "not run").

- Live test findings (docs/plans/probes-v3.md): what-if reasoning error (invented grade projection and ratio), category-name miss ("Dining" vs "Dining & Bars"), correct refusals, week-scoped and confirmation-flow writes, figure check flagging correct sums (app-side, not a model failure).
- Pipeline v3 alone, same Qwen3.5-9B (results/agent_report_pipeline_v3.md): agent test 89.0% and held-out 89.3% against the v2 control's 89.7% (seen) and 88.7% (held-out): flat. compare_months stays low (24.0% test, 50.0% held-out), so the fix is data (retrain v3), not the pipeline.
- No reimbursable tool (operator): 14 critical failures across 150 mark requests in the recorded runs (30 per arm, five arms) become 0 by construction; the v3 replay is a floor, the live run decides (results/agent_report_no_reimb.md).
- Probes-v3 dev slice, 80 task runs per arm (40 tasks under pipeline v2 and the gate-era v3): Haiku 70.0%, Sonnet 78.8%, Qwen3.5-9B 75.0% (CI 55.4 to 83.0). What-if 43.8 / 50.0 / 37.5%, refuse 65.0 / 75.0 / 60.0%. Criticals 6 / 0 / 0 (results/probes_v3_report_dev.md).
- GPU capacity: the 5-type pool failed in us-west-2 and us-east-1; ca-central-1 came up in 12.3 min on ml.g6e.xlarge (deploy/startup-times.jsonl). The count of 4 failed attempts on slide 4 and 13 is from the main session's brief; decision-log "demo endpoint capacity" lists 3 tries in us-west-2 plus us-east-1 and does not give a total.
- Retrain v3 (docs/plans/retrain-v3.md): data only; 13,157 categorization rows and 5,440 agent records; teacher spend $11.41; estimates before the run are in the plan and are not results.
- v3 results (2026-12-15, results/ files; 9B v3 was the headline until v3.1): synthetic 97.5% (CI 95.9 to 98.9) vs Haiku 95.5%, +2.0, meets; golden 95.4% (91.7 to 98.0) vs Sonnet + JSON 97.0%, -1.6, meets. Say in the notes that the v3 data design used aggregate golden error classes, so golden is not a clean held-out read, and that 835 Misata pool rows are in v3 training (Misata: 9B v3 96.0%, 4B v3 95.8%, Haiku 98.5%, v2 92.2%). Agent (final pipeline v3, grader v3), test / held-out: Sonnet 99.3 / 98.0 (0 critical), Haiku 95.7 / 95.0 (9), 9B v3 96.3 / 93.3 (1 critical, create_rule extra write), 4B v3 96.3 / 92.7 (1). Within 10 of Sonnet on both sets, but 1 critical where the bar says 0: "misses on 1 critical". v3 is one change in data and pipeline together.
- Cost per 1k agent tasks: Sonnet $22 to $24, Haiku $1.2 to $1.3, 9B $4.3 to $4.7, 4B $3.5 to $3.7 (g5.2xlarge, eager); p50 latency 9B about 10 s, 4B about 8 s, Claude about 2.8 s (concurrency 4).
- Probes v3 locked 110 (results/probes_v3_report_final_v3.md): 9B v3 98.2%, 4B v3 94.5%, Sonnet 80.9%, Haiku 77.3%; v2-grade column 77.3 / 76.4 / 71.8 / 68.2. 0 writes on must-refuse and 0% invented what-if numbers for both v3 models. No reimbursable tool, live: 9B 29 of 30, 4B 30 of 30, Sonnet 20 of 21 point to the app; none tried the removed tool.
- Training (spot, us-west-2): 9B on ml.g7e.2xlarge 7,459 s (billable 4,846 s, about $5.66); 4B on ml.g6e.xlarge 9,911 s (about $7.17). Lesson: on-demand waited 1h45m with no GPU; spot got one in 5 minutes; Blackwell g7e trained faster.
- Planned, nothing run: MiniCPM5-15B-A2.5B untuned reference (replaces Qwen4), Qwen3.5-4B then MiniCPM5-2B LoRA candidates (docs/plans/model-bakeoff.md, minicpm5-reference.md). Mac fallback: model download failed, no speed or quality number (docs/plans/mac-fallback.md).

## Slide deck (slides/index.html), reworked 2026-12-20 (second pass) for a 5-minute talk plus a 10-minute demo / Q&A block

Self-contained HTML, works offline: open `slides/index.html` in a browser. Keys: arrows / space, N notes, P presenter
window (notes, next slide, timer), F fullscreen; the URL hash (#8) jumps to a slide; print gives one slide per page
with notes. Slides 1 to 10 are the talk (5:00 at 150 wpm); slides 11 to 21 are backup for Q&A, with slide 11 as the
question-to-slide index. Sizes scale with the slide width, so the layout is the same at every screen size; body text is
at least 18 px at 1280x720. The one figure (backup 14) comes from `results/figures/cost_curve_categorize.png`.

Layout check, run after every deck edit (must print PASS): `uv run --with playwright python scripts/check_deck_layout.py`.
It renders every slide at 1280x720, 1366x768, 1440x900, 1536x864, 1600x900, 1920x1080, 2156x1103 and 2560x1440 in
headless Chromium and fails on any box outside the slide, overlapping text, clipped text, text outside its own box, a
box outside its parent, or body text under 18 px at 1280x720. `--screenshots` refreshes
`slides/review/final-slide-NN.png` (1600x900) and `final-slide-NN-2156x1103.png`.

**The word-for-word talk, the live demo script, the pre-demo checklist, what to do if something fails, the Q&A bank,
the reasons behind each decision and the rubric checklist are in `docs/speaker-script.md`.** Each slide's presenter
notes carry the same "Say" text with seconds and start time, plus "If asked" bullets.

| # | Slide | Kind | Rubric line |
|---|---|---|---|
| 1 | Title (Luke Garceau) | main | |
| 2 | 1. The problem: one app, two AI jobs; hypothesis | main | Demo and presentation |
| 3 | 2. Pass marks written before any result; our test sets; one grader; clustered error bars | main | Model functionality (evaluation dataset) |
| 4 | 3. The model: Qwen3.5-9B + one LoRA (rank 16, alpha 16, 1 epoch), 19,154 records, spot training | main | Model functionality (LoRA) |
| 5 | 4. What failed and what fixed it (five turns, every number labelled) | main | Innovation (stretch) |
| 6 | 5. Results vs the pass marks with caveats, and the cost story | main | Model functionality |
| 7 | 6. Where the field is, what this adds, what is next | main | Innovation (field) |
| 8 | 7. Production system: architecture, API, sampling and robustness with the why | main | Environment setup, Inference pipeline |
| 9 | 8. Documentation map | main | Technical documentation |
| 10 | Live demo hand-off: four steps, made-up household, no re-runs | main | Demo and presentation |
| 11 | Backup index (question to slide) | backup | |
| 12 | Every pass mark, every version (v1 to v3.1, 4B) | backup | |
| 13 | Error analysis and live-test findings | backup | |
| 14 | Cost break-even chart and per-model cost and speed | backup | |
| 15 | Data and LoRA training details | backup | |
| 16 | Graders and statistics: how we avoided moving the goalposts | backup | |
| 17 | External data (Misata) | backup | |
| 18 | Other models (Claude tiers, Qwen3-8B, 4B, encoder cascade, Gemma, Qwen4) | backup | |
| 19 | Inference pipeline detail (robustness and efficiency) | backup | |
| 20 | 2026-12-20 rehearsal side-by-side run, including the wrong answer the grader passed | backup | |
| 21 | Lessons | backup | |


Demo prerequisites (details in `docs/speaker-script.md`): the app unpaused; `uv run hrc-demo up` at least 30 minutes
before, then the Terraform command it prints; `uv run hrc-demo status`; the app URL open; `uv run hrc-demo down` after.

## Gaps against the rubric (2026-12-15)

Rubric: `final-project/Final Project Rubric.md` (100 points). What is still missing or weak:

- **Demo:** the 2026-12-20 deck and script are being rehearsed end to end; there is still no backup recording. The 5 and 10 minute timings come from word counts at 150 wpm until rehearsed.
- **Scaling:** no recorded scale-to-zero clip; cold-start time is unmeasured beyond the endpoint start times.
- **Sample outputs:** no slide shows a real model answer; the live demo carries that.
- **Other models:** Gemma has a smoke test only, and the untuned reference was never run.
- Closed since 2026-12-14: LoRA settings and training costs (slides 22, 29), v3.1 and cascade results, Misata for the 9B, the grader and critical-failure decisions, presenter name. The 2026-12-20 second-pass deck (21 slides) passes `scripts/check_deck_layout.py` at eight screen sizes from 1280x720 to 2560x1440 (`slides/review/final-slide-*.png`).
