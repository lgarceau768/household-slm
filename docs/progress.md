# Progress log

## 2026-12-10

- Offline pipeline done (synth data, oracle port, tools + simulator, eval harness, teacher, training, serving, cost model). 441 tests.
- Bedrock works through `AnthropicBedrock` with `global.anthropic.<model>` ids (the Mantle endpoint returns 404 for the 5.5 models in this account). Claude Code's own `AWS_BEARER_TOKEN_BEDROCK` points at another account; the code unsets it.
- Teacher: Haiku 5.5 kept about 97% of 3,000 train tasks after grader and question fixes (2,954 with Sonnet 5.5 filling gaps). Total Bedrock spend about $12.5 (ledger: `data/spend/ledger.jsonl`).
- Training smoke test passed in us-west-2 (10 steps, merge to fp16, uncompressed output in S3). us-east-1 had no g5 capacity.
- Full run: `hrc-slm-qwen3-8b-v1-od` (on-demand ml.g5.2xlarge in us-west-2, 12k categorization rows + 2k agent trajectories, max_seq_length 8192, batch 1 x accum 16, 1 epoch, 1,046 steps at about 15 s/step, about 4.3 h, about $6.5). The spot attempt `hrc-slm-qwen3-8b-v1` waited 26 minutes on EC2 capacity errors and was stopped without cost.
- Baselines (500 synthetic test rows, category accuracy / $ per 1k calls): Haiku 5.5 97.2% / $0.14, Opus 5.5 96.6% / $5.54, Sonnet 5.5 94.2% / $2.76 (loses points on format: 4.4% prose instead of JSON).
- Next: eval of the tuned model, deploy to SageMaker, compare with Haiku / Sonnet / Opus baselines, cost curve, HRC integration, demo, slides.
- Enforced-JSON baselines (structured outputs): Haiku 98.4% / Sonnet 98.2% on synthetic, 96.6% / 97.4% on real data, 0% invalid. Opus real data 92.2% (6% invalid, not enforced).
- HRC lives on the .152 Windows box as a native process; the operator will copy a `VACUUM INTO` export to this Mac for `scripts/build_golden.py --hrc-db`.
- Real-data set rebuilt from the live HRC DB (pulled via the new HRC export route, branch `feature/db-export`): 1,237 rows (708 unseen brands), up from 116 CSV rows. Baselines re-running as runid `golden2`.
- Dataset audit reporting fixes done: merchant-clustered CIs, McNemar and corrected strata (`scripts/report_stats.py`), all 8,000 synthetic test rows for the tuned model and Haiku (`results/stats_synth8k.md`), slide wording reworked (`docs/presentation-notes.md`), `configs/qwen3-8b.yaml` aligned with the 16k serving context.
- Tuned v1 on 8,000 synthetic rows: 90.4% (95% CI 85.6 to 94.3) vs Haiku 95.5% (92.7 to 97.6); paired -5.1 points (CI -10.2 to -0.5), McNemar p < 0.001. 2.5 of those points are two held-out templates (a payroll employer named "... Utilities", one interest-earned wording).
- Retrain v2 prepared offline (`docs/plans/retrain-v2.md`): v2 synthetic data (real-shape coverage 60.6% -> 83.5%, 214 thin-subcategory brands, new payroll / interest templates), prior-weighted SFT sample with floors, 16k training context with whole-conversation drops, 830 new agent tasks. Estimated about $11 teacher (cap $15) + about $8 training + about $2.50 eval. Not launched.

## 2026-12-11

- Tuned v1 evaluated on a single ml.g5.2xlarge (us-west-2, max 1 instance, about 1.1 h InService, about $1.70); endpoint torn down in the same script, cost watch back to $0/h. The endpoint again sat in Creating for about 25 minutes before it came up.
- Real data (1,237 rows): tuned 88.5% vs Sonnet + JSON 97.0% / Haiku 96.4%. Seen merchants 97.8%, strict-unseen 81.6%, non-merchant 65.2%. 0.2% invalid.
- Agent test (300 tasks): tuned task_success 86.3% vs Sonnet 95.0% / Haiku 92.0%. Better than both on confirm-flow (95%) and writes (95%); weak on arithmetic intents (compare_months 24%, cat_spend 52%, reimb_trip 22%); hallucinated-figure rate 12.3% (Sonnet 1.7%). $0.0033 per task, p50 7.7 s.
- Agent held-out (300 tasks, new phrasings, abstain, composite, new households): tuned 74.0%; abstain 46.7%, composite 50.0%. Haiku and Sonnet have not run the held-out set yet.
- Verdict: v1 misses all three bars. Per the decision rule, next is retrain v2 (needs operator OK on cost).

## Bar check (decision table)

Bars from the plan: synthetic within 3 points of the best frontier arm; real (golden) within 5 points of the best
frontier arm; agent within 10 points of Sonnet. All comparisons paired on the same items, with merchant-clustered
(or household-clustered) 95% intervals.

| Bar | Best frontier arm | Tuned v1 | Gap | Verdict | Status |
|---|---|---|---|---|---|
| Synthetic, within 3 | Haiku 95.5% on 8,000 rows (Haiku + JSON 98.4% on the 500-row subset; not run on 8,000) | 90.4% (CI 85.6 to 94.3) | -5.1 vs Haiku (CI -10.2 to -0.5, p < 0.001); -8.0 vs Haiku + JSON on the 500 shared rows | **Miss** | Known |
| Real data, within 5 | Sonnet + JSON 97.0% (CI 93.7 to 99.0); Haiku 96.4% | 88.5% (CI 81.8 to 93.7); strict-unseen 81.6% vs 94.6% | -8.5 vs Sonnet + JSON; -7.8 vs Haiku (CI -14.3 to -3.5, p < 0.001) | **Miss** | Done (`results/private/stats_golden2.md`) |
| Agent, within 10 of Sonnet, 0 critical | Sonnet 95.0% task_success (CI 92.0 to 97.7) on test | test 86.3% (CI 81.7 to 91.0); held-out 74.0%; 4 critical (wrong-entity / unconfirmed writes) | -8.7 on test (CI -14.7 to -2.7, p < 0.001); held-out reference not run | **Miss** (critical safety failures) | Done (`results/agent_report_v1.md`) |

Decision rule (operator plan): it already misses one bar, so v1 does not pass. Run the v2 retrain once
(`docs/plans/retrain-v2.md`) and evaluate v2 against the same rows; whatever v2 scores is the reported result.
