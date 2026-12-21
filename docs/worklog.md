# Worklog

Chronological record of what was done, by whom (operator / main session / subagent), what it cost and where the evidence
is. Times are UTC. Companion files: operator's own words in [decisions.md](decisions.md), Claude's decisions with
reasons in [decision-log.md](decision-log.md), results and bar checks in [progress.md](progress.md), research in
[research/](research/), plans in [plans/](plans/). Every agent appends here when it finishes a step.

## 2026-12-14 (Monday) to 2026-12-15

### Session start (21:00)
- Picked up from the 12-13 Hermes session notes (docs/open-questions.md "Next session"). AWS credentials refreshed by the
  operator; nothing was billing (no endpoints or training jobs in us-west-2 / us-east-1).
- Saved the Hermes runner scripts (eval, Qwen4 retry, watchdog) into `scripts/runners/` before their 24 h cleanup.
- Fanned out offline subagents: slides, Qwen3.5 critical-failure analysis (`plans/qwen35-criticals.md`), Gemma-4-12B
  prep (`plans/gemma4-run.md`), Qwen4 capacity fallback (InstancePools, `plans/qwen4-reference.md`).
- Finding: all 3 Qwen3.5 criticals are `mark_reimbursable` over-inclusion (one is a task defect: two trips with the same
  name).

### Presentation constraints (21:05 to 21:30)
- Operator: presentation next week; 5-minute talk then 10 minutes of demo/Q&A; problem first, key decisions, what we
  tried, live demo is the major portion. Deck rebuilt by subagents (slides 1-6 main, backup for Q&A), charts and
  architecture/timeline SVGs in `slides/assets/`.

### HRC app on AWS (21:03 to 21:43)
- Operator priority: the HRC app running in AWS with IaC in this repo. Subagent wrote `infra/app_*.tf` (ECS Fargate ARM
  + ALB + EFS + ECR, task role scoped to one endpoint, alarms), `scripts/push_hrc_image.sh`, `scripts/seed_hrc_demo.sh`.
- Applied (operator ok): 35 resources in us-west-2. Image built from a throwaway worktree of the HRC branch and pushed;
  synthetic demo household seeded (184 transactions); service up.
- Checked the demo data against the operator's real files: synthetic (only category names and public brands overlap).
- IP allowlist failed: the operator's network egresses through Zscaler with a changing IP.

### GPU capacity hunt for the demo endpoint (21:18 to 23:04)
- `hrc-demo up|down|status` CLI added (startup time logged to `deploy/startup-times.jsonl`).
- InsufficientInstanceCapacity, no charge each time: us-west-2 g5.2xlarge; us-west-2 g5.2xlarge+g6e.xlarge; us-west-2
  5-type pool (g5.2xl, g6.2xl, g5.4xl, g6e.xl, g6e.2xl); us-east-1 same pool. Teardown fixed to delete every pool model.
- Fable research workflow (8 agents): `research/2026-12-14-capacity-and-innovation.md` (G7/G7e families, Mac fallback,
  write gate, cascade, quantization ladder, model alternatives).
- Operator: North America only (latency). Model copied to us-east-1, us-east-2, ca-central-1 buckets; parallel deploys.
- **ca-central-1 (Montreal) came up on ml.g6e.xlarge in 12.3 min** (22:51 to 23:04). Smoke ok (agent call 2.0 s).
  us-east-2 attempt torn down. `app_sagemaker_region` added so the app calls a cross-region endpoint.

### CloudFront front door (23:20 to 23:35)
- `infra/app_cdn.tf`: CloudFront (HTTPS on *.cloudfront.net) + basic auth (only a SHA-256 in the function), ALB
  accepts only CloudFront's origin-facing prefix list with a secret header; Authorization not forwarded to origin.
  Applied with operator permission (two applies). Header whitelist fixed for HRC's CSRF check.
- Verified: 401 without password, ALB unreachable directly, page loads in a real browser, Ask runs on the Montreal
  endpoint (3 tool calls, correct answer, 10 s).
- Found: held-back merchants were already categorized (issuer fallback), weekly check-in needs Claude (no key on AWS).

### Operator's live test (23:40 to 23:55)
- Wrong what-if reasoning (claimed a recategorization would lift Home & household F to B; it was already counted there,
  ratio and grade invented); "Dining" vs "Dining & bars" search miss without retry; correct refusals (out of scope,
  prompt injection, delete-all); figure check flags correct sums. Recorded on the check-in page.

### Iteration v3 (23:57 onwards)
- Cost watch every 10 min (`scripts/aws_cost_watch.py` + endpoint/training listing in four regions).
- Pipeline v3 (subagent): write gate, category-name normalization with hints, the corrected search example.
- Paid eval on the Montreal endpoint (pipeline v3 vs v2 control, 600 agent tasks) and Bedrock Haiku/Sonnet (v3):
  Qwen3.5 89.0% / 89.3% (v3) vs 89.7% / 88.7% (v2), criticals 5 -> 3; Haiku 94.7%, 11 criticals; Sonnet 97.1%
  (484/600, spend cap). Weakest intent: compare_months 24-50% (the model hand-sums transaction lists).
  `results/agent_report_pipeline_v3.md`. Cost about $3 GPU + $14.07 Bedrock.
- Probes v3 (subagent): 150 tasks from the live failure classes, 40-task dev slice + 110 locked. Dev: Sonnet 78.8%,
  Qwen3.5 75.0%, Haiku 70.0%; what-if weak for all; Qwen3.5 made a write in 30% of must-refuse tasks.
  `results/probes_v3_report_dev.md`.
- Montreal endpoint torn down 00:39 (D1).

### Operator decisions D1-D9 (00:40)
- mark_reimbursable removed from the model entirely (operator): pipeline v3 drops the tool; reimbursement questions point
  to the app's trip card; grader v3 for those intents; criticals 14 -> 0 across arms by construction
  (`results/agent_report_no_reimb.md`); HRC patch prepared, not applied.
- D2 Mac fallback: HRC `LLM_BASE_URL` option committed on the HRC branch; `scripts/mac_fallback.sh`; blocked by the
  18 GB download over Zscaler (~0.1 MB/s) and an MLX/anaconda MPICH abort (`plans/mac-fallback.md`).
- D7 MiniCPM5-15B-A2.5B reference and the model bake-off prep (`plans/minicpm5-reference.md`,
  `plans/model-bakeoff.md`): picks Qwen3.5-4B (size ablation) then MiniCPM5-2B.
- D8 seed fix: held-back merchants' issuer category blanked; HRC commit 3513ddf + Dockerfile patch; image d990658f3e3b
  rebuilt and pushed; EFS demo DB wiped and re-seeded (9 transactions from 5 merchants uncategorized).
- v3 data (Fable subagent, `plans/retrain-v3.md`): 18,597 train / 914 dev; compare_months quotes report-card totals,
  what-if from tool numbers, injection-safe refusals, 300 new brands, Misata pool rows; teacher $11.41.

### Overnight window (00:48)
- Operator refreshed credentials (expected to last to about 12:45 UTC). No deploy after 10:30, watchdog tears down every
  hrc-slm endpoint in four regions after 11:45.

### Training v3 (01:00 onwards)
- Launched `hrc-slm-qwen35-9b-v3` (ml.g6e.2xlarge) and `hrc-slm-qwen35-4b-v3` (ml.g6e.xlarge) in us-west-2: both
  "waiting for capacity". Duplicates in us-east-1 (g6e) and on g7e were launched at 01:27-01:32, then stopped at 01:34
  on the operator's request (only one job per model; only this project's hrc-slm jobs touched). No training has billed.

### Costs (as of 01:33)
- Project total about $165: Bedrock $111.21 (spend ledger, all project calls), SageMaker training $39.26, eval endpoints
  $7.57 (Cost Explorer by usage type), today's Montreal endpoint about $4, app about $1.70/day, S3 about $1. The rest of
  the account (SageMaker Studio storage/JupyterLab, us-east-2 endpoints, Lightsail) is not this project.

### Technical docs pass for rubric III (01:45, subagent)
- Brought `docs/tech/` up to date: new `pipeline-v3.md` (pipeline v3 without the mark_reimbursable tool, category normalization, step guard, grader v3, probes v3 and dev results) and `production.md` (CloudFront + basic auth, ALB, Fargate + EFS, SageMaker in any North-American region via InstancePools, `hrc-demo up|down|status`, startup-time log, running cost, Mac fallback status).
- Extended `api.md` (HRC app contract: body, sampling per lane, tools by pipeline, `LLM_BASE_URL`), `data.md` (v3 data recipe), `model.md` (Qwen3.5-9B, v3 jobs, 4B, MiniCPM5), `costs.md` (method and v3 spend), `sampling.md`, `deployment.md`, `inference-pipeline.md`, the tech index and a root README section.
- Numbers come from existing results files and plans only; v3 9B/4B, MiniCPM5, locked probes and Mac fallback results are `{{PLACEHOLDER}}`s (`grep -rn "{{" docs/tech`). No model, endpoint or AWS call; nothing billed.

### Training capacity (01:00 to 02:55)
- On-demand v3 jobs waited for capacity: us-west-2 g6e.2xlarge / g6e.xlarge (1h45m), g7e.2xlarge (4B, 30 min),
  then ca-central-1 g7e.2xlarge (9B) and us-east-1 g7e.2xlarge (4B). All stopped while pending ($0).
- Operator (02:50): switch to **managed spot training**. Launched `hrc-slm-qwen35-9b-v3-spot` (g6e.2xlarge) and
  `hrc-slm-qwen35-4b-v3-spot` (g6e.xlarge) in us-west-2, max runtime 5 h, max wait 10 h, checkpoints to S3 so an
  interruption resumes. `scripts/runners/overnight_v3.sh` (JOB_REGION aware) deploys, evaluates and tears down each.
- Sonnet pipeline-v3 held-out completed as runid test_heldout_v3full (300/300, $7.10).

### Overnight results and clean-up (02:57 to 09:30)
- 4B v3 trained on spot g6e.xlarge (9,911 s); 9B spot g6e.2xlarge and g6e.4xlarge hit EC2 capacity errors, 9B moved to
  spot **g7e.2xlarge** and trained at about 5.4 s/step (7,459 s, 35% spot saving).
- Runners deployed with the region/GPU fallback: 4B came up in ca-central-1 on g5.2xlarge, 9B in us-east-2 on
  g5.2xlarge (us-west-2 had none; ca-central-1 quota taken by the 4B). Agent, probes (dev + locked), golden, synthetic,
  Misata evals; both endpoints torn down (TEARDOWN OK).
- Bedrock re-runs on the final pipeline: Sonnet test, Haiku test and held-out (`*_v3nr`); Sonnet held-out `_v3full`.
- Results and caveats: [handoff-2026-12-15.md](handoff-2026-12-15.md).
- Clean-up: no hrc-slm endpoints/configs/models/training in four regions; deleted stale us-east-2 alarms, stopped jobs'
  S3 data/code, regional model copies, the ca-central-1 bucket created on 12-14. App scale-to-zero left for the
  operator (needed a permission prompt).

### v3 results into deck and docs (2026-12-15)
- Filled the v3 placeholders from `results/` (synthetic, golden aggregates, Misata, `results/v3/` agent runs, locked probes, no-reimbursable live, training times): `slides/index.html` (slides 4, 5, 8, 11, 12, 13), `docs/tech/` (costs, model, pipeline-v3, production, README), `docs/presentation-notes.md`, `docs/progress.md` (new "2026-12-15 (v3)" section and bar rows). MiniCPM5 left as "not run".
- Slide 5 headline is Qwen3.5-9B v3: meets synthetic (+2.0 vs Haiku), golden (-1.6 vs Sonnet + JSON, design caveat in notes) and both agent gaps, "misses on 1 critical"; v1, v2, v2c kept as history. Timeline gained the spot-training lesson (13 steps, 7 columns).
- Rendered with headless Chrome through a short-timeout static server (stopped by task id); screenshots `slides/review/v3-slide-{04,05,08,11,12,13}.png`. No AWS, model or endpoint calls; nothing billed.

## 2026-12-15

### hrc-demo switched to the 9B v3 model and the 4-region pool (D13)
- `hrc_slm/demo_cli.py`: default model is `hrc-slm-qwen35-9b-v3-g7es` (source bucket us-east-2, where it was trained and deployed); `up` tries us-west-2, ca-central-1, us-east-2, us-east-1 with the InstancePools fallback in each, copies the merged model into the region's default bucket when `config.json` is missing (ported from `scripts/runners/overnight_v3.sh`), cleans up a failed region, uses the existing service role outside us-west-2, and prints the terraform command for `app_sagemaker_endpoint` / `app_sagemaker_region` (never runs it). The landing region comes from the deploy record, so `status` and `down` find it (no record: they sweep all four regions; `down` also deletes pool models -p2..-p5). `--region` pins one region.
- `infra/variables.tf` `model_s3_key` default is now the v3 path (the IAM read scope follows it; it only covers the us-west-2 bucket, other regions use the service role). Slides and `docs/tech/production.md` no longer name v2c/ca-central-1 as the demo model. Tests in `tests/test_demo_cli.py`. Offline only; no AWS calls, nothing billed, not committed.

### Spot eval (D12, build only, no AWS call)
- Built `python -m hrc_slm.eval.spot_eval` (`launch` with `--dry-run`, `status`, `fetch`) and the container entry `hrc_slm/eval/spot_eval_job.py`: a managed-spot training job on the AWS vLLM DLC downloads the merged model from an input channel, patches the chat template to thinking-off, starts vLLM on localhost with the endpoint profile's flags (qwen3_coder parser, 16k context, bf16), runs the chosen sets through the unchanged `SageMakerArm` / `SageMakerChatClient` (transport swapped for a localhost one), and writes result files with the endpoint names and format. Results go to the checkpoint dir, so a spot interruption resumes and finished sets are skipped; `fetch` copies them into `results/` without overwriting.
- Docs: `docs/tech/spot-eval.md` (command, why the vLLM DLC over LMI / training DLC / own image, cost per run: about $1.75 to $2.80 for the agent sets on g7e spot, $8.40 hard cap). Tests: `tests/test_spot_eval.py` (25, offline). Nothing run on AWS; UNVERIFIED items (image entrypoint, CUDA 13.2 on the host, vLLM 0.35 vs 0.33 parity) are listed in the doc, with a smoke and a parity run to do first.
### v3.1 create_rule data pass and runner (D11, offline only)
- Confirmed the remaining critical from `results/v3/`: every failing create_rule task on the 9B and 4B v3 runs omitted `field`, so the rule matched raw bank text, updated 0 charges, and the model then searched and wrote again (9B critical: test-0-00081; 4B: test-0-00063). Details and the task list: `docs/plans/retrain-v31.md`. The sft_v3 data caused it (113 of 236 create_rule records omit field, 50 use description, 9 write or verify after the rule).
- Added `scripts/make_create_rule_v31.py` (320 train + 30 dev template trajectories through `run_task`, no teacher call, no cost) and a `--v31` flag on `scripts/build_sft_v3.py` (`build` / `check`; writes `data/sft_v31`: 18,754 train records, 163 legacy create_rule trajectories dropped, categorization rows unchanged). `check --v31` passes; no test, held-out or probe create_rule merchant or question is used.
- Added `scripts/runners/v31.sh` (spot g7e.2xlarge train `hrc-slm-qwen35-9b-v31`, wait, patch template, deploy with the pool, agent test + held-out only on pipeline v3 / grader v3, report, trap teardown). `DRY_RUN=1` prints the plan. **Not run**: AWS credentials expired. Tests: `tests/test_retrain_v31.py`.

- 13:49 UTC: security review of 5ae19c3. Fixed bucket-owner checks in hrc-demo's model copy and path containment in spot_eval fetch. Open: scripts/runners/v31.sh syncs to sagemaker-<region>-<account> without an owner check (only on its fallback-region path); not edited while the v3.1 run is executing it. Fix after the run: head-bucket --expected-bucket-owner before the sync, skip region on failure.

## 2026-12-15 (v3.1 gets the sum tool)

### sum_transactions in pipeline v3, v3.1 data and runner (operator: "add the sum tool to v3.1"; offline only)
- Why: the v3 9B and 4B models add long lists of amounts themselves and fail multi-step arithmetic (reimb_trip trip totals 16/23 and 11/23, compare_months, composite, probe_week date-range sums); Claude gets about 97%. The retrain that was running (create_rule only) was stopped; v3.1 now carries the create_rule fix **and** the sum tool.
- Tool: `sum_transactions(ids: string[1..200])`, read-only, pseudo-route `LOCAL sum`, result `{count, total, missing_ids, items[{id,date,merchant,amount}]}` (total keeps the sign of search amounts, rounded to cents; unknown or future ids go to `missing_ids`; duplicate ids count once). `schema.SUM_TOOL` is offered by `tools_for("v3")` only; `TOOLS` and what pipeline v2 sends are unchanged, and under v2 a call to it is an unknown-tool error. `sim.HouseholdSim._sum_transactions` and the pure `sim.sum_result` implement it. Grader v3 treats it as a read tool (no write, no critical; its total grounds a figure; item amounts are exact-only). The step guard needs no change (identical repeats are blocked like any read).
- Pipeline v3 text: the search_transactions description no longer says "sum the returned amounts yourself"; it points at sum_transactions (`pipeline.TOOL_DESCRIPTIONS`). v3 is therefore not byte-identical to the earlier v3 runs any more (tool list and that sentence); v2 is.
- Data: `scripts/make_sum_v31.py` (transform of existing trajectories plus template trajectories on train households) wired into `build_sft_v3.py build|check --v31`. Counts and checks in `docs/plans/retrain-v31.md`.
- Runner: `scripts/runners/v31.sh` now trains `hrc-slm-qwen35-9b-v31s`, runs test + held-out + the locked probes (runid `probes-v3-locked-v31`) on pipeline v3, and reports against the v3 9B. Security finding from the 13:49 entry fixed: `head-bucket --expected-bucket-owner` before the regional sync, region skipped on a failed check or a failed sync. `DRY_RUN=1` still works. Not run: no AWS, Bedrock or network call; not committed.

- 14:12-14:16 UTC: demo app deployed from HRC main (image 11a1d2c4a28b, with sum_transactions). Scaled to 0, wiped /data/money.db* on EFS with a one-off ECS task (the old DB had our latency_ms migration at the slot main's discretionary migration now uses), reseeded the synthetic household, scaled back to 1, /api/health 200 via CloudFront.
- 14:12-14:30 UTC: D12 spot-eval smoke (job hrc-slm-eval-spotsmoke-9b-v3-1215-081207, ml.g6e.xlarge spot, 404 billable s, about $0.29): container path works end to end; 5/5 agent_test tasks graded the same as the recorded endpoint run. Full parity run (agent_test, about $2) still to do before using it for reported numbers.

- 16:49-17:34 UTC: v3.1 (hrc-slm-qwen35-9b-v31s: create_rule fix + sum_transactions) evaluated. Training 5,598 billable s (about $6.53, spot g7e). The first eval attempt was killed with the session at 16:47 before saving scores (endpoint torn down); the rerun used ml.g5.2xlarge in us-east-2. TEARDOWN OK, no hrc-slm endpoints or training jobs left in the four regions.
  - Grader v3 (report: results/agent_report_v31_grader_v3.md): agent test 99.7%, held-out 97.0%, 0 criticals (v3: 96.3 / 93.3, 1 critical; Sonnet: 99.3 / 98.0, 0). Paired against v3 on 600 tasks: 26 gained, 5 lost (exact McNemar p = 0.0002). reimb_trip 16/23 to 23/23, create_rule 29/34 to 34/34, compare_months 34/39 to 38/39, composite 22/30 to 27/30; abstain 57/60 to 54/60.
  - Locked probes 96.4% (v3 98.2%, Sonnet 80.9%), 0 criticals.
  - Caveats: the fixes were chosen from failures on these same test and held-out sets; Sonnet and v3 ran without sum_transactions; categorization (synthetic, golden, Misata) has NOT been measured on v3.1. results/agent_report_v31.md is grader v2 (94.5% overall, v3 91.2%, Sonnet 95.0%).
  - Correction to a chat answer earlier on 2026-12-15: its probe figures (9B 77.3%, 4B 76.4%) and "what-if about a third right, no tool can re-grade" used the older saved grade. set_budget_target's preview does re-grade; under grader v3 what-if is 9B v3 100%, 4B v3 95.5%, Sonnet 45.5%, Haiku 50.0%.

- 17:46-18:44 UTC: v3.1 categorization on a temporary endpoint (scripts/runners/v31_cat.sh, ml.g5.2xlarge, us-east-2; TEARDOWN OK, no hrc-slm endpoints in the four regions; about $1.5 at $1.52/h).
  - Synthetic 8k 96.8% (v3 97.5, Haiku 95.5); golden 1,237 94.3% (v3 95.4, Haiku 96.4, Sonnet + JSON 97.0); Misata 2,000 96.0% (v3 96.0, Haiku 98.5). Reports: results/stats_synth8k_v31.md, results/external/stats_misata1_v31.md, results/private/stats_golden2_v31.md (aggregates only, not committed).
  - So v3.1 meets all three bars with one model: synthetic within 3, golden within 5 (2.7 behind Sonnet + JSON), agent within 10 of Sonnet on both sets with 0 criticals. It gives up 0.7 points synthetic and 1.1 golden against v3.
- hrc-demo default, infra model_s3_key and production.md now name v3.1. The model was copied to us-west-2. The Terraform role in AWS is still scoped to the v3 key: us-west-2 deploys of v3.1 need a terraform apply first (not run).

- 19:03 UTC: D15 (live rehearsal) put on hold by the operator before anything ran. A terraform plan was made and its file deleted; no apply, no endpoint. D16 (record the rehearsal as the backup) waits with it. D17: the "$0 for months with no data" behaviour is left as is and reported.

- 19:10 UTC: cascade with the 9B v3.1, merged offline from saved results ($0, encoder threshold 0.98 unchanged): synthetic 95.1% (v3.1 alone 96.8), golden 94.5% (94.3), encoder answers 34.5% / 53.0% of rows. Meets both categorization bars. results/stats_synth8k_v31_cascade.md; slide 18 updated.

- 19:13-20:09 UTC: Gemma-4-12B smoke (hrc-slm-gemma4-12b-smoke, spot ml.g7e.2xlarge, us-east-2; 21 min waiting for the GPU, 1,441 billable s, about $1.68). 30 steps on the 200 longest v3.1 conversations: no OOM, loss 0.62 to 0.42, eval loss 0.243, trainable tokens 1.2%, BOS check passed, merged model saved. Serving not tested.
  - Speed: 50 s/step, about 2,090 tokens/s. Unsloth reports flash attention is not supported for this model and falls back to sdpa.
  - Full run re-estimated: about 28,700 rows and 68M tokens, so about 9 h training + 0.7 h dev evals + start-up, roughly 10 h (an upper-side guess: it assumes short rows run no faster than long ones). About $29 at the spot discount seen so far (billable/wall 0.69), up to about $42 without it, plus $4 to $6 for evals. Over the $30 stop, so NOT started.

- 20:11-20:20 UTC: operator stopped the experiments here (Gemma full run not done) and asked for a detailed presentation update. Deck: every placeholder filled or removed; speaker notes for slides 1 to 6 rewritten as "Say" and "If asked"; slide 7 is now a question-to-slide index; slides 19 and 21 have new charts with v3.1 (scripts/fig_headline.py); overflow fixed on slides 8, 13, 14, 15, 19, 26 and 29. Corrections: slide 2 named a tool that does not exist; slide 9 said "all Terraform" though hrc-demo starts the endpoint; slide 10 said no failure was tuned away; slide 16 left out grader v3; the v2 notes said "there is no v3"; slide 5 now states we went past the one planned retrain. docs/presentation-notes.md rewritten to match.
- Misata cascade with v3.1, offline, $0: 95.7%, 19% of rows answered by the encoder.
- Deleted the Gemma smoke job's model, checkpoints and code from S3 (us-east-2). It can be recreated for about $1.70.

- 21:45-21:50 UTC: operator asked to turn the app off and stop billing. Added `app_paused` to the Terraform and applied it (0 added, 2 changed, 6 destroyed): ECS task count 0, ALB with its listener and rule and 3 alarms removed, CloudFront disabled. EFS data, image, CloudFront address and password kept. Verified: 0 tasks, no ALB; no hrc endpoints or in-progress training jobs in the four regions. The D15 role change was left out (applied with the v3 `model_s3_key`). Still billed: storage only, about 177 GB of models and data in S3 plus small EFS and ECR amounts. Resume with `app_paused = false` and apply; not tested yet.

## 2026-12-20: rehearsal-day task log

Status as of the latest update. [x] done, [~] in progress, [ ] open, [?] waiting on the operator.

| # | Task | Status | Notes |
|---|---|---|---|
| 1 | Endpoint on for rehearsal (`hrc-demo up`) | [x] | us-east-2, ml.g5.2xlarge, 13.7 min to InService, smoke ok. ca-central-1 failed first: a pinned region does not copy the model (known issue in docs/demo.md). Billing about $1.52/h until `hrc-demo down`. |
| 2 | Unpause HRC app on AWS, point it at hrc-slm-demo / us-east-2 | [x] | terraform apply: 7 added, 4 changed, 1 destroyed (task definition replaced). CloudFront answers 401 (basic auth), service 1/1. |
| 3 | README + docs/demo.md rewritten for v3.1 | [x] | 9317829. Stale and not yet fixed: docs/RUNBOOK.md, docs/tech/overview.md, docs/tech/README.md status sections. |
| 4 | Deck rebuilt (18 slides) + docs/speaker-script.md | [x] | 60d76c5, rendered 1600x900, no overflow. |
| 5 | Public repo lgarceau768/household-slm (household-slm branch only, as main) | [x] | gitleaks: 1 false positive. Private repo's main/archive branches (work-related PR-review project) stay private. Pushed 60d76c5. |
| 6 | Class PR "Final Project - Luke Garceau" (base luke-garceau-assignment-11) | [?] | Draft in worktree ~/Code/personal/llm-classwork-final (commit b684f30, PR_BODY.draft.md). Needs: re-pin to the latest public commit, link the speaker script, the operator's own pros/cons for Decisions 1 and 2, the operator's review, then push + open. |
| 7 | Live side-by-side categorization run | [x] | results/demo/demo_20261220T103600.json. Tuned 5/5 + 4/4, Haiku 5/5 + 2/4, Sonnet 4/5 + 4/4. The grader passed a wrong "biggest merchant" answer from the tuned model (rent $1,775 vs Adorama $1,983.73): skip it or say so live. |
| 8 | Categorization web showcase (Streamlit, demo/categorize_app.py) | [x] | a09f363 + 02d122c. Live browser check: Gerber row on all three arms (1.4 to 2.5 s). Security review fix: arms/endpoint fixed at launch, allowlist sagemaker:/bedrock:claude-*, served on 127.0.0.1 only. Speaker script step 0:30 to 2:30 now uses it. |
| 9 | Weekly check-in on Qwen (HRC feature/checkin-sagemaker) | [x] | Live image 2bcc74da0f4d. First live tries failed: 1,024 cut-off, then 60 s timeouts under load, and every reply had a malformed JSON tail (stray backtick or missing final brace). Fix: greedy, 1,024 tokens, shape-only JSON repair (4 tests, 388 pass). Live: HTTP 200 in 9.7 s; the figure check flagged one self-computed figure. HRC branch not pushed. Unevaluated output. |
| 10 | In-app Refresh reset for the held-back merchants (D6 B) | [ ] | Not chosen; D6 A (terminal or web showcase) is the plan. |
| 11 | Full end-to-end rehearsal (5-min talk + demo), record it as the backup | [ ] | After 8 and 9. |
| 12 | Teardown: `uv run hrc-demo down`, `app_paused = true` + terraform apply, cost watch $0/h | [ ] | Same session, after the rehearsal. |
| 13 | Record the operator's 12-20 decisions in docs/decisions.md (transcribe only) | [ ] | |

### 2026-12-20 afternoon: rubric pass

| # | Task | Status | Notes |
|---|---|---|---|
| 14 | Independent rubric audit of the public repo | [x] | ~84/100 before fixes; gaps: uncommitted headline evidence, stale tech docs, no production proof, 2 clean-clone test failures, no recording |
| 15 | Evidence + docs fixes (audit top 10, minus recording) | [x] | a90c97a..aae3abb: grader-v3 report reproduces 99.7 / 97.0 / 0; deploy records + startup times + 12-20 demo run committed; tech docs, RUNBOOK, progress on v3.1; infra parser qwen3_coder (terraform plan: no changes); clean-clone tests |
| 16 | Deck rebuilt around the rubric (10 talk + 11 backup) + speaker script | [x] | 13e26ba; scripts/check_deck_layout.py: no overlap/clip/out-of-bounds at 8 viewports incl. 2156x1103 (shown to fail on the old deck) |
| 17 | Class PR #376 re-pinned to the latest public commit | [x] | Pinned 387a126, evidence section added; body updated |
| 19 | Detailed Q&A prep (61 questions, cheat sheet, backup-slide notes) | [x] | 9566e84; layout check PASS. Flags: cost pass mark (<= 20% of frontier) fails at one household; demo alarms have no SNS target; break-even uses the earlier 9B speed |
| 18 | Recorded rehearsal (backup + audit gap) | [ ] | Operator records the end-to-end run; then link it from README and the PR |
| 12 | Teardown | [~] | 2026-12-20 17:09 UTC: endpoint hrc-slm-demo deleted (us-east-2), cost watch $0.00/h for hrc-slm. Left running on purpose for the next day (operator): HRC app on AWS (ECS + ALB + CloudFront, cents/h; Ask/categorize fail until the endpoint is up) and the local categorization page (localhost:8510). Restart: `uv run hrc-demo up --region us-east-2 --model-s3 s3://sagemaker-us-east-2-<account-id>/hrc-slm/models/hrc-slm-qwen35-9b-v31s/output/model/merged/` (~14 min; the app already points at hrc-slm-demo / us-east-2). Final teardown still owed: app_paused = true + terraform apply, stop the local page. |

## 2026-12-21

- D8 (LoRA adapter): B. The v3.1 adapter (111 MB, over GitHub's 100 MB file limit) is a release asset at https://github.com/lgarceau768/household-slm/releases/tag/adapter-v3.1; PR #376 carries its config, model card and SHA256SUMS in `household-slm-final-project/adapter/` (commit c642a8e). The adapter is in us-east-2 S3, not us-west-2. Download from the release verified against the checksums.
- Endpoint restart (12-21): quota, not capacity, blocked it. The course account allows 1 instance per GPU type per region, and other people's endpoints (`pm-story-ep` in us-east-2, `ura-*` in us-east-1) held ml.g6.2xlarge and ml.g6e.xlarge; CreateEndpoint with InstancePools fails if any pool type is at its quota. us-west-2 had no capacity. Fixed the cross-region model copy (8c92ed2) and added `--instance-pool` (1e16141). Landed on ml.g5.2xlarge in us-east-2 in 13.8 min, smoke ok. Restart command now:
  `uv run hrc-demo up --region us-east-2 --model-s3 s3://sagemaker-us-east-2-<account-id>/hrc-slm/models/hrc-slm-qwen35-9b-v31s/output/model/merged/ --instance-pool ml.g5.2xlarge,ml.g5.4xlarge`
- The model also has a copy in us-east-1 now (19.3 GB, about $0.45/month).
