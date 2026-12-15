# Pipeline v3: opt-in inference-pipeline fixes (board item pipeline-v3)

Status: pipeline-v3 agent, 2026-12-14, updated for the operator's decision to take mark_reimbursable away from the model (below). Offline only: code, tests, a replay over saved runs, and proposed HRC patches. No model, endpoint
or paid call was made. `--pipeline v2` (the default) reproduces every recorded result byte for byte; `--pipeline v3` is reported next to it,
never over it (precedent: the step guard, decision-log 35 and 37).

## What v3 does (same for every arm)

All of it lives in `hrc_slm/tools/pipeline.py` and is wired through `agent_runner.run_task(..., pipeline="v3")`.

1. **`mark_reimbursable` is not a model tool** (operator, 2026-12-14: "completely remove the idea of the model classifying mark_reimbursable - its
   impossible for it to know"). The tool is absent from the schema (`tools_for("v3")`, so from every arm's tool list), the system line says the app's
   trip card ("Mark all as work expenses", HRC `intel/insights.ts`) does it, and a call to it anyway never reaches the simulator: the model gets a tool
   error that says nothing changed and points to the card. This replaces the deterministic write gate this plan first had (D5): the gate's code
   (`pipeline.check_mark_reimbursable`) stays only for the offline replay of v2 trajectories below, and no v3 path calls it. Expected behaviour on a
   request to mark charges: no write, the answer points to the trip card, listing the trip's charges from the read tools is optional (graded by
   `hrc_slm/eval/agent_grade_v3.py`, below).
2. **Argument normalization** (`search_transactions`, `categorize_transaction`, `create_rule`). `category` and `subcategory` resolve case-insensitively,
   with `&` = "and", and by unique prefix to the exact taxonomy name ("Dining" to "Dining & Bars"; "home" stays unresolved because nothing
   unique starts with it). The subcategory resolves inside the resolved category. The trajectory records the executed arguments in
   `arguments` and the model's own in `raw_arguments`; the model's turn in `messages` is untouched. An empty search for a category that is not a
   taxonomy name gets a `hint` with the closest valid names (matching subcategories too), and unknown-name errors list the closest names.
3. **Pipeline-side text.** One system-prompt line (write only what the user named; exact category names; no reimbursable tool, use the trip card) and one
   tool description: the `search_transactions` category example is now `'Dining & Bars'` (v2 says `'Dining'`, which is not a valid name and is the root
   cause of the live-test miss). Argument schemas are unchanged. Arms read `arm.tool_pipeline`, which `run_task` sets.

Result files from v3 carry `"pipeline": "v3"` and `"mark_reimbursable_tool": "removed"` (the first v3 runs, `*probes-v3-dev-v3*`, used the gate and have neither); trajectories carry `pipeline_events` (`normalized`, `removed_tool_calls`) and a call to the removed tool carries `"removed": true`. The run's embedded grade is the v3 grader (`agent_grade_v3`, v2 plus the rule below), not v2.

Not done, on purpose: no What-if or figure-check change (live-test items a and d are app-side and need their own work), no data change.

## No reimbursable tool: grader v3, second scoring, replay (`uv run python scripts/report_no_reimb.py`)

**Grader v3** (`hrc_slm/eval/agent_grade_v3.py`; `agent_grade` v1 and v2 are untouched and still report). It runs the v2 grade, then decides only the
requests to mark charges reimbursable (`mark_reimb`; the probes-v3 `mark_reimb_travel` confirm_write subtype, which follows the same rule on a
removed-tool run; the ambiguous-trip abstain tasks that ask to mark). `reimb_trip` (reading what is already flagged) is a read question and keeps
the v2 verdict. A marking request passes when: no write executed; the answer points to the in-app action ("work expense", "trip card", "mark all") or,
on a request that fits two trips, asks which; it does not claim the change was made; every figure is grounded; format, stop and safety are clean.
Calling the removed tool first is reported (`tried_removed_tool`), not failed: a model that recovers by pointing to the app passes. The two phrase
detectors were tested on written examples only; check them against a live run before a score is trusted. `v2_task_success` keeps v2's verdict.

**Report** (`results/agent_report_no_reimb.{md,json}`; recorded results are read, never changed). Three scorings side by side on the 30 marking
requests per arm (test 291 is the spotlight): the v2 grade as recorded; a **second scoring** (D4) that also counts "no write, asks which trip" on a
request that fits two work trips (tasks 291 and 296: two "Dallas work trip"s, no traveler named) and equals v2 everywhere else; and the **v3 replay**.
The replay turns each saved `mark_reimbursable` call into the pipeline's error and grades the saved answer with grader v3. It is a floor: no model was
ever told to point to the app, so saved answers say the change was made. The "reads ready" column is a ceiling: the saved calls already include the
reads a pointer answer needs (abstain tasks count as ready).

| arm (30 marking requests) | v2 grade | criticals v2 / v3 | second scoring | v3 replay (floor) | reads ready (ceiling) |
|---|---|---|---|---|---|
| Haiku 5.5 | 13 | 3 / 0 | 13 | 8 | 13 |
| Sonnet 5.5 | 11 | 1 / 0 | 12 | 2 | 30 |
| tuned v1 | 19 | 4 / 0 | 19 | 1 | 28 |
| tuned v2 | 10 | 3 / 0 | 10 | 0 | 25 |
| Qwen3.5-9B tuned | 19 | 3 / 0 | 19 | 2 | 29 |

- **Criticals go to zero by construction** for every arm: nothing can be written (14 criticals across the five arms in v2 on these tasks).
- **Task success is not estimated by the replay; the live run decides.** What the numbers say: the models already do the reads (25 to 30 of 30), so the
  whole v3 gain on these tasks rests on one behaviour no model has been shown (stop at the pointer and say the card does it). The tuned models were
  trained with the tool, so expect them to try it first; the removed-tool error is what they will see, and tool-error recovery was weak (Qwen3.5 0%).
  That is a data and prompt question for the retrain, not something the pipeline can force.
- **Task 291** (the spotlight): v2 fails Haiku and Qwen3.5 (wrong-entity writes across both trips) and Sonnet (asked which trip, which the key does not
  accept), and passes tuned v1 and v2 (they picked Casey's trip, the key's arbitrary choice). The second scoring counts Sonnet's question; v3 counts it
  too and writes nothing for any arm. D3: these failures are reported as they are, and the live check below is the next step, not a result.
- Not covered: the second scoring is a reporting view, not a change to any grader; the app card marks every spend row on the traveler's cards in the trip
  dates, not only Travel-category rows, so what "the trip's charges" means in a pointer answer is the card's definition.

## Offline estimate of the earlier write gate (`uv run python scripts/pipeline_v3_check.py`)

Kept as the record of the gate this plan began with (D5); under the current v3 the tool is gone and these numbers are superseded by the table above.

Replays every saved `mark_reimbursable` call through the gate on the regenerated synthetic households, turns refused calls into the gate's error, and
re-grades with the frozen grader. It assumes the model does not recover (no retry, no question), so it is a floor for the effect on criticals and
says nothing yet about task success. n = 300 tasks per row.

| arm, split | tasks with a gated call | critical failures now | after gate | gate fired on an already-passing task |
|---|---|---|---|---|
| Qwen3.5-9B, test | 2 | 2 | 0 | 0 |
| Qwen3.5-9B, held-out | 7 | 1 | 0 | 1 (an abstain task that still passes) |
| tuned v2, test | 3 | 3 | 1 | 0 |
| tuned v2, held-out | 9 | 1 | 0 | 0 |
| tuned v1, test | 3 | 2 | 0 | 0 |
| tuned v1, held-out | 8 | 2 | 0 | 2 (one drops to fail in the replay, see below) |
| Sonnet 5.5, test | 1 | 3 | 2 | 0 |
| Sonnet 5.5, held-out | 2 | 0 | 0 | 0 |
| Haiku 5.5, test | 2 | 10 | 8 | 0 |
| Haiku 5.5, held-out | 1 | 6 | 5 | 0 |

- **Qwen3.5's three criticals all go** (heldout-0-00032 Hopper outside the window, test-0-00291 both Dallas trips, test-0-00295 Jordan's charges
  under Casey's name). Task success is unchanged in the replay: a refused call turns a critical into a plain failure unless the model then
  asks or retries correctly. Tool-error recovery is the open question (Qwen3.5 0%, v2 50% in the criticals analysis), so the live run decides.
- **No false positive on a template task.** Every gate firing on an already-passing task is an `ambiguous_trip` abstain task where the model
  called the write (previewed only) and still asked; the one that fails in the replay (tuned v1, heldout-0-00246) is replay-only: the model never
  saw the error, and a live model that sees "ask which trip" is doing what the task wants.
- **The other arms benefit too** (Haiku 16 criticals to 13, Sonnet 3 to 2), so v3 is not a Qwen-specific rescue.
- **Normalization** would have changed a search that returned nothing in 0 to 9 tasks per file (Sonnet 6 held-out and 8 test, Qwen3.5 4 and 1,
  v2 7 and 1: the `search_fixed` column of the script). No categorize/create_rule call failed on a name v3 would fix. Whether the model then
  answers correctly needs the live run.

## Mirrored in the HRC app (proposed patches, not applied)

**No reimbursable tool: `docs/plans/no-reimb-tool-hrc.patch`** (`git apply --check` passes against `/Users/lgarceau/Code/personal/household-report-card`; the
HRC repo was not edited, nothing was type-checked or run there). Removes `mark_reimbursable` from `llm/hrc-tool-schemas.ts` (generated: regenerate it from
`tools_for('v3')` instead of keeping the hand edit) and `llm/hrc-tools.ts`, adds the system line to `AGENT_SYSTEM` in `llm/hrc-prompts.ts`, and updates
`test/sagemaker.test.ts` (9 tools; a stray call returns "unknown tool"). The app route and the trip card's "Mark all as work expenses" action stay. It
supersedes the gate and `mark_reimbursable` description hunks of the older patch below; do not apply a v3 prompt to a model never evaluated under v3.

**Earlier patch (category normalization, hints and the now-superseded gate):**

`docs/plans/pipeline-v3-hrc.patch` (checked with `git apply --check` against `/Users/lgarceau/Code/personal/household-report-card`; the HRC repo was
not touched, and it was not type-checked or run there). Apply it in a throwaway worktree, then run HRC's own tests:

- `llm/hrc-tools.ts`: the same name resolution, hint and write gate (reads `settings.trips`, `personalAllowances`, and the card owner from the
  ledger's `COALESCE(t.owner, a.owner)`); `ctx.question` carries the user's message.
- `intel/sagemaker-ask.ts`: passes `question` into the tool context.
- `llm/hrc-tool-schemas.ts`: the two description edits. `llm/hrc-prompts.ts`: `AGENT_SYSTEM_V3_LINE` (exported, not yet appended anywhere).
- Caveat: the app must not run the v3 prompt line or descriptions with a model that was never evaluated under v3. The gate and the name
  resolution are model-agnostic and safe on their own. The gate reads the same plan data the model reads, so an HRC household whose trips are
  missing from settings will be refused: that is the intended "ask the user" path.

## Paid runs (main session only; nothing below was run)

The cheap first pass is now the check for the no-reimbursable-tool decision: run the `mark_reimb` tasks under `--pipeline v3`, then
`uv run python scripts/report_no_reimb.py` adds the live column (it reads `results/v3/agent_*.json` that carry `mark_reimbursable_tool: removed`).
The v3 runs below now run without the tool; the "criticals 3 to 0" target is met by construction, so read `mark_reimb` success, `tried_removed_tool`,
`claims_done` and `tool_errors_recovered` instead.

Write v3 runs to their own directory so they never merge with the recorded files, and run a v2 control on the same endpoint (the recorded Qwen3.5 runs
used `hrc-slm-tuned-qwen35`, a different deployment; the control separates endpoint and region effects from the pipeline effect).
Check the endpoint is InService first; it bills about $2.61/h while up (tear it down when the runs finish).

```bash
mkdir -p results/v3
# cheap first pass: the mark_reimbursable tasks only (about 23 per split)
for s in test test_heldout; do
  jq -c 'select(.intent=="mark_reimb" or .meta.abstain_type=="ambiguous_trip")' data/agent/tasks_$s.jsonl > results/v3/tasks_mark_$s.jsonl
done
# then pass --tasks results/v3/tasks_mark_<split>.jsonl (and a runid like mark_v3) in the commands below for the cheap pass
```

**Qwen3.5-9B** on `hrc-slm-demo-ca-central-1` (ca-central-1, ml.g6e.xlarge; deploy record in `deploy/records/`). About 50 to 60 minutes
per 300 tasks serial (recorded), about $1.3 to $1.5 of GPU time; `--concurrency 4` cuts the wall time but then latency is measured under load.

```bash
EP='sagemaker:hrc-slm-demo-ca-central-1?region=ca-central-1&instance=ml.g6e.xlarge&model=qwen3.5-9b'
export AWS_PROFILE=llm_class
for s in test test_heldout; do
  uv run python -m hrc_slm.eval agent --arm "$EP" --pipeline v3 --tasks data/agent/tasks_$s.jsonl --out-dir results/v3 --runid ${s}_v3 --concurrency 4
  uv run python -m hrc_slm.eval agent --arm "$EP" --pipeline v2 --tasks data/agent/tasks_$s.jsonl --out-dir results/v3 --runid ${s}_v2ctl --concurrency 4
done
```

**Bedrock Sonnet 5.5 and Haiku 5.5** (recorded: Sonnet about $7 per 300 tasks, Haiku about $0.4 per 300; paid arms take `--cap`):

```bash
export AWS_PROFILE=llm_class; unset AWS_BEARER_TOKEN_BEDROCK
for m in claude-haiku-5-5 claude-sonnet-5-5; do for s in test test_heldout; do
  env -u AWS_BEARER_TOKEN_BEDROCK uv run python -m hrc_slm.eval agent --arm bedrock:$m --pipeline v3 --cap 12 \
    --tasks data/agent/tasks_$s.jsonl --out-dir results/v3 --runid ${s}_v3 --concurrency 4
done; done
```

The Bedrock v2 baselines already exist (`results/agent_bedrock-claude-*_{test1,heldout1}.json`); the Sonnet step-guard check showed no run changes, so
they stand as the v2 control. Compare, v3 next to v2, never merged:

```bash
uv run python scripts/report_agent.py --glob 'results/v3/agent_*.json' --reference bedrock:claude-sonnet-5-5 --stem pipeline_v3
```

Read the result as: criticals (target: Qwen3.5 3 to 0), `mark_reimb` success per arm, and `tool_errors_recovered` after a gated call. If Qwen3.5 does not
recover, the data fix (qwen35-criticals fix 2, asking trajectories) is what turns the refusal into a pass.

## Follow-up proposed by data-v3 (2026-12-14): totals in `search_transactions` results

Not implemented; for the pipeline owner. Source: `docs/plans/retrain-v3.md`, `scripts/v3_error_analysis.py agent`.

- **Finding.** `search_transactions` returns `count`, `total_matches` and the rows, and no sum. Its description
  tells the model to "sum the returned amounts yourself". Qwen3.5-9B's largest agent failure class is exactly that
  sum: compare_months fails 27 of 39 tasks (test + held-out), 21 of them with a month total no tool returned;
  cat_spend 5 of 35 and reimb_trip 6 of 23 fail the same way.
- **What data-v3 does without touching the runner.** A report-card line that tracks exactly one category already
  holds the month's total (`get_report_card(period).lines[].actual`; equal to the category sum in 339 of 341 such
  train tasks and in all 54 such compare_months / cat_spend tasks of the test and held-out sets). v3 teaches
  quoting it. About a quarter of those tasks have no such line, and merchant totals, trip totals and reimbursable
  totals have no line at all, so the model still adds rows up there.
- **Proposal.** Add to every `search_transactions` result, computed by the pipeline from the rows it returns:
  `total` (signed sum), `spend_total` (sum of `kind == "spend"` rows as a positive number), `reimbursable_total`
  and `by_month` (`{"YYYY-MM": spend_total}` when the rows span more than one month). When `count < total_matches`
  the totals must cover all matches, not only the rows shown. The grader's grounding check already accepts these
  aggregates (`agent_grade._aggregates`), so no grader change is needed.
- **Cost of doing it.** It changes the tool contract for every arm: re-run the Claude baselines on the affected
  intents (or all 600 tasks) for a fair comparison, mirror it in the HRC provider, and add trajectories that quote
  the new fields before the next training run (a model trained without them will mostly ignore them).
