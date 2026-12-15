# Pipeline v3: opt-in inference-pipeline fixes (board item pipeline-v3)

Status: pipeline-v3 agent, 2026-12-14. Offline only: code, tests, a replay over saved runs, and a proposed HRC patch. No model, endpoint
or paid call was made. `--pipeline v2` (the default) reproduces every recorded result byte for byte; `--pipeline v3` is reported next to it,
never over it (precedent: the step guard, decision-log 35 and 37).

## What v3 does (same for every arm)

All of it lives in `hrc_slm/tools/pipeline.py` and is wired through `agent_runner.run_task(..., pipeline="v3")`.

1. **Write gate for `mark_reimbursable`** (qwen35-criticals fix 1). Before the call runs (also before the confirmation preview) every known id must
   fall inside one work-trip window from the plan, and sit on a card owned by the person the question names (any household card when it names
   nobody). Which trip: the question's city ("Dallas") narrows the work trips, then a named person narrows further. Two more refusals: no work
   trip in the plan, and "the request names no trip and the plan has two or more" (the `ambiguous_trip` abstain tasks). A refusal is a tool
   error that says nothing was changed, names the offending ids and dates or cards, lists the plan's trips, and tells the model to ask the user
   (not to retry with a guess). Unknown ids are left to the tool, as before.
2. **Argument normalization** (`search_transactions`, `categorize_transaction`, `create_rule`). `category` and `subcategory` resolve case-insensitively,
   with `&` = "and", and by unique prefix to the exact taxonomy name ("Dining" to "Dining & Bars"; "home" stays unresolved because nothing
   unique starts with it). The subcategory resolves inside the resolved category. The trajectory records the executed arguments in
   `arguments` and the model's own in `raw_arguments`; the model's turn in `messages` is untouched. An empty search for a category that is not a
   taxonomy name gets a `hint` with the closest valid names (matching subcategories too), and unknown-name errors list the closest names.
3. **Pipeline-side items from fix 3, both text only.** One system-prompt line ("Write only what the user named. For a trip, call get_plan first ...
   Use exact category names from list_categories."), and two tool descriptions: the `search_transactions` category example is now
   `'Dining & Bars'` (v2 says `'Dining'`, which is not a valid name and is the root cause of the live-test miss), and `mark_reimbursable` drops
   "Confirm with the user first" (the runner already handles confirmation) and states the one-trip rule. Argument schemas are unchanged.
   Arms read `arm.tool_pipeline`, which `run_task` sets.

Result files from v3 carry `"pipeline": "v3"`; trajectories carry `pipeline_events` (`normalized`, `write_refused`) and gated calls carry `"gated": true`.

Not done, on purpose: no "which of two same-label trips" rule for an unnamed question (that is the arbitrary-key problem of tasks 291 and 296, a
grader and operator decision, fix 4), no What-if or figure-check change (live-test items a and d are app-side and need their own work), no data change.

## Offline estimate (`uv run python scripts/pipeline_v3_check.py`)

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

## Mirrored in the HRC app (proposed patch, not applied)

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
