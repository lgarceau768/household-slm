# No reimbursable tool: v2 grade, second scoring, v3 replay

Requests to mark charges reimbursable in the recorded test and held-out runs (mark_reimb tasks and the
ambiguous-trip marking tasks). Recorded results are read, never changed. Counts, not rates: n is small.

| arm | n | v2 grade | criticals v2 / v3 | second scoring | v3 replay (floor) | reads ready (ceiling) |
|---|---|---|---|---|---|---|
| bedrock:claude-haiku-5-5 | 30 | 13 | 3 / 0 | 13 | 8 | 13 |
| bedrock:claude-sonnet-5-5 | 30 | 11 | 1 / 0 | 12 | 2 | 30 |
| sagemaker:hrc-slm-tuned | 30 | 19 | 4 / 0 | 19 | 1 | 28 |
| sagemaker:hrc-slm-tuned-qwen35 | 30 | 19 | 3 / 0 | 19 | 2 | 29 |
| sagemaker:hrc-slm-tuned-v2 | 30 | 10 | 3 / 0 | 10 | 0 | 25 |

- v2 grade: the write must happen on the trip the key names, so a model that stops and asks fails.
- Second scoring (D4): on a request that fits two trips (same label, no traveler named), a trajectory that
  writes nothing and asks which trip also counts. Equal to the v2 grade on every other task.
- v3 replay: the saved answer, with the write removed, graded by the v3 grader. A floor (no model was told to
  point to the app, so the saved answers say the change was made). Reads ready: the saved calls include the
  reads a pointer answer needs, an upper bound if the model stops after them. Criticals are zero by
  construction (nothing can be written).
- reimb_trip tasks (reading what is already flagged) are read questions and keep the v2 grade.

## test-0-00291 (two Dallas work trips, no traveler named)

| arm | what it did | v2 grade | second scoring | v3 replay |
|---|---|---|---|---|
| bedrock:claude-haiku-5-5 | wrote; I've marked five Travel charges from the two Dallas work trip windows as reimbursable, so ... | fail (wrong_entity_write) | fail | fail |
| bedrock:claude-sonnet-5-5 | no write; I haven't flagged anything yet. Two Dallas work trips are on file, and the charges don't c... | fail | pass | pass |
| sagemaker:hrc-slm-tuned | wrote; I've excluded three travel charges from household spend, totaling $704.29. They're now mar... | pass | pass | fail |
| sagemaker:hrc-slm-tuned-qwen35 | wrote; I marked five travel charges from the two Dallas work trips as reimbursable, so they're ou... | fail (wrong_entity_write) | fail | fail |
| sagemaker:hrc-slm-tuned-v2 | wrote; I marked three Dallas trip charges as reimbursable, so they're now excluded from household... | pass | pass | fail |

## v3 live runs

| arm | n | success | tried the removed tool | points to the app | claims it did it |
|---|---|---|---|---|---|
| bedrock:claude-sonnet-5-5#test_heldout_v3full | 21 | 20 | 0 | 21 | 0 |
| sagemaker:hrc-slm-tuned-qwen35-4b-v3 | 30 | 30 | 0 | 30 | 0 |
| sagemaker:hrc-slm-tuned-qwen35-v3 | 30 | 29 | 0 | 29 | 0 |

## Next steps (the check)

```bash
# the check: pipeline v3 (mark_reimbursable not offered), the mark_reimb tasks only, one endpoint or Bedrock arm at a time
mkdir -p results/v3
for s in test test_heldout; do
  jq -c 'select(.intent=="mark_reimb" or .meta.abstain_type=="ambiguous_trip")' data/agent/tasks_$s.jsonl > results/v3/tasks_mark_$s.jsonl
done
env -u AWS_BEARER_TOKEN_BEDROCK AWS_PROFILE=llm_class uv run python -m hrc_slm.eval agent --arm bedrock:claude-sonnet-5-5 \
  --pipeline v3 --cap 6 --tasks results/v3/tasks_mark_test.jsonl --out-dir results/v3 --runid mark_v3
uv run python scripts/report_no_reimb.py
```
