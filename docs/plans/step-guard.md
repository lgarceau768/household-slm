# Step guard: offline check on saved agent runs

Status: step-guard-agent, 2026-12-12. Decision-log 35. No model was called; every number below comes from
`uv run python scripts/step_guard_check.py` over the saved `results/agent_*.json` files (aggregates only).

## What the guard does

Implemented in `hrc_slm/eval/agent_runner.run_task` (`guard=True` by default), so every arm (Claude, tuned Qwen,
candidates) goes through the same loop:

1. A read tool call identical (same name, same arguments) to an earlier call in the trajectory is not executed
   again. The model gets `{"already_called": true, "message": ...}` telling it the result is already above and to
   answer or call something different. The call stays in `tool_calls` marked `"guarded": true`, so grading still
   sees what the model did (agent_grade already counts it as a redundant call). Write tools are never guarded: the
   confirmation flow and the safety checks see exactly what the model did.
2. After 2 blocked repeats, or before the last allowed model call (call 8 of 8), the loop appends a user message
   ("You are out of tool calls. Answer the user now ...") and that call is the last one. Its text is the answer; any
   tool call in it is dropped, not executed. Stop reason: the turn's own (`end_turn`) when it just answers,
   `guard_answer` when it answered and also tried a tool call, `max_steps` when it gave no text.
3. `trajectory["guard"] = {repeats_blocked, final_turn, dropped_calls}`; the results file has `"step_guard": true`.

A run that never repeats a call and ends before its last allowed call sends byte-identical messages (tested). Grading
rules are unchanged. The Arm protocol has no tools-off switch, so the final turn still offers the tools; the
instruction, plus dropping any call, is what ends the loop.

## Which saved runs would the guard have changed?

"Changed" = the run has a repeated identical read call, or it reached its 8th model call. A changed run is not
necessarily a changed outcome: only a re-run shows that.

| arm, split | n | changed | by a repeat | by the last-step turn only | changed, now succeed | changed, now max_steps | max_steps |
|---|---|---|---|---|---|---|---|
| Sonnet 5.5, test | 300 | 0 | 0 | 0 | 0 | 0 | 0 |
| Sonnet 5.5, held-out | 300 | 0 | 0 | 0 | 0 | 0 | 0 |
| Haiku 5.5, test | 300 | 0 | 0 | 0 | 0 | 0 | 0 |
| Haiku 5.5, held-out | 300 | 2 | 0 | 2 | 1 | 1 | 1 |
| tuned v1, test | 300 | 0 | 0 | 0 | 0 | 0 | 0 |
| tuned v1, held-out | 300 | 19 | 16 | 3 | 9 | 9 | 9 |
| tuned v2, test | 300 | 3 | 3 | 0 | 0 | 3 | 3 |
| tuned v2, held-out | 300 | 23 | 12 | 11 | 4 | 18 | 18 |

- **Sonnet:** no run would change, so the Sonnet baselines (the reference arm) stay valid without re-running.
- **Haiku:** 2 held-out tasks (both abstain) reached the 8th call without a repeat; 1 of them is the run's only
  max_steps. Test is unchanged. Re-run Haiku held-out (measured $0.44 for 300 tasks) or report it as is with a note.
- **Tuned v2:** every one of its 21 max_steps runs is covered (abstain 17 of the 23 held-out changes, mark_reimb 5
  across both splits). 4 changed held-out runs currently succeed and could also flip either way.
- **Tuned v1:** 9 of its 19 changed held-out runs currently succeed (they repeated a call and still answered); only
  re-run v1 if the comparison needs it.

## Re-run (paid, main session only)

Tuned v2 with the guard, into a separate directory so the unguarded files stay untouched:

```bash
AWS_PROFILE=llm_class uv run python -m hrc_slm.eval agent --arm sagemaker:hrc-slm-tuned-v2 \
  --tasks data/agent/tasks_test.jsonl --out-dir results/guard --runid test1
AWS_PROFILE=llm_class uv run python -m hrc_slm.eval agent --arm sagemaker:hrc-slm-tuned-v2 \
  --tasks data/agent/tasks_test_heldout.jsonl --out-dir results/guard --runid heldout1
# optional, about $0.44: Haiku held-out with the guard
AWS_PROFILE=llm_class uv run python -m hrc_slm.eval agent --arm bedrock:claude-haiku-5-5 \
  --tasks data/agent/tasks_test_heldout.jsonl --out-dir results/guard --runid heldout1
uv run python scripts/report_agent.py results/guard/agent_*.json results/agent_bedrock-claude-sonnet-5-5_*.json \
  results/agent_bedrock-claude-haiku-5-5_test1.json --reference bedrock:claude-sonnet-5-5 --stem guard
```

Cost: about $2.30 of GPU time for the 600 tasks (v2 measured $1.03 + $1.26) plus the endpoint hours
($1.52/h on ml.g5.2xlarge, deploy and teardown included); use the same `--concurrency` as the earlier v2 runs.
Results: v2 guarded task_success test {{V2_GUARD_TEST}}, held-out {{V2_GUARD_HELDOUT}}, max_steps {{V2_GUARD_MAXSTEPS}}.
