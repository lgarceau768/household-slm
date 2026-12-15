#!/bin/bash
cd /Users/lgarceau/Code/personal/llm-class-final; export AWS_PROFILE=llm_class; unset AWS_BEARER_TOKEN_BEDROCK
ts(){ date -u +%H:%M:%S; }
for p in "claude-sonnet-5-5 test" "claude-haiku-5-5 test" "claude-haiku-5-5 test_heldout"; do set -- $p
  uv run --group aws python -m hrc_slm.eval agent --arm bedrock:$1 --pipeline v3 --cap 103.30 --tasks data/agent/tasks_$2.jsonl --out-dir results/v3 --runid $2_v3nr --concurrency 4 > results/v3/log_rerun_$1_$2.txt 2>&1; echo "[$(ts)] $1 $2 $?"
done; echo "[$(ts)] RERUN DONE"
