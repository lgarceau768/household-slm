#!/bin/bash
set -u
# CAP is cumulative baseline spend in data/spend/ledger.jsonl (hrc_slm/spend.py): current total + this run's budget
cd "$(dirname "$0")/../.."   # repo root
export AWS_PROFILE=llm_class
unset AWS_BEARER_TOKEN_BEDROCK
mkdir -p results/v3
ts(){ date -u +%H:%M:%S; }
for m in claude-haiku-5-5 claude-sonnet-5-5; do for s in test test_heldout; do
  uv run --group aws python -m hrc_slm.eval agent --arm bedrock:$m --pipeline v3 --cap ${CAP:?} --tasks data/agent/tasks_$s.jsonl --out-dir results/v3 --runid ${s}_v3 --concurrency 4 > results/v3/log_${m}_${s}.txt 2>&1
  echo "[$(ts)] $m $s exit $?"
done; done
echo "[$(ts)] BEDROCK DONE"
