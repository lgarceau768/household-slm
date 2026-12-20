#!/bin/bash
set -u
cd "$(dirname "$0")/../.."   # repo root
export AWS_PROFILE=llm_class AWS_REGION=ca-central-1
unset AWS_BEARER_TOKEN_BEDROCK
mkdir -p results/v3
EP='sagemaker:hrc-slm-demo-ca-central-1?region=ca-central-1&instance=ml.g6e.xlarge&model=qwen3.5-9b'
ts(){ date -u +%H:%M:%S; }
for s in test test_heldout; do
  for p in v3 v2; do
    rid=${s}_${p}; [ $p = v2 ] && rid=${s}_v2ctl
    uv run --group aws python -m hrc_slm.eval agent --arm "$EP" --pipeline $p --tasks data/agent/tasks_$s.jsonl --out-dir results/v3 --runid $rid --concurrency 4 > results/v3/log_qwen_$rid.txt 2>&1
    echo "[$(ts)] qwen $rid exit $?"
  done
done
echo "[$(ts)] QWEN DONE"
