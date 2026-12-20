#!/bin/bash
set -u
cd "$(dirname "$0")/../.."   # repo root
export AWS_PROFILE=llm_class
unset AWS_BEARER_TOKEN_BEDROCK
ts(){ date -u +%H:%M:%S; }
T=data/agent/tasks_probes_v3_dev.jsonl
EP='sagemaker:hrc-slm-demo-ca-central-1?region=ca-central-1&instance=ml.g6e.xlarge&model=qwen3.5-9b'
# Run after eval_pipeline_v3_qwen.sh has printed "QWEN DONE" (it shares the endpoint).
for p in v2 v3; do
  AWS_REGION=ca-central-1 uv run --group aws python -m hrc_slm.eval agent --arm "$EP" --pipeline $p --tasks $T --concurrency 4 --runid probes-v3-dev-$p > results/v3/log_probes_qwen_$p.txt 2>&1
  echo "[$(ts)] qwen probes $p exit $?"
done
# Run after eval_pipeline_v3_bedrock.sh has printed "BEDROCK DONE" (it shares the Bedrock spend cap).
for m in claude-haiku-5-5 claude-sonnet-5-5; do for p in v2 v3; do
  uv run --group aws python -m hrc_slm.eval agent --arm bedrock:$m --pipeline $p --cap ${CAP:?} --tasks $T --concurrency 4 --runid probes-v3-dev-$p > results/v3/log_probes_${m}_$p.txt 2>&1
  echo "[$(ts)] $m probes $p exit $?"
done; done
echo "[$(ts)] PROBES DONE"
