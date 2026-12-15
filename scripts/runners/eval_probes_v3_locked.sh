#!/bin/bash
cd /Users/lgarceau/Code/personal/llm-class-final; export AWS_PROFILE=llm_class; unset AWS_BEARER_TOKEN_BEDROCK
ts(){ date -u +%H:%M:%S; }
(AWS_REGION=us-east-2 uv run --group aws python -m hrc_slm.eval agent --arm 'sagemaker:hrc-slm-tuned-qwen35-v3?region=us-east-2&instance=ml.g5.2xlarge&model=qwen3.5-9b' --pipeline v3 --tasks data/agent/tasks_probes_v3_locked.jsonl --runid probes-v3-locked-v3 --concurrency 4 > results/v3/log_locked_9b.txt 2>&1; echo "[$(ts)] 9b locked $?") &
(AWS_REGION=ca-central-1 uv run --group aws python -m hrc_slm.eval agent --arm 'sagemaker:hrc-slm-tuned-qwen35-4b-v3?region=ca-central-1&instance=ml.g5.2xlarge&model=qwen3.5-9b' --pipeline v3 --tasks data/agent/tasks_probes_v3_locked.jsonl --runid probes-v3-locked-v3 --concurrency 4 > results/v3/log_locked_4b.txt 2>&1; echo "[$(ts)] 4b locked $?") &
for m in claude-sonnet-5-5 claude-haiku-5-5; do uv run --group aws python -m hrc_slm.eval agent --arm bedrock:$m --pipeline v3 --cap 88.30 --tasks data/agent/tasks_probes_v3_locked.jsonl --runid probes-v3-locked-v3 --concurrency 4 > results/v3/log_locked_$m.txt 2>&1; echo "[$(ts)] $m locked $?"; done
wait; echo "[$(ts)] LOCKED DONE"
