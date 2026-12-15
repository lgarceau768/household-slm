#!/bin/bash
# Overnight v3: wait for a training job, then deploy (region + GPU fallback), smoke, evaluate, tear down.
# usage: overnight_v3.sh JOB ENDPOINT    env: DEPLOY_CUTOFF HARD_STOP (UTC yyyymmddHHMM)
set -u
cd /Users/lgarceau/Code/personal/llm-class-final
JOB=$1; EP=$2; JR=${JOB_REGION:-us-west-2}
export AWS_PROFILE=llm_class; unset AWS_BEARER_TOKEN_BEDROCK
: "${DEPLOY_CUTOFF:?}" "${HARD_STOP:?}"
ROLE=arn:aws:iam::175921209830:role/service-role/AmazonSageMaker-ExecutionRole-20261025T231315
POOL=ml.g5.2xlarge,ml.g6e.xlarge,ml.g6.2xlarge,ml.g5.4xlarge,ml.g6e.2xlarge
SRC=s3://sagemaker-$JR-175921209830/hrc-slm/models/$JOB/output/model/merged/
ts(){ date -u +%H:%M:%S; }; now(){ date -u +%Y%m%d%H%M; }
echo "[$(ts)] waiting for $JOB"
while true; do
  S=$(aws sagemaker describe-training-job --training-job-name $JOB --region $JR --query TrainingJobStatus --output text 2>/dev/null)
  case "$S" in Completed) break;; Failed|Stopped) echo "[$(ts)] $JOB $S; giving up"; exit 1;; esac
  sleep 300
done
echo "[$(ts)] $JOB completed; patching chat template"
uv run python scripts/patch_chat_template.py $SRC || { echo "[$(ts)] PATCH FAILED"; exit 1; }
RG=""
teardown(){ [ -n "$RG" ] || return 0; for i in $(seq 1 60); do echo "[$(ts)] teardown $EP $RG ($i)"; AWS_REGION=$RG uv run --group aws python -m hrc_slm.serve teardown --endpoint $EP --region $RG; aws sagemaker describe-endpoint --endpoint-name $EP --region $RG >/dev/null 2>&1 || { echo "[$(ts)] TEARDOWN OK"; return 0; }; sleep 60; done; echo "[$(ts)] TEARDOWN FAILED"; }
trap teardown EXIT
for R in $JR $(echo us-west-2 ca-central-1 us-east-2 us-east-1 | tr " " "\n" | grep -v "^$JR$"); do
  [ "$(now)" -gt "$DEPLOY_CUTOFF" ] && { echo "[$(ts)] past deploy cutoff"; exit 3; }
  M=$SRC
  if [ $R != $JR ]; then M=s3://sagemaker-$R-175921209830/hrc-slm/models/$JOB/output/model/merged/; aws s3 sync $SRC $M --source-region $JR --region $R --only-show-errors; fi
  echo "[$(ts)] deploy $EP in $R"
  if AWS_REGION=$R uv run --group aws python -m hrc_slm.serve deploy --endpoint $EP --region $R --model qwen3.5-9b --model-s3 $M --instance-pool $POOL --role-arn $ROLE --max-instances 1; then RG=$R; break; fi
  echo "[$(ts)] deploy failed in $R; cleaning up"; AWS_REGION=$R uv run --group aws python -m hrc_slm.serve teardown --endpoint $EP --region $R >/dev/null 2>&1
done
[ -n "$RG" ] || { echo "[$(ts)] NO CAPACITY ANYWHERE"; exit 2; }
INST=$(python3 -c "import json;print(json.load(open('deploy/records/$EP.json'))['instance'])")
ARM="sagemaker:$EP?region=$RG&instance=$INST&model=qwen3.5-9b"
echo "[$(ts)] up in $RG on $INST; smoke"
AWS_REGION=$RG uv run --group aws python -m hrc_slm.serve smoke --endpoint $EP --region $RG --model qwen3.5-9b || { echo "[$(ts)] SMOKE FAILED"; exit 2; }
export AWS_REGION=$RG
run(){ [ "$(now)" -gt "$HARD_STOP" ] && { echo "[$(ts)] hard stop"; exit 0; }; echo "[$(ts)] $*"; "$@" > results/v3/log_${EP}_$(echo "$*" | md5 | cut -c1-6).txt 2>&1; echo "[$(ts)] exit $?"; }
mkdir -p results/v3
for s in test test_heldout; do run uv run --group aws python -m hrc_slm.eval agent --arm "$ARM" --pipeline v3 --tasks data/agent/tasks_$s.jsonl --out-dir results/v3 --runid ${s}_v3 --concurrency 4; done
run uv run --group aws python -m hrc_slm.eval agent --arm "$ARM" --pipeline v3 --tasks data/agent/tasks_probes_v3_dev.jsonl --runid probes-v3-dev-v3 --concurrency 4
run uv run --group aws python -m hrc_slm.eval categorize --arm "$ARM" --data data/private/golden.jsonl --runid golden2 --out-dir results/private --concurrency 8
run uv run --group aws python -m hrc_slm.eval categorize --arm "$ARM" --data data/synth/test.jsonl --runid full8k --concurrency 8
run uv run --group aws python -m hrc_slm.eval categorize --arm "$ARM" --data data/external/misata_test.jsonl --runid misata1 --out-dir results/external --concurrency 8
echo "[$(ts)] ALL EVALS DONE"
