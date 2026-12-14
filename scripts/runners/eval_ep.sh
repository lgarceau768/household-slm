#!/bin/bash
# usage: eval_ep.sh REGION ENDPOINT "DEPLOY_ARGS" "ARM1 ARM2 ..." [SMOKE_ARGS]
# env: DEPLOY_CUTOFF / HARD_STOP as UTC yyyymmddHHMM (no deploy after cutoff; stop evals and tear down at hard stop)
set -u
cd /Users/lgarceau/Code/personal/llm-class-final
RG=$1; EP=$2; DEPLOY=$3; ARMS=$4; SMOKE=${5:-}
export AWS_PROFILE=llm_class AWS_REGION=$RG
unset AWS_BEARER_TOKEN_BEDROCK
: "${DEPLOY_CUTOFF:?}" "${HARD_STOP:?}"
ts(){ date -u +%H:%M:%S; }
now(){ date -u +%Y%m%d%H%M; }
until aws sts get-caller-identity >/dev/null 2>&1; do echo "[$(ts)] credentials expired; waiting"; sleep 300; done
if [ "$(now)" -gt "$DEPLOY_CUTOFF" ]; then echo "[$(ts)] past deploy cutoff $DEPLOY_CUTOFF; not deploying"; exit 3; fi
teardown(){
  for i in $(seq 1 480); do
    echo "[$(ts)] teardown attempt $i ($EP $RG)"
    uv run --group aws python -m hrc_slm.serve teardown --endpoint $EP --region $RG
    if ! aws sagemaker describe-endpoint --endpoint-name $EP --region $RG >/dev/null 2>&1; then echo "[$(ts)] TEARDOWN OK"; return 0; fi
    sleep 60
  done
  echo "[$(ts)] TEARDOWN FAILED - CHECK MANUALLY"
}
trap teardown EXIT
echo "[$(ts)] deploy $EP in $RG: $DEPLOY"
uv run --group aws python -m hrc_slm.serve deploy --endpoint $EP --region $RG $DEPLOY --role-arn arn:aws:iam::175921209830:role/service-role/AmazonSageMaker-ExecutionRole-20261025T231315 --max-instances 1 || { echo "[$(ts)] DEPLOY FAILED"; exit 1; }
echo "[$(ts)] smoke"; uv run --group aws python -m hrc_slm.serve smoke --endpoint $EP --region $RG $SMOKE; RC=$?; echo "[$(ts)] smoke exit $RC"
[ $RC -eq 0 ] || { echo "[$(ts)] SMOKE FAILED; not evaluating"; exit 2; }
for A in $ARMS; do
  TS="synth golden test heldout"; case "$A" in *reasoning=low*) TS="golden test heldout";; esac
  for T in $TS; do
    case $T in
      synth) uv run --group aws python -m hrc_slm.eval categorize --arm "$A" --data data/synth/test.jsonl --runid full8k --concurrency 8 ;;
      golden) uv run --group aws python -m hrc_slm.eval categorize --arm "$A" --data data/private/golden.jsonl --out-dir results/private --runid golden2 --concurrency 8 ;;
      test) uv run --group aws python -m hrc_slm.eval agent --arm "$A" --tasks data/agent/tasks_test.jsonl --concurrency 4 --runid test3 ;;
      heldout) uv run --group aws python -m hrc_slm.eval agent --arm "$A" --tasks data/agent/tasks_test_heldout.jsonl --concurrency 4 --runid heldout1 ;;
    esac
    echo "[$(ts)] $A $T exit $?"
    if [ "$(now)" -gt "$HARD_STOP" ]; then echo "[$(ts)] hard stop $HARD_STOP"; exit 0; fi
  done
done
echo "[$(ts)] ALL EVALS DONE"
