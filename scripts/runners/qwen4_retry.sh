#!/bin/bash
# Qwen4-35B-A3B reference: cycle p5.4xlarge (us-west-2, us-east-1) then g6e.12xlarge (us-west-2) until one deploys.
# Failed capacity attempts cost nothing. Stops at DEPLOY_CUTOFF.
set -u
: "${DEPLOY_CUTOFF:?}" "${HARD_STOP:?}"
export DEPLOY_CUTOFF HARD_STOP
E=$(dirname "$0")/eval_ep.sh
ts(){ date -u +%H:%M:%S; }
try(){ # region instance
  local RG=$1 I=$2 B="sagemaker:hrc-slm-qwen4-ref?instance=$2&region=$1"
  echo "[$(ts)] attempt $I $RG"
  bash $E $RG hrc-slm-qwen4-ref "--model qwen4-35b-a3b --account 175921209830 --instance $I" "$B $B&reasoning=low" "--model qwen4-35b-a3b"
  local rc=$?
  [ $rc -eq 0 ] && { echo "[$(ts)] QWEN4 RUN FINISHED ($I $RG)"; exit 0; }
  [ $rc -eq 3 ] && { echo "[$(ts)] past cutoff; giving up"; exit 0; }
}
while [ "$(date -u +%Y%m%d%H%M)" -le "$DEPLOY_CUTOFF" ]; do
  try us-west-2 ml.p5.4xlarge
  try us-east-1 ml.p5.4xlarge
  try us-west-2 ml.g6e.12xlarge
done
echo "[$(ts)] no capacity before cutoff $DEPLOY_CUTOFF"
