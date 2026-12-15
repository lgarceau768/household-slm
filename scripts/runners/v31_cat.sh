#!/bin/bash
# v3.1 categorization check (operator: "yes, run the categorization sets on v3.1", 2026-12-15): deploy the finished v3.1
# model with the capacity pool, region by region, run golden, synthetic 8k and Misata, then tear down (trap).
# Golden rows go to the endpoint only; its results stay in results/private/ (gitignored).
#   scripts/runners/v31_cat.sh      billed: one GPU endpoint for about an hour
set -u
cd /Users/lgarceau/Code/personal/llm-class-final
JOB=hrc-slm-qwen35-9b-v31s; EP=$JOB; TR=us-east-2; ACCOUNT=175921209830
ROLE=arn:aws:iam::$ACCOUNT:role/service-role/AmazonSageMaker-ExecutionRole-20261025T231315
POOL=ml.g5.2xlarge,ml.g6.2xlarge,ml.g5.4xlarge,ml.g6e.xlarge,ml.g6e.2xlarge
SRC=s3://sagemaker-$TR-$ACCOUNT/hrc-slm/models/$JOB/output/model/merged/
export AWS_PROFILE=llm_class; unset AWS_BEARER_TOKEN_BEDROCK
ts(){ date -u +%H:%M:%S; }
RG=""
cleanup(){
  local rc=$?; trap - EXIT INT TERM
  if [ -n "$RG" ]; then
    for i in $(seq 1 60); do
      echo "[$(ts)] teardown $EP $RG ($i)"
      AWS_REGION=$RG uv run --group aws python -m hrc_slm.serve teardown --endpoint $EP --region $RG
      aws sagemaker describe-endpoint --endpoint-name $EP --region $RG >/dev/null 2>&1 || { echo "[$(ts)] TEARDOWN OK"; break; }
      sleep 60
    done
  fi
  echo "[$(ts)] v31_cat exit $rc"; exit $rc
}
trap cleanup EXIT INT TERM
for R in us-east-2 us-west-2 ca-central-1 us-east-1; do
  M=$SRC
  if [ $R != $TR ]; then
    M=s3://sagemaker-$R-$ACCOUNT/hrc-slm/models/$JOB/output/model/merged/
    aws s3api head-bucket --bucket sagemaker-$R-$ACCOUNT --expected-bucket-owner $ACCOUNT --region $R || { echo "[$(ts)] no owned bucket in $R; skipping"; continue; }
    aws s3 sync $SRC $M --source-region $TR --region $R --only-show-errors || { echo "[$(ts)] copy to $R failed; skipping"; continue; }
  fi
  echo "[$(ts)] deploy $EP in $R"
  RG=$R   # set before deploying, so a kill during the deploy still tears down
  if AWS_REGION=$R uv run --group aws python -m hrc_slm.serve deploy --endpoint $EP --region $R --model qwen3.5-9b --model-s3 $M --instance-pool $POOL --role-arn $ROLE --max-instances 1; then break; fi
  echo "[$(ts)] deploy failed in $R; cleaning up"; AWS_REGION=$R uv run --group aws python -m hrc_slm.serve teardown --endpoint $EP --region $R >/dev/null 2>&1
  RG=""
done
[ -n "$RG" ] || { echo "[$(ts)] NO CAPACITY ANYWHERE"; exit 2; }
INST=$(python3 -c "import json;print(json.load(open('deploy/records/$EP.json'))['instance'])")
ARM="sagemaker:$EP?region=$RG&instance=$INST&model=qwen3.5-9b"
export AWS_REGION=$RG
echo "[$(ts)] up in $RG on $INST; smoke"
uv run --group aws python -m hrc_slm.serve smoke --endpoint $EP --region $RG --model qwen3.5-9b || { echo "[$(ts)] SMOKE FAILED"; exit 2; }
mkdir -p results/v31 results/private results/external
FAIL=0
run(){ # name data runid out-dir
  echo "[$(ts)] categorize $1"
  uv run --group aws python -m hrc_slm.eval categorize --arm "$ARM" --data $2 --runid $3 --out-dir $4 --concurrency 8 > results/v31/log_cat_$1.txt 2>&1
  local rc=$?; echo "[$(ts)] categorize $1 exit $rc"; [ $rc = 0 ] || FAIL=1
}
run golden data/private/golden.jsonl golden2 results/private
run synth data/synth/test.jsonl full8k results
run misata data/external/misata_test.jsonl misata1 results/external
echo "[$(ts)] CATEGORIZE DONE fail=$FAIL"
exit $FAIL
