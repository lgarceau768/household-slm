#!/bin/bash
# v3.1 (operator decision D11 + the sum tool): retrain the 9B on data/sft_v31 (create_rule fix and sum_transactions) on
# managed SPOT g7e, then re-run the agent sets (test + held-out) and the locked probes with pipeline v3 (which offers
# sum_transactions) and grader v3, write the reports, tear everything down.
#
#   scripts/runners/v31.sh            run it (billed: spot training about $6, eval endpoint about $3)
#   DRY_RUN=1 scripts/runners/v31.sh  print every command it would run; touches nothing, needs no credentials
#
# Steps: 0 offline checks (data/sft_v31 built and passing check --v31)  1 launch the spot job (skipped when it exists)
# 2 wait  3 patch the chat template (thinking off)  4 deploy with the capacity pool, region by region (a model copy into
# another region first checks that this account owns the bucket)  5 smoke  6 agent test + held-out, then the locked
# probes (probe_week depends on sums)  7 reports (results/agent_report_v31.md, results/probes_v3_report_v31.md)
# 8 teardown (trap, also on error or Ctrl-C).
# Not run here: golden, synthetic, Misata (the data change touches agent records only; the categorization rows are
# byte-identical to v3, so those v3 numbers stand until someone decides to re-run them).
#
# env (defaults): JOB=hrc-slm-qwen35-9b-v31s  TRAIN_REGION=us-east-2  TRAIN_INSTANCE=ml.g7e.2xlarge  MAX_RUNTIME=18000
#   DEPLOY_CUTOFF / HARD_STOP as UTC yyyymmddHHMM (no deploy after the first, no new eval after the second; unset = off)
#   KEEP_JOB=1  do not stop a still-running training job when this script exits early
set -u
cd /Users/lgarceau/Code/personal/llm-class-final
JOB=${JOB:-hrc-slm-qwen35-9b-v31s}
TR=${TRAIN_REGION:-us-east-2}
INSTANCE=${TRAIN_INSTANCE:-ml.g7e.2xlarge}
MAX_RUNTIME=${MAX_RUNTIME:-18000}
EP=${EP:-$JOB}
DRY=${DRY_RUN:-0}
ACCOUNT=175921209830
ROLE=arn:aws:iam::$ACCOUNT:role/service-role/AmazonSageMaker-ExecutionRole-20261025T231315
BUCKET=sagemaker-$TR-$ACCOUNT
SRC=s3://$BUCKET/hrc-slm/models/$JOB/output/model/merged/
POOL=ml.g5.2xlarge,ml.g6.2xlarge,ml.g5.4xlarge,ml.g6e.xlarge,ml.g6e.2xlarge   # hrc_slm.demo_cli.INSTANCE_POOL
REGIONS="$TR us-west-2 ca-central-1 us-east-2 us-east-1"                         # demo_cli.REGIONS, training region first
OUT=${OUT:-results/v31}
export AWS_PROFILE=llm_class; unset AWS_BEARER_TOKEN_BEDROCK
ts(){ date -u +%H:%M:%S; }; now(){ date -u +%Y%m%d%H%M; }
# x: run a command, or only print it under DRY_RUN
x(){ if [ "$DRY" = 1 ]; then echo "DRY: $*"; return 0; fi; "$@"; }
# xl FILE cmd...: the same, with the output (stdout and stderr) going to FILE
xl(){ local f=$1; shift; if [ "$DRY" = 1 ]; then echo "DRY: $* > $f"; return 0; fi; "$@" > "$f" 2>&1; }
RG=""; LAUNCHED=0
mkdir -p $OUT

cleanup(){
  local rc=$?
  trap - EXIT INT TERM
  if [ -n "$RG" ]; then   # the endpoint: keep trying until it is gone
    for i in $(seq 1 60); do
      echo "[$(ts)] teardown $EP $RG ($i)"
      AWS_REGION=$RG x uv run --group aws python -m hrc_slm.serve teardown --endpoint $EP --region $RG
      [ "$DRY" = 1 ] && break
      aws sagemaker describe-endpoint --endpoint-name $EP --region $RG >/dev/null 2>&1 || { echo "[$(ts)] TEARDOWN OK"; break; }
      sleep 60
    done
  fi
  if [ "$LAUNCHED" = 1 ] && [ "${KEEP_JOB:-0}" != 1 ] && [ "$DRY" != 1 ]; then   # the training job, if we left early
    S=$(aws sagemaker describe-training-job --training-job-name $JOB --region $TR --query TrainingJobStatus --output text 2>/dev/null)
    if [ "$S" = InProgress ]; then echo "[$(ts)] stopping training job $JOB"; aws sagemaker stop-training-job --training-job-name $JOB --region $TR; fi
  fi
  if [ "$DRY" != 1 ]; then   # what is still running (this project's hrc-slm resources, four regions)
    for R in $(echo $REGIONS | tr " " "\n" | awk '!seen[$0]++'); do
      aws sagemaker list-endpoints --region $R --name-contains hrc-slm --query 'Endpoints[].[EndpointName,EndpointStatus]' --output text 2>/dev/null | sed "s/^/[still running] endpoint $R /"
      aws sagemaker list-training-jobs --region $R --status-equals InProgress --name-contains hrc-slm --query 'TrainingJobSummaries[].TrainingJobName' --output text 2>/dev/null | sed "s/^/[still running] training $R /"
    done
  fi
  echo "[$(ts)] v31 runner exit $rc"
  exit $rc
}
trap cleanup EXIT INT TERM

# --- 0. offline checks ---------------------------------------------------------------------------------------
[ -f data/sft_v31/train.jsonl ] || x uv run python scripts/build_sft_v3.py build --v31 || exit 1
if [ "$DRY" = 1 ]; then echo "DRY: uv run python scripts/build_sft_v3.py check --v31 > $OUT/check_sft_v31.json"; else
  uv run python scripts/build_sft_v3.py check --v31 > $OUT/check_sft_v31.json || { echo "[$(ts)] DATA CHECK FAILED (see $OUT/check_sft_v31.json)"; exit 1; }
  until aws sts get-caller-identity >/dev/null 2>&1; do echo "[$(ts)] credentials expired; waiting"; sleep 300; done
fi

# --- 1. launch the spot training job (idempotent: an existing job is waited for, not relaunched) --------------
if [ "$DRY" = 1 ] || ! aws sagemaker describe-training-job --training-job-name $JOB --region $TR >/dev/null 2>&1; then
  echo "[$(ts)] launching $JOB on $INSTANCE spot in $TR"
  x uv run --group aws python -m hrc_slm.train sagemaker --bucket $BUCKET --role-arn $ROLE --profile llm_class \
    --region $TR --instance $INSTANCE --spot --job-name $JOB --data-dir data/sft_v31 \
    --hp config=configs/qwen35-9b-v3.yaml --max-runtime $MAX_RUNTIME \
    --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True --env UNSLOTH_GC_KEEP_LAYERS=0 || exit 1
  LAUNCHED=1
else
  echo "[$(ts)] $JOB already exists; waiting for it"
fi

# --- 2. wait ---------------------------------------------------------------------------------------------------
if [ "$DRY" = 1 ]; then echo "DRY: wait until describe-training-job $JOB in $TR is Completed (poll 300 s; Failed or Stopped aborts)"; else
  while true; do
    S=$(aws sagemaker describe-training-job --training-job-name $JOB --region $TR --query TrainingJobStatus --output text 2>/dev/null)
    case "$S" in
      Completed) break;;
      Failed|Stopped) echo "[$(ts)] $JOB $S; giving up"; exit 1;;
    esac
    sleep 300
  done
  aws sagemaker describe-training-job --training-job-name $JOB --region $TR --query '[TrainingTimeInSeconds,BillableTimeInSeconds]' --output text | sed 's/^/[train s, billable s] /'
fi

# --- 3. chat template (thinking off), as for every Qwen3.5 model ---------------------------------------------
echo "[$(ts)] $JOB completed; patching chat template"
x uv run python scripts/patch_chat_template.py $SRC || { echo "[$(ts)] PATCH FAILED"; exit 1; }

# --- 4. deploy with the pool, region by region -----------------------------------------------------------------
for R in $(echo $REGIONS | tr " " "\n" | awk '!seen[$0]++'); do
  [ -n "${DEPLOY_CUTOFF:-}" ] && [ "$(now)" -gt "$DEPLOY_CUTOFF" ] && { echo "[$(ts)] past deploy cutoff"; exit 3; }
  M=$SRC
  if [ $R != $TR ]; then
    M=s3://sagemaker-$R-$ACCOUNT/hrc-slm/models/$JOB/output/model/merged/
    # Only copy into a bucket this account owns (a squatted sagemaker-<region>-<account> name would receive the model).
    if ! x aws s3api head-bucket --bucket sagemaker-$R-$ACCOUNT --expected-bucket-owner $ACCOUNT --region $R; then
      echo "[$(ts)] bucket sagemaker-$R-$ACCOUNT is not owned by $ACCOUNT or not reachable; skipping $R"; continue
    fi
    if ! x aws s3 sync $SRC $M --source-region $TR --region $R --only-show-errors; then
      echo "[$(ts)] model copy to $R failed; skipping $R"; continue
    fi
  fi
  echo "[$(ts)] deploy $EP in $R"
  if AWS_REGION=$R x uv run --group aws python -m hrc_slm.serve deploy --endpoint $EP --region $R --model qwen3.5-9b --model-s3 $M --instance-pool $POOL --role-arn $ROLE --max-instances 1; then RG=$R; break; fi
  echo "[$(ts)] deploy failed in $R; cleaning up"; AWS_REGION=$R x uv run --group aws python -m hrc_slm.serve teardown --endpoint $EP --region $R >/dev/null 2>&1
done
[ -n "$RG" ] || { echo "[$(ts)] NO CAPACITY ANYWHERE"; exit 2; }
if [ "$DRY" = 1 ]; then INST=ml.g5.2xlarge; else INST=$(python3 -c "import json;print(json.load(open('deploy/records/$EP.json'))['instance'])"); fi
ARM="sagemaker:$EP?region=$RG&instance=$INST&model=qwen3.5-9b"

# --- 5. smoke --------------------------------------------------------------------------------------------------
echo "[$(ts)] up in $RG on $INST; smoke"
AWS_REGION=$RG x uv run --group aws python -m hrc_slm.serve smoke --endpoint $EP --region $RG --model qwen3.5-9b || { echo "[$(ts)] SMOKE FAILED"; exit 2; }

# --- 6. agent test and held-out, then the locked probes: pipeline v3 (offers sum_transactions), grader v3 -------
export AWS_REGION=$RG
for s in test test_heldout; do
  [ -n "${HARD_STOP:-}" ] && [ "$(now)" -gt "$HARD_STOP" ] && { echo "[$(ts)] hard stop"; exit 0; }
  echo "[$(ts)] agent $s"
  xl $OUT/log_${s}.txt uv run --group aws python -m hrc_slm.eval agent --arm "$ARM" --pipeline v3 --tasks data/agent/tasks_$s.jsonl --out-dir $OUT --runid ${s}_v31 --concurrency 4
  echo "[$(ts)] agent $s exit $?"
done
# The locked probes (probe_week sums date ranges). Written to results/ like the v3 runs, so the probes report can
# put the v3.1 arm next to the v3 9B, 4B, Sonnet and Haiku locked runs.
[ -n "${HARD_STOP:-}" ] && [ "$(now)" -gt "$HARD_STOP" ] && { echo "[$(ts)] hard stop"; exit 0; }
echo "[$(ts)] agent probes (locked)"
xl $OUT/log_probes_locked.txt uv run --group aws python -m hrc_slm.eval agent --arm "$ARM" --pipeline v3 --tasks data/agent/tasks_probes_v3_locked.jsonl --out-dir results --runid probes-v3-locked-v31 --concurrency 4
echo "[$(ts)] agent probes exit $?"

# --- 7. report: 9B v31 against 9B v3 and Sonnet on the same pipeline and grader --------------------------------
X=$OUT/agent_sagemaker-$EP
V3=results/v3
x uv run python scripts/report_agent.py ${X}_test_v31.json ${X}_test_heldout_v31.json \
  $V3/agent_sagemaker-hrc-slm-tuned-qwen35-v3_test_v3.json $V3/agent_sagemaker-hrc-slm-tuned-qwen35-v3_test_heldout_v3.json \
  $V3/agent_bedrock-claude-sonnet-5-5_test_v3nr.json $V3/agent_bedrock-claude-sonnet-5-5_test_heldout_v3full.json \
  --reference bedrock:claude-sonnet-5-5 --stem v31
# probes: every saved locked run (v3.1 and v3), one scored comparison; aggregates only, as the probes plan requires
x uv run python scripts/report_probes_v3.py --glob 'results/agent_*_probes-v3-locked-v3*.json' --stem v31 --final
if [ "$DRY" != 1 ]; then
  for f in ${X}_test_v31.json ${X}_test_heldout_v31.json results/agent_sagemaker-${EP}_probes-v3-locked-v31.json; do
    python3 -c "import json,sys;d=json.load(open(sys.argv[1]));assert d['pipeline']=='v3' and d['grader']=='v3';print(sys.argv[1],'n',d['metrics']['overall']['n'],'task_success',round(d['metrics']['overall']['task_success'],3))" $f || exit 1
  done
fi
echo "[$(ts)] ALL DONE: results/agent_report_v31.md results/probes_v3_report_v31.md"
