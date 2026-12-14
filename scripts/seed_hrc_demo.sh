#!/usr/bin/env bash
# Load the SYNTHETIC demo household into the empty EFS volume with a one-off ECS run-task (command override).
#
#   scripts/seed_hrc_demo.sh
#
# Run it after the image is pushed and before the service has a running task (app_desired_count = 0): SQLite on EFS has
# one writer. The loader refuses a database that already has data, so a second run fails harmlessly. Cluster, task
# definition, subnets and security group come from terraform output. Only synthetic data is ever loaded.
set -euo pipefail

export AWS_PROFILE="${AWS_PROFILE:-llm_class}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
tf() { terraform -chdir="$HERE/infra" output -raw "$1"; }

REGION="$(tf app_ecr_repository_url | cut -d. -f4)" # <account>.dkr.ecr.<region>.amazonaws.com/<repo>
CLUSTER="$(tf app_ecs_cluster)"
SERVICE="$(tf app_ecs_service)"
TASKDEF="$(tf app_task_definition)"
LOGGROUP="$(tf app_log_group)"
SG="$(tf app_task_security_group)"
SUBNETS="$(terraform -chdir="$HERE/infra" output -json app_task_subnets | python3 -c 'import json,sys; print(",".join(json.load(sys.stdin)))')"

RUNNING="$(aws ecs describe-services --region "$REGION" --cluster "$CLUSTER" --services "$SERVICE" --query 'services[0].runningCount' --output text)"
if [ "$RUNNING" != 0 ]; then
  echo "The service has $RUNNING running task(s). Apply with -var app_desired_count=0 first (single SQLite writer)." >&2
  exit 1
fi

TASK_ARN="$(aws ecs run-task --region "$REGION" --cluster "$CLUSTER" --launch-type FARGATE --task-definition "$TASKDEF" \
  --network-configuration "awsvpcConfiguration={subnets=[$SUBNETS],securityGroups=[$SG],assignPublicIp=ENABLED}" \
  --overrides '{"containerOverrides":[{"name":"hrc","command":["bun","apps/server/src/seed/demo.ts"]}]}' \
  --query 'tasks[0].taskArn' --output text)"
echo "seed task: $TASK_ARN"
aws ecs wait tasks-stopped --region "$REGION" --cluster "$CLUSTER" --tasks "$TASK_ARN"

CODE="$(aws ecs describe-tasks --region "$REGION" --cluster "$CLUSTER" --tasks "$TASK_ARN" --query 'tasks[0].containers[0].exitCode' --output text)"
TASK_ID="${TASK_ARN##*/}"
aws logs get-log-events --region "$REGION" --log-group-name "$LOGGROUP" --log-stream-name "hrc/hrc/$TASK_ID" \
  --query 'events[].message' --output text | tail -n 15 || true
if [ "$CODE" != 0 ]; then
  echo "seed failed (exit $CODE). If the database already has data, that is expected: the loader never mixes into one." >&2
  exit 1
fi
echo "seeded. Next: terraform -chdir=infra apply -var app_desired_count=1 ... then open the app_url output."
