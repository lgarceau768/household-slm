#!/bin/bash
# Read-only cost watch every 10 min; after HARD_STOP+30 min, force-teardown every hrc-slm endpoint in both regions.
set -u
: "${HARD_STOP:?}"
cd /Users/lgarceau/Code/personal/llm-class-final
export AWS_PROFILE=llm_class
KILL=$(date -u -j -v+30M -f %Y%m%d%H%M "$HARD_STOP" +%Y%m%d%H%M)
while true; do
  echo "== $(date -u +%FT%TZ)"
  uv run --group aws python scripts/aws_cost_watch.py 2>&1 | grep -E "burn|endpoint|training" | head -8
  if [ "$(date -u +%Y%m%d%H%M)" -gt "$KILL" ]; then
    for RG in us-west-2 us-east-1 us-east-2 ca-central-1; do
      for EP in $(aws sagemaker list-endpoints --region $RG --query "Endpoints[?starts_with(EndpointName,'hrc-slm')].EndpointName" --output text); do
        echo "WATCHDOG teardown $EP $RG"; AWS_REGION=$RG uv run --group aws python -m hrc_slm.serve teardown --endpoint $EP --region $RG
      done
    done
    LEFT=$(for RG in us-west-2 us-east-1 us-east-2 ca-central-1; do aws sagemaker list-endpoints --region $RG --query "Endpoints[?starts_with(EndpointName,'hrc-slm')].EndpointName" --output text; done | tr -d '[:space:]')
    [ -z "$LEFT" ] && { echo "WATCHDOG: all clear"; exit 0; }
  fi
  sleep 600
done
