#!/bin/bash
# SageMaker runs "<image> serve"; serve on 8080 with SM_VLLM_<NAME> -> --<name> flags (true -> bare flag).
set -euo pipefail
args=()
while IFS='=' read -r key value; do
  [ "$key" = SM_VLLM_MODEL ] && continue
  flag="--$(echo "${key#SM_VLLM_}" | tr '[:upper:]_' '[:lower:]-')"
  if [ "$value" = true ]; then args+=("$flag"); elif [ "$value" != false ]; then args+=("$flag" "$value"); fi
done < <(env | grep '^SM_VLLM_')
exec vllm serve "${SM_VLLM_MODEL:-/opt/ml/model}" --host 0.0.0.0 --port 8080 "${args[@]}"
