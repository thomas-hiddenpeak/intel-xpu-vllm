#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib.sh
source "${SCRIPT_DIR}/lib.sh"
load_env
auth_args

base_url="http://${BIND_ADDRESS}:${VLLM_PORT}"
curl --fail --silent --show-error "${AUTH_ARGS[@]}" "${base_url}/health" >/dev/null

models_json="$(curl --fail --silent --show-error "${AUTH_ARGS[@]}" "${base_url}/v1/models")"
jq -e --arg model "${SERVED_MODEL_NAME}" '.data | any(.id == $model)' <<<"${models_json}" >/dev/null

payload="$(jq -cn --arg model "${SERVED_MODEL_NAME}" '{model:$model,messages:[{role:"user",content:"只回答：Intel XPU 服务正常"}],chat_template_kwargs:{enable_thinking:false},max_tokens:48,temperature:0}')"
response="$(curl --fail --silent --show-error "${AUTH_ARGS[@]}" -H 'Content-Type: application/json' -d "${payload}" "${base_url}/v1/chat/completions")"
jq -e '.choices[0].message.content | type == "string" and length > 0' <<<"${response}" >/dev/null

echo "Smoke test passed."
jq '{id,model,usage,content:.choices[0].message.content}' <<<"${response}"
