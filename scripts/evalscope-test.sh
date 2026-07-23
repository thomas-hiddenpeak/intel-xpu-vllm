#!/usr/bin/env bash

set -euo pipefail

eval_script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
eval_root="$(cd -- "${eval_script_dir}/.." && pwd)"
eval_mode="${1:-all}"
eval_bin="${EVALSCOPE_BIN:-${eval_root}/.venv-evalscope/bin/evalscope}"
eval_base_url="${EVALSCOPE_BASE_URL:-http://127.0.0.1:8000}"
eval_base_url="${eval_base_url%/}"
eval_api_url="${eval_base_url}/v1"
eval_api_key="${VLLM_API_KEY:-EMPTY}"
eval_output_root="${EVALSCOPE_OUTPUT_ROOT:-${eval_root}/acceptance-results/evalscope-$(date -u +%Y%m%dT%H%M%SZ)}"
eval_model="${EVALSCOPE_MODEL:-${VLLM_SERVED_MODEL:-}}"
eval_tokenizer_path="${EVALSCOPE_TOKENIZER_PATH:-}"
evalscope_cache="${EVALSCOPE_CACHE:-${eval_root}/cache/evalscope}"
modelscope_cache="${MODELSCOPE_CACHE:-${eval_root}/cache/modelscope}"

if [[ -z "${eval_model}" ]]; then
  echo "Set EVALSCOPE_MODEL (or VLLM_SERVED_MODEL)." >&2
  exit 1
fi
if [[ ! -x "${eval_bin}" ]]; then
  echo "EvalScope is missing: ${eval_bin}. Run scripts/setup-evalscope.sh first." >&2
  exit 1
fi
if [[ "$("${eval_bin}" --version)" != "evalscope 1.9.0" ]]; then
  echo "This runner requires EvalScope 1.9.0." >&2
  exit 1
fi
if [[ ! "${eval_base_url}" =~ ^https?://[^/@]+$ ]]; then
  echo "EVALSCOPE_BASE_URL must be an HTTP(S) origin without /v1: ${eval_base_url}" >&2
  exit 1
fi

eval_auth=()
if [[ -n "${VLLM_API_KEY:-}" ]]; then
  eval_auth=(-H "Authorization: Bearer ${VLLM_API_KEY}")
fi
curl --fail --silent --show-error \
  "${eval_auth[@]}" \
  "${eval_base_url}/health" >/dev/null

export EVALSCOPE_CACHE="${evalscope_cache}"
export MODELSCOPE_CACHE="${modelscope_cache}"
export EVALSCOPE_LANGUAGE="zh"
if [[ "${EVALSCOPE_OFFLINE:-0}" == "1" ]]; then
  export HF_DATASETS_OFFLINE=1
  export HF_HUB_OFFLINE=1
  export MODELSCOPE_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
fi
mkdir -p "${EVALSCOPE_CACHE}" "${MODELSCOPE_CACHE}" "${eval_output_root}"

eval_common_args=(
  eval
  --model "${eval_model}"
  --model-id "${eval_model}"
  --api-url "${eval_api_url}"
  --api-key "${eval_api_key}"
  --eval-type openai_api
  --eval-backend Native
  --dataset-hub modelscope
  --dataset-dir "${MODELSCOPE_CACHE}/datasets"
  --eval-batch-size 1
  --seed 42
  --judge-strategy rule
  --collect-perf
  --no-timestamp
)

require_new_output() {
  local target="$1"
  if [[ -e "${target}" ]]; then
    echo "Refusing to overwrite EvalScope output: ${target}" >&2
    exit 1
  fi
}

run_arc20() {
  local target="${eval_output_root}/arc20"
  require_new_output "${target}"
  "${eval_bin}" "${eval_common_args[@]}" \
    --datasets arc \
    --dataset-args '{"arc":{"subset_list":["ARC-Challenge"],"few_shot_num":0}}' \
    --limit 20 \
    --generation-config '{"max_tokens":64,"temperature":0,"seed":42,"stream":true,"timeout":600,"retries":2,"retry_interval":5,"extra_body":{"chat_template_kwargs":{"enable_thinking":false}}}' \
    --work-dir "${target}"
}

run_ceval_network() {
  local target="${eval_output_root}/ceval-network"
  require_new_output "${target}"
  "${eval_bin}" "${eval_common_args[@]}" \
    --datasets ceval \
    --dataset-args '{"ceval":{"subset_list":["computer_network"],"few_shot_num":0,"system_prompt":"你是选择题答题器。必须且只能输出一行：答案：A、答案：B、答案：C 或答案：D。严禁解释。"}}' \
    --limit 20 \
    --generation-config '{"max_tokens":32,"temperature":0,"seed":42,"stream":true,"timeout":600,"retries":2,"retry_interval":5,"extra_body":{"chat_template_kwargs":{"enable_thinking":false}}}' \
    --work-dir "${target}"
}

run_perf256x64() {
  local target="${eval_output_root}/perf256x64"
  require_new_output "${target}"
  if [[ -z "${eval_tokenizer_path}" || ! -r "${eval_tokenizer_path}/tokenizer_config.json" ]]; then
    echo "Set EVALSCOPE_TOKENIZER_PATH to a readable tokenizer directory." >&2
    exit 1
  fi
  "${eval_bin}" perf \
    --model "${eval_model}" \
    --name "${eval_model}" \
    --url "${eval_api_url}/completions" \
    --api openai \
    --api-key "${eval_api_key}" \
    --no-test-connection \
    --dataset random \
    --tokenizer-path "${eval_tokenizer_path}" \
    --min-prompt-length 256 \
    --max-prompt-length 256 \
    --prefix-length 0 \
    --min-tokens 64 \
    --max-tokens 64 \
    --tokenize-prompt \
    --extra-args '{"ignore_eos":true}' \
    --parallel 1 \
    --number 20 \
    --warmup-num 2 \
    --temperature 0 \
    --seed 42 \
    --stream \
    --outputs-dir "${target}" \
    --no-timestamp
}

case "${eval_mode}" in
  arc20)
    run_arc20
    ;;
  ceval-network)
    run_ceval_network
    ;;
  perf256x64)
    run_perf256x64
    ;;
  suite)
    run_arc20
    run_ceval_network
    ;;
  all)
    run_arc20
    run_ceval_network
    run_perf256x64
    ;;
  *)
    echo "Usage: $0 {arc20|ceval-network|perf256x64|suite|all}" >&2
    exit 2
    ;;
esac

echo "EvalScope output: ${eval_output_root}"
