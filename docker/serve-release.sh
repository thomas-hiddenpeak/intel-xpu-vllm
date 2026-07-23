#!/usr/bin/env bash

set -euo pipefail

: "${MODEL_PATH:=/models/model}"
: "${SERVED_MODEL_NAME:=qwen3.6-35b-a3b-awq-ct-mtp-2}"
: "${SERVER_HOST:=0.0.0.0}"
: "${SERVER_PORT:=8000}"
: "${MODEL_DTYPE:=bfloat16}"
: "${MAX_MODEL_LEN:=512}"
: "${GPU_MEMORY_UTILIZATION:=0.80}"
: "${BLOCK_SIZE:=64}"
: "${MAX_NUM_SEQS:=1}"
: "${MAX_NUM_BATCHED_TOKENS:=512}"
: "${SPECULATIVE_CONFIG:={\"method\":\"mtp\",\"num_speculative_tokens\":2}}"
: "${MODEL_LOADER_EXTRA_CONFIG:={\"enable_weights_track\":true}}"
: "${ENFORCE_EAGER:=1}"
: "${LANGUAGE_MODEL_ONLY:=1}"
: "${GENERATION_CONFIG:=vllm}"

if [[ ! -r "${MODEL_PATH}/config.json" ]]; then
  echo "Model is not readable at ${MODEL_PATH}; expected config.json." >&2
  exit 2
fi

args=(
  serve "${MODEL_PATH}"
  --served-model-name "${SERVED_MODEL_NAME}"
  --host "${SERVER_HOST}"
  --port "${SERVER_PORT}"
  --dtype "${MODEL_DTYPE}"
  --block-size "${BLOCK_SIZE}"
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"
  --max-model-len "${MAX_MODEL_LEN}"
  --max-num-seqs "${MAX_NUM_SEQS}"
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}"
  --generation-config "${GENERATION_CONFIG}"
  --model-loader-extra-config "${MODEL_LOADER_EXTRA_CONFIG}"
  --speculative-config "${SPECULATIVE_CONFIG}"
  --tensor-parallel-size 1
)

if [[ "${ENFORCE_EAGER}" == "1" ]]; then
  args+=(--enforce-eager)
fi

if [[ "${LANGUAGE_MODEL_ONLY}" == "1" ]]; then
  args+=(--language-model-only)
fi

if [[ -n "${VLLM_API_KEY:-}" ]]; then
  args+=(--api-key "${VLLM_API_KEY}")
fi

exec vllm "${args[@]}"
