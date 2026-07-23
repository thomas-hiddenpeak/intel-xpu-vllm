#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="${ENV_FILE:-${ROOT_DIR}/.env}"

load_env() {
  if [[ ! -f "${ENV_FILE}" ]]; then
    echo "Missing ${ENV_FILE}. Copy .env.example to .env and set MODEL_DIR." >&2
    return 1
  fi
  set -a
  # shellcheck disable=SC1090
  source "${ENV_FILE}"
  set +a
  : "${VLLM_IMAGE:=intel-xpu-vllm:qwen35b-w4g32-mtp2-v0.1.0}"
  : "${CONTAINER_NAME:=intel-xpu-vllm-qwen35}"
  : "${SERVED_MODEL_NAME:=qwen3.6-35b-a3b-awq-ct-mtp-2}"
  : "${BIND_ADDRESS:=127.0.0.1}"
  : "${VLLM_PORT:=8000}"
  : "${VLLM_API_KEY:=}"
}

select_docker() {
  if docker info >/dev/null 2>&1; then
    DOCKER=(docker)
  elif sudo -n docker info >/dev/null 2>&1; then
    DOCKER=(sudo -n docker)
  else
    echo "Docker daemon is unavailable to this user (directly or through passwordless sudo)." >&2
    return 1
  fi
}

select_compose() {
  select_docker
  if "${DOCKER[@]}" compose version >/dev/null 2>&1; then
    COMPOSE=("${DOCKER[@]}" compose)
  else
    echo "Docker Compose v2 is required." >&2
    return 1
  fi
}

auth_args() {
  AUTH_ARGS=()
  if [[ -n "${VLLM_API_KEY:-}" ]]; then
    AUTH_ARGS=(-H "Authorization: Bearer ${VLLM_API_KEY}")
  fi
}
