#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib.sh
source "${SCRIPT_DIR}/lib.sh"
load_env
select_docker
auth_args

timeout_seconds="${READY_TIMEOUT:-1200}"
deadline=$((SECONDS + timeout_seconds))
url="http://${BIND_ADDRESS}:${VLLM_PORT}/health"

echo "Waiting up to ${timeout_seconds}s for ${url}"
while (( SECONDS < deadline )); do
  if curl --fail --silent --show-error "${AUTH_ARGS[@]}" "${url}" >/dev/null 2>&1; then
    echo "vLLM is ready."
    exit 0
  fi
  state="$("${DOCKER[@]}" inspect --format '{{.State.Status}}' "${CONTAINER_NAME}" 2>/dev/null || true)"
  if [[ "${state}" == "exited" || "${state}" == "dead" ]]; then
    "${DOCKER[@]}" logs --tail 160 "${CONTAINER_NAME}" >&2 || true
    exit 1
  fi
  sleep 5
done

"${DOCKER[@]}" logs --tail 160 "${CONTAINER_NAME}" >&2 || true
echo "Timed out waiting for vLLM." >&2
exit 1
