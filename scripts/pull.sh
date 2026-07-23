#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib.sh
source "${SCRIPT_DIR}/lib.sh"
load_env
select_docker

if [[ "${VLLM_IMAGE}" != *@sha256:* ]]; then
  echo "Registry deployment requires VLLM_IMAGE to use an immutable @sha256 digest." >&2
  exit 1
fi

"${DOCKER[@]}" pull "${VLLM_IMAGE}"
"${DOCKER[@]}" image inspect "${VLLM_IMAGE}" \
  --format 'Pulled {{index .RepoDigests 0}}'
