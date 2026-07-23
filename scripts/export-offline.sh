#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib.sh
source "${SCRIPT_DIR}/lib.sh"
load_env
select_docker

command -v zstd >/dev/null 2>&1 || { echo "zstd is required." >&2; exit 1; }
output_dir="${1:-${ROOT_DIR}/dist}"
mkdir -p "${output_dir}"
archive="${output_dir}/intel-xpu-vllm-${RELEASE_VERSION:-0.1.0}-amd64.tar.zst"

"${DOCKER[@]}" image inspect "${VLLM_IMAGE}" >/dev/null
"${DOCKER[@]}" save "${VLLM_IMAGE}" | zstd -T0 -10 -o "${archive}"
(cd -- "${output_dir}" && \
  sha256sum "$(basename -- "${archive}")" \
    >"$(basename -- "${archive}").sha256")
echo "Offline image: ${archive}"
