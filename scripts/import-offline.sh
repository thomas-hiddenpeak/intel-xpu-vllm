#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib.sh
source "${SCRIPT_DIR}/lib.sh"
select_docker

archive="${1:?Usage: import-offline.sh IMAGE.tar.zst}"
command -v zstd >/dev/null 2>&1 || { echo "zstd is required." >&2; exit 1; }
[[ -f "${archive}.sha256" ]] || { echo "Missing ${archive}.sha256" >&2; exit 1; }
(cd -- "$(dirname -- "${archive}")" && sha256sum --check "$(basename -- "${archive}").sha256")
zstd --decompress --stdout "${archive}" | "${DOCKER[@]}" load
