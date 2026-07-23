#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib.sh
source "${SCRIPT_DIR}/lib.sh"
load_env
select_compose

exec "${COMPOSE[@]}" --env-file "${ENV_FILE}" --file "${ROOT_DIR}/compose.yaml" "$@"
