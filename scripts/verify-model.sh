#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib.sh
source "${script_dir}/lib.sh"

caller_model_dir="${MODEL_DIR:-}"
caller_manifest="${MODEL_MANIFEST:-}"
if [[ -f "${ENV_FILE}" ]]; then
  load_env
fi

model_dir="${MODEL_DIR:-}"
manifest="${MODEL_MANIFEST:-${ROOT_DIR}/model/model.lock.json}"
if [[ -n "${caller_model_dir}" ]]; then
  model_dir="${caller_model_dir}"
fi
if [[ -n "${caller_manifest}" ]]; then
  manifest="${caller_manifest}"
fi
if [[ $# -gt 0 && "${1}" != -* ]]; then
  model_dir="$1"
  shift
fi
if [[ "${manifest}" != /* ]]; then
  manifest="${ROOT_DIR}/${manifest}"
fi

if [[ -z "${model_dir}" ]]; then
  echo "Usage: $0 /absolute/path/to/model [verification options]" >&2
  echo "Alternatively set MODEL_DIR and optionally MODEL_MANIFEST." >&2
  exit 2
fi

verify_command=(
  python3 "${script_dir}/model-manifest.py" verify
  --model-dir "${model_dir}"
  --manifest "${manifest}"
  "$@"
)

if [[ -r "${model_dir}/config.json" ]] \
  && [[ -z "$(find "${model_dir}" -type f ! -readable -print -quit 2>/dev/null)" ]]; then
  exec "${verify_command[@]}"
fi

if sudo -n test -d "${model_dir}" 2>/dev/null; then
  exec sudo -n "${verify_command[@]}"
fi

echo "Model directory is not readable: ${model_dir}" >&2
exit 1
