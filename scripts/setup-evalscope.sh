#!/usr/bin/env bash

set -euo pipefail

setup_script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
setup_root="$(cd -- "${setup_script_dir}/.." && pwd)"
setup_venv="${EVALSCOPE_VENV:-${setup_root}/.venv-evalscope}"

if [[ -n "${EVALSCOPE_PYTHON:-}" ]]; then
  setup_python="${EVALSCOPE_PYTHON}"
elif command -v python3.12 >/dev/null 2>&1; then
  setup_python="$(command -v python3.12)"
else
  setup_python="$(command -v python3)"
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "Missing uv. Install uv before setting up EvalScope." >&2
  exit 1
fi
if [[ ! -x "${setup_python}" ]]; then
  echo "Python interpreter is not executable: ${setup_python}" >&2
  exit 1
fi
if [[ ! -f "${setup_root}/requirements-evalscope.txt" ]]; then
  echo "Missing requirements-evalscope.txt" >&2
  exit 1
fi

if [[ ! -x "${setup_venv}/bin/python" ]]; then
  uv venv --python "${setup_python}" "${setup_venv}"
fi

uv pip install \
  --python "${setup_venv}/bin/python" \
  --require-hashes \
  --requirement "${setup_root}/requirements-evalscope.txt"

setup_version="$("${setup_venv}/bin/evalscope" --version)"
if [[ "${setup_version}" != "evalscope 1.9.0" ]]; then
  echo "Unexpected EvalScope version: ${setup_version}" >&2
  exit 1
fi
echo "${setup_version}"
