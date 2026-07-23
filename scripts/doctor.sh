#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib.sh
source "${SCRIPT_DIR}/lib.sh"

failures=0

pass() { printf 'PASS  %s\n' "$*"; }
fail() { printf 'FAIL  %s\n' "$*" >&2; failures=$((failures + 1)); }

[[ "$(uname -s)" == "Linux" ]] && pass "Linux host" || fail "Linux is required"
[[ "$(uname -m)" == "x86_64" ]] && pass "x86_64 host" || fail "linux/amd64 is required"

for command_name in curl jq python3; do
  if command -v "${command_name}" >/dev/null 2>&1; then
    pass "${command_name} found"
  else
    fail "${command_name} is required"
  fi
done

if compgen -G '/dev/dri/renderD*' >/dev/null; then
  pass "render device found"
else
  fail "no /dev/dri/renderD* device"
fi

if [[ -d /dev/dri/by-path ]]; then
  pass "/dev/dri/by-path found"
else
  fail "/dev/dri/by-path is required by the validated oneCCL setup"
fi

expected_gpu_pci_id="${EXPECTED_GPU_PCI_ID:-8086:64a0}"
if command -v lspci >/dev/null 2>&1 \
  && lspci -nn | grep -Fqi "${expected_gpu_pci_id}"; then
  pass "validated Intel graphics PCI device found (${expected_gpu_pci_id})"
else
  fail "expected Intel graphics PCI device ${expected_gpu_pci_id} not found"
fi

if command -v lspci >/dev/null 2>&1 \
  && lspci -nnk -d "${expected_gpu_pci_id}" | grep -Fq 'Kernel driver in use: xe'; then
  pass "xe kernel driver active"
else
  fail "xe kernel driver is not active for ${expected_gpu_pci_id}"
fi

mem_kib="$(awk '/MemTotal:/ {print $2}' /proc/meminfo)"
if (( mem_kib >= 30000000 )); then
  pass "at least 30,000,000 KiB system memory"
else
  fail "this profile expects approximately 32 GiB unified memory"
fi

if select_docker; then
  pass "Docker daemon available"
else
  fail "Docker daemon unavailable"
fi

if select_compose; then
  compose_version="$("${COMPOSE[@]}" version --short 2>/dev/null || true)"
  if [[ "${compose_version}" == 2.* || "${compose_version}" == v2.* ]]; then
    pass "Docker Compose v2 available (${compose_version})"
  else
    fail "Docker Compose v2 is required (found ${compose_version:-unknown})"
  fi
else
  fail "Docker Compose unavailable"
fi

if [[ -f "${ENV_FILE}" ]]; then
  load_env
  if [[ -d "${MODEL_DIR:-}" ]] || sudo -n test -d "${MODEL_DIR:-}" 2>/dev/null; then
    pass "MODEL_DIR exists"
  else
    fail "MODEL_DIR is missing or invalid"
  fi
else
  fail "copy .env.example to .env"
fi

if (( failures > 0 )); then
  echo "Preflight failed with ${failures} issue(s)." >&2
  exit 1
fi

echo "Preflight passed."
