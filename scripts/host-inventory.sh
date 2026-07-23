#!/usr/bin/env bash

# Print a shareable, read-only host inventory. It intentionally omits hostname,
# network addresses, DMI serials, and Docker daemon/container state.
set -uo pipefail
export LC_ALL=C

section() {
  printf '\n## %s\n' "$1"
}

command_or_missing() {
  local command_name="$1"
  shift
  if command -v "${command_name}" >/dev/null 2>&1; then
    "$@" 2>&1 || printf '%s command failed\n' "${command_name}"
  else
    printf '%s: not installed\n' "${command_name}"
  fi
}

printf '# Intel XPU vLLM host inventory\n'
printf 'captured_at_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
printf 'privacy=hostname, network addresses, serial numbers, and container state omitted\n'

section "Operating system"
uname -srvmo 2>&1 || true
if [[ -r /etc/os-release ]]; then
  grep -E '^(NAME|VERSION|ID|VERSION_ID|VERSION_CODENAME)=' /etc/os-release || true
fi

section "CPU"
if command -v lscpu >/dev/null 2>&1; then
  lscpu | grep -E \
    '^(Architecture|CPU\(s\)|On-line CPU|Vendor ID|Model name|CPU family|Model:|Stepping|Thread|Core|Socket|CPU max MHz|CPU min MHz|NUMA node)' \
    || true
else
  echo 'lscpu: not installed'
fi

section "Memory"
command_or_missing free free -h
grep -E '^(MemTotal|MemAvailable|SwapTotal|SwapFree):' /proc/meminfo 2>/dev/null || true

section "PCI graphics"
if command -v lspci >/dev/null 2>&1; then
  lspci -nnk | awk '
    /VGA compatible controller|Display controller|3D controller/ { printing=1; lines=0 }
    printing { print; lines++ }
    printing && lines >= 5 { printing=0 }
  '
else
  echo 'lspci: not installed'
fi

section "DRM devices"
if [[ -d /dev/dri ]]; then
  find /dev/dri -maxdepth 2 -printf '%M %u:%g %p -> %l\n' 2>/dev/null | sort
else
  echo '/dev/dri: missing'
fi
for card in /sys/class/drm/card*; do
  [[ -e "${card}" ]] || continue
  [[ "$(basename "${card}")" =~ ^card[0-9]+$ ]] || continue
  printf '%s\n' "${card}"
  for field in vendor device revision; do
    [[ -r "${card}/device/${field}" ]] \
      && printf '  %s=%s\n' "${field}" "$(<"${card}/device/${field}")"
  done
  if [[ -L "${card}/device/driver" ]]; then
    printf '  driver=%s\n' "$(basename "$(readlink -f "${card}/device/driver")")"
  fi
done

section "Intel userspace packages"
if command -v dpkg-query >/dev/null 2>&1; then
  dpkg-query -W -f='${binary:Package}\t${Version}\n' \
    'intel-opencl-icd' 'intel-level-zero-gpu' 'libze-intel-gpu1' 'libze1' \
    2>/dev/null | awk -F '\t' 'NF >= 2 && $2 != ""' | sort || true
else
  echo 'dpkg-query: not installed'
fi

section "Compute tools"
if command -v clinfo >/dev/null 2>&1; then
  clinfo --version 2>&1 | head -n 2 || true
  clinfo --list 2>&1 || true
else
  echo 'clinfo: not installed'
fi
if command -v sycl-ls >/dev/null 2>&1; then
  sycl-ls 2>&1 || true
else
  echo 'sycl-ls: not installed'
fi
if command -v xpu-smi >/dev/null 2>&1; then
  xpu-smi --version 2>&1 || true
else
  echo 'xpu-smi: not installed'
fi

section "Container CLI"
if command -v docker >/dev/null 2>&1; then
  docker --version 2>&1 || true
else
  echo 'docker: not installed'
fi
if command -v podman >/dev/null 2>&1; then
  podman --version 2>&1 || true
else
  echo 'podman: not installed'
fi

section "Kernel modules"
for module in xe i915; do
  if command -v modinfo >/dev/null 2>&1 && modinfo "${module}" >/dev/null 2>&1; then
    modinfo -F version "${module}" 2>/dev/null \
      | sed "s/^/${module}.version=/" || true
    modinfo -F srcversion "${module}" 2>/dev/null \
      | sed "s/^/${module}.srcversion=/" || true
  else
    printf '%s: unavailable\n' "${module}"
  fi
done
