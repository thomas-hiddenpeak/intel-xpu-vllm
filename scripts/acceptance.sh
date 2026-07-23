#!/usr/bin/env bash

set -euo pipefail

accept_script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
accept_root="$(cd -- "${accept_script_dir}/.." && pwd)"
accept_mode="${1:-run}"
if (( $# > 0 )); then
  shift
fi

accept_thresholds="${ACCEPTANCE_THRESHOLDS:-${accept_root}/acceptance/thresholds.json}"
accept_golden="${ACCEPTANCE_GOLDEN:-${accept_root}/acceptance/golden-quality.json}"
accept_output_root="${ACCEPTANCE_OUTPUT_ROOT:-}"
accept_base_url="${ACCEPTANCE_BASE_URL:-http://127.0.0.1:8000}"
accept_model="${ACCEPTANCE_MODEL:-qwen3.6-35b-a3b-awq-ct-mtp-2}"
accept_tokenizer="${ACCEPTANCE_TOKENIZER_PATH:-}"
accept_evalscope_bin="${EVALSCOPE_BIN:-${accept_root}/.venv-evalscope/bin/evalscope}"
accept_modelscope_cache="${MODELSCOPE_CACHE:-${accept_root}/cache/modelscope}"
accept_evalscope_cache="${EVALSCOPE_CACHE:-${accept_root}/cache/evalscope}"
accept_analyzer="${accept_root}/acceptance/analyze.py"

usage() {
  cat <<'EOF'
Usage:
  scripts/acceptance.sh validate [options]
  scripts/acceptance.sh run --tokenizer-path PATH [options]
  scripts/acceptance.sh analyze --output-root PATH [options]

Options:
  --output-root PATH     New result directory for run; existing directory for analyze
  --base-url URL         OpenAI-compatible origin, default http://127.0.0.1:8000
  --model NAME           Served model alias
  --tokenizer-path PATH  Readable tokenizer directory required by performance test
  --thresholds PATH      Acceptance threshold JSON
  --golden PATH          Versioned quality golden JSON
  --evalscope-bin PATH   EvalScope executable

The evidence runner intentionally rejects authenticated endpoints because
EvalScope 1.9.0 persists its API key in benchmark_args.json. This runner never
starts, stops, or inspects a container or accelerator.
EOF
}

while (( $# > 0 )); do
  case "$1" in
    --output-root)
      accept_output_root="$2"
      shift 2
      ;;
    --base-url)
      accept_base_url="$2"
      shift 2
      ;;
    --model)
      accept_model="$2"
      shift 2
      ;;
    --tokenizer-path)
      accept_tokenizer="$2"
      shift 2
      ;;
    --thresholds)
      accept_thresholds="$2"
      shift 2
      ;;
    --golden)
      accept_golden="$2"
      shift 2
      ;;
    --evalscope-bin)
      accept_evalscope_bin="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

for accept_command in python3 curl; do
  if ! command -v "${accept_command}" >/dev/null 2>&1; then
    echo "Missing required command: ${accept_command}" >&2
    exit 1
  fi
done

run_analyzer() {
  python3 "${accept_analyzer}" "$@"
}

case "${accept_mode}" in
  validate)
    run_analyzer validate-config \
      --thresholds "${accept_thresholds}" \
      --golden "${accept_golden}"
    run_analyzer selftest \
      --thresholds "${accept_thresholds}" \
      --golden "${accept_golden}"
    exit 0
    ;;
  analyze)
    if [[ -z "${accept_output_root}" || ! -d "${accept_output_root}" ]]; then
      echo "analyze requires an existing --output-root." >&2
      exit 2
    fi
    run_analyzer analyze \
      --run-root "${accept_output_root}" \
      --thresholds "${accept_thresholds}" \
      --golden "${accept_golden}"
    exit $?
    ;;
  run)
    ;;
  *)
    echo "Unknown mode: ${accept_mode}" >&2
    usage >&2
    exit 2
    ;;
esac

if [[ -z "${accept_tokenizer}" || ! -r "${accept_tokenizer}/tokenizer_config.json" ]]; then
  echo "run requires --tokenizer-path with tokenizer_config.json." >&2
  exit 2
fi
accept_tokenizer="$(cd -- "${accept_tokenizer}" && pwd -P)"
if [[ -n "${VLLM_API_KEY:-}" ]]; then
  echo "Authenticated acceptance is disabled: EvalScope 1.9.0 persists API keys in its artifacts." >&2
  echo "Run the acceptance endpoint on a trusted local unauthenticated interface." >&2
  exit 2
fi
if [[ ! -x "${accept_evalscope_bin}" ]]; then
  echo "EvalScope executable is missing: ${accept_evalscope_bin}" >&2
  echo "Run scripts/setup-evalscope.sh first." >&2
  exit 1
fi
if [[ -z "${accept_output_root}" ]]; then
  accept_output_root="${accept_root}/acceptance-results/$(date -u +%Y%m%dT%H%M%SZ)"
fi
if [[ -e "${accept_output_root}" ]]; then
  echo "Refusing to overwrite output root: ${accept_output_root}" >&2
  exit 1
fi

accept_base_url="${accept_base_url%/}"
mkdir -p "${accept_output_root}/preflight"
run_analyzer make-run-config \
  --run-root "${accept_output_root}" \
  --thresholds "${accept_thresholds}" \
  --golden "${accept_golden}" \
  --evalscope-binary "${accept_evalscope_bin}" \
  --base-url "${accept_base_url}" \
  --model "${accept_model}" \
  --tokenizer-path "${accept_tokenizer}" \
  --modelscope-cache "${accept_modelscope_cache}" \
  --evalscope-cache "${accept_evalscope_cache}"

accept_auth=()
if [[ -n "${VLLM_API_KEY:-}" ]]; then
  accept_auth=(-H "Authorization: Bearer ${VLLM_API_KEY}")
fi

capture_url() {
  local url="$1"
  local output="$2"
  local status_output="$3"
  local status
  set +e
  curl --fail --silent --show-error \
    "${accept_auth[@]}" \
    "${url}" \
    --output "${output}"
  status=$?
  set -e
  printf '%s\n' "${status}" >"${status_output}"
  return 0
}

run_evalscope() {
  local mode="$1"
  local output_root="$2"
  local stdout_log="$3"
  local stderr_log="$4"
  local status_output="$5"
  local status
  set +e
  EVALSCOPE_BIN="${accept_evalscope_bin}" \
    EVALSCOPE_BASE_URL="${accept_base_url}" \
    EVALSCOPE_MODEL="${accept_model}" \
    EVALSCOPE_TOKENIZER_PATH="${accept_tokenizer}" \
    EVALSCOPE_OUTPUT_ROOT="${output_root}" \
    EVALSCOPE_CACHE="${accept_evalscope_cache}" \
    MODELSCOPE_CACHE="${accept_modelscope_cache}" \
    "${accept_script_dir}/evalscope-test.sh" "${mode}" \
    >"${stdout_log}" 2>"${stderr_log}"
  status=$?
  set -e
  printf '%s\n' "${status}" >"${status_output}"
  return 0
}

set +e
"${accept_evalscope_bin}" --version \
  >"${accept_output_root}/preflight/evalscope-version.txt" \
  2>"${accept_output_root}/preflight/evalscope-version.stderr.log"
accept_version_status=$?
set -e
printf '%s\n' "${accept_version_status}" \
  >"${accept_output_root}/preflight/evalscope-version.exit-status.txt"
capture_url \
  "${accept_base_url}/health" \
  "${accept_output_root}/preflight/health.body" \
  "${accept_output_root}/preflight/health.exit-status.txt"
capture_url \
  "${accept_base_url}/v1/models" \
  "${accept_output_root}/preflight/models.json" \
  "${accept_output_root}/preflight/models.exit-status.txt"

accept_preflight_failed=0
if [[ "${accept_version_status}" != "0" \
    || "$(<"${accept_output_root}/preflight/health.exit-status.txt")" != "0" \
    || "$(<"${accept_output_root}/preflight/models.exit-status.txt")" != "0" ]]; then
  accept_preflight_failed=1
elif ! run_analyzer check-models \
    --path "${accept_output_root}/preflight/models.json" \
    --model "${accept_model}"; then
  accept_preflight_failed=1
fi

if (( accept_preflight_failed == 0 )); then
  for accept_run_number in 1 2 3; do
    accept_perf_root="${accept_output_root}/performance/run-${accept_run_number}"
    mkdir -p "${accept_perf_root}"
    capture_url \
      "${accept_base_url}/metrics" \
      "${accept_perf_root}/metrics-before.prom" \
      "${accept_perf_root}/metrics-before.exit-status.txt"
    run_evalscope \
      perf256x64 \
      "${accept_perf_root}" \
      "${accept_perf_root}/evalscope.stdout.log" \
      "${accept_perf_root}/evalscope.stderr.log" \
      "${accept_perf_root}/exit-status.txt"
    capture_url \
      "${accept_base_url}/metrics" \
      "${accept_perf_root}/metrics-after.prom" \
      "${accept_perf_root}/metrics-after.exit-status.txt"
  done

  accept_quality_root="${accept_output_root}/quality"
  mkdir -p "${accept_quality_root}"
  run_evalscope \
    arc20 \
    "${accept_quality_root}" \
    "${accept_quality_root}/arc.stdout.log" \
    "${accept_quality_root}/arc.stderr.log" \
    "${accept_quality_root}/arc.exit-status.txt"
  run_evalscope \
    ceval-network \
    "${accept_quality_root}" \
    "${accept_quality_root}/ceval.stdout.log" \
    "${accept_quality_root}/ceval.stderr.log" \
    "${accept_quality_root}/ceval.exit-status.txt"
fi

run_analyzer analyze \
  --run-root "${accept_output_root}" \
  --thresholds "${accept_thresholds}" \
  --golden "${accept_golden}"
