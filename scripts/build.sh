#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib.sh
source "${SCRIPT_DIR}/lib.sh"
load_env
select_docker

version="${RELEASE_VERSION:-$(<"${ROOT_DIR}/VERSION")}"
vcs_ref="${VCS_REF:-$(git -C "${ROOT_DIR}" rev-parse --short=12 HEAD 2>/dev/null || echo local)}"
source_url="${SOURCE_URL:-local}"

build_args=(
  build
  --file "${ROOT_DIR}/docker/Dockerfile"
  --build-arg "BASE_IMAGE=${BASE_IMAGE}"
  --build-arg "VERSION=${version}"
  --build-arg "VCS_REF=${vcs_ref}"
  --build-arg "SOURCE_URL=${source_url}"
  --tag "${VLLM_IMAGE}"
)

build_args+=("${ROOT_DIR}")
"${DOCKER[@]}" "${build_args[@]}"

"${DOCKER[@]}" image inspect "${VLLM_IMAGE}" \
  --format 'Built {{index .RepoTags 0}}\nImage ID: {{.Id}}\nPlatform: {{.Os}}/{{.Architecture}}'
