#!/usr/bin/env python3
"""Generate the immutable metadata attached to a tagged GHCR release."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from acceptance_attestation import (
        AttestationError,
        load_attestation,
        validate_attestation_identity,
    )
except ModuleNotFoundError:  # Imported as release.generate_manifest in tests.
    from release.acceptance_attestation import (
        AttestationError,
        load_attestation,
        validate_attestation_identity,
    )


VERSION_RE = re.compile(r"^v\d+\.\d+\.\d+(?:-rc\.\d+)?$")
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
IMAGE_RE = re.compile(r"^ghcr\.io/[a-z0-9._-]+/[a-z0-9._-]+$")
WORKFLOW_URL_RE = re.compile(r"^https://github\.com/.+/actions/runs/\d+$")


class ManifestError(RuntimeError):
    """Raised when release inputs are incomplete or unsafe."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def relative_file_record(root: Path, value: str | Path) -> dict[str, Any]:
    candidate = root / value
    if candidate.is_symlink():
        raise ManifestError(f"release inputs must not be symlinks: {value}")
    try:
        resolved = candidate.resolve(strict=True)
        relative = resolved.relative_to(root)
    except (FileNotFoundError, ValueError) as exc:
        raise ManifestError(f"release input is missing or outside the repository: {value}") from exc
    if not resolved.is_file():
        raise ManifestError(f"release input is not a regular file: {value}")
    size = resolved.stat().st_size
    if size < 1:
        raise ManifestError(f"release input is empty: {value}")
    return {
        "path": relative.as_posix(),
        "sha256": sha256(resolved),
        "bytes": size,
    }


def load_components(path: Path) -> dict[str, str]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ManifestError(f"invalid component lock {path}: {exc}") from exc
    if not isinstance(value, dict) or not value:
        raise ManifestError("component lock must be a non-empty JSON object")
    if any(
        not isinstance(key, str)
        or not re.fullmatch(r"[a-z0-9_]+", key)
        or not isinstance(version, str)
        or not version
        for key, version in value.items()
    ):
        raise ManifestError("component lock keys and versions are invalid")
    return dict(sorted(value.items()))


def docker_base_image(dockerfile: Path) -> tuple[str, str | None]:
    try:
        lines = dockerfile.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ManifestError(f"cannot read {dockerfile}: {exc}") from exc

    args: dict[str, str] = {}
    from_value: str | None = None
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        arg_match = re.match(r"ARG\s+([A-Za-z_][A-Za-z0-9_]*)=(\S+)$", line, re.I)
        if arg_match:
            args[arg_match.group(1)] = arg_match.group(2)
            continue
        from_match = re.match(r"FROM\s+(?:--platform=\S+\s+)?(\S+)", line, re.I)
        if from_match:
            from_value = from_match.group(1)
            break
    if from_value is None:
        raise ManifestError(f"no FROM instruction found in {dockerfile}")

    variable_match = re.fullmatch(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", from_value)
    if variable_match:
        variable = variable_match.group(1)
        if variable not in args:
            raise ManifestError(f"FROM references ARG {variable} without a default")
        from_value = args[variable]

    if "@" not in from_value:
        return from_value, None
    reference, digest = from_value.rsplit("@", 1)
    if not DIGEST_RE.fullmatch(digest):
        raise ManifestError(f"base image has an invalid digest: {from_value}")
    return reference, digest


def build_manifest(args: argparse.Namespace) -> dict[str, Any]:
    root = Path(args.root).resolve(strict=True)
    if not VERSION_RE.fullmatch(args.version):
        raise ManifestError(f"unsupported release version: {args.version}")
    if not COMMIT_RE.fullmatch(args.commit):
        raise ManifestError("commit must be a full lowercase 40-character Git SHA")
    if not DIGEST_RE.fullmatch(args.digest):
        raise ManifestError("image digest must be sha256 followed by 64 lowercase hex digits")
    if not IMAGE_RE.fullmatch(args.image):
        raise ManifestError("image must be a lowercase ghcr.io/owner/repository reference")
    if not WORKFLOW_URL_RE.fullmatch(args.workflow_run_url):
        raise ManifestError("workflow run URL is invalid")

    dockerfile_record = relative_file_record(root, args.dockerfile)
    base_reference, base_digest = docker_base_image(root / args.dockerfile)
    if args.require_pinned_base and base_digest is None:
        raise ManifestError(
            "the release Dockerfile base image is tag-only; pin it with @sha256 before publishing"
        )

    patch_records = [
        relative_file_record(root, path)
        for path in sorted((root / "docker" / "patches").glob("*.patch"))
    ]
    if not patch_records:
        raise ManifestError("no production patches found under docker/patches")

    evidence_records = [relative_file_record(root, path) for path in args.evidence]
    if args.acceptance_status == "approved-outside-workflow":
        if not args.acceptance_attestation:
            raise ManifestError(
                "approved acceptance requires --acceptance-attestation"
            )
        acceptance_attestation = relative_file_record(
            root, args.acceptance_attestation
        )
        try:
            attestation = load_attestation(root / args.acceptance_attestation)
            validate_attestation_identity(
                attestation,
                root=root,
                expected_image=args.image,
                expected_digest=args.digest,
                expected_commit=args.commit,
                expected_profile=args.profile,
                expected_model_lock=args.model_lock,
            )
        except AttestationError as exc:
            raise ManifestError(
                f"acceptance attestation does not match release identity: {exc}"
            ) from exc
    else:
        if args.acceptance_attestation:
            raise ManifestError(
                "an acceptance attestation is valid only for approved acceptance"
            )
        acceptance_attestation = None
    component_path = root / args.component_lock
    components = load_components(component_path)

    created_at = args.created_at or datetime.now(timezone.utc).isoformat().replace(
        "+00:00", "Z"
    )
    note = (
        "GitHub-hosted jobs do not exercise Intel XPU hardware. The attached "
        "digest-bound attestation records external verification, and approval of "
        "the protected ghcr-release environment records its human review."
    )
    return {
        "schema_version": 1,
        "release": {
            "version": args.version,
            "created_at": created_at,
            "repository": args.repository.rstrip("/"),
            "commit": args.commit,
            "workflow_run_url": args.workflow_run_url,
        },
        "image": {
            "repository": args.image,
            "tag": args.version,
            "digest": args.digest,
            "platforms": ["linux/amd64"],
            "base": {
                "reference": base_reference,
                "digest": base_digest,
                "pin_status": "pinned" if base_digest else "unpinned",
            },
            "build_definition": dockerfile_record,
            "patches": patch_records,
        },
        "components": components,
        "artifacts": {
            "profile": relative_file_record(root, args.profile),
            "model_lock": relative_file_record(root, args.model_lock),
            "component_lock": relative_file_record(root, args.component_lock),
        },
        "acceptance": {
            "status": args.acceptance_status,
            "execution": "external-intel-xpu",
            "attestation": acceptance_attestation,
            "evidence": evidence_records,
            "note": note,
        },
        "supply_chain": {
            "sbom": "oci-attestation",
            "provenance": "github-build-provenance",
            "signature": "sigstore-keyless",
        },
        "known_limitations": [
            "The validated deployment target is linux/amd64 with an Intel Lunar Lake XPU.",
            "The container does not package the host kernel, Intel graphics driver, firmware, power policy, or model weights.",
            "The incumbent performance contract is limited to MTP=2, max model length 512, max sequences 1, and the documented workload.",
            "Model redistribution and model licenses are independent from the container image license.",
        ],
    }


def atomic_json_write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--root", default=".")
    result.add_argument("--version", required=True)
    result.add_argument("--repository", required=True)
    result.add_argument("--commit", required=True)
    result.add_argument("--workflow-run-url", required=True)
    result.add_argument("--image", required=True)
    result.add_argument("--digest", required=True)
    result.add_argument("--dockerfile", default="docker/Dockerfile")
    result.add_argument("--profile", default="profiles/qwen35-w4g32-mtp2.env")
    result.add_argument("--model-lock", default="model/model.lock.json")
    result.add_argument("--component-lock", default="release/components.json")
    result.add_argument("--evidence", action="append", default=[])
    result.add_argument(
        "--acceptance-status",
        choices=("not-run", "approval-required", "approved-outside-workflow"),
        default="not-run",
    )
    result.add_argument(
        "--acceptance-attestation",
        help="digest-bound external XPU acceptance attestation below --root",
    )
    result.add_argument("--created-at")
    result.add_argument("--require-pinned-base", action="store_true")
    result.add_argument("--output", type=Path, required=True)
    return result


def main() -> int:
    args = parser().parse_args()
    try:
        manifest = build_manifest(args)
        atomic_json_write(args.output, manifest)
    except ManifestError as exc:
        print(f"release manifest error: {exc}", file=os.sys.stderr)
        return 1
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
