#!/usr/bin/env python3
"""Build and verify a digest-bound external Intel XPU acceptance attestation."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import tempfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any


SCHEMA_VERSION = 1
KIND = "intel_xpu_vllm_external_xpu_acceptance_attestation"
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
IMAGE_RE = re.compile(
    r"^[a-z0-9]+(?:[._-][a-z0-9]+)*(?::[0-9]+)?"
    r"(?:/[a-z0-9]+(?:[._-][a-z0-9]+)*)+$"
)
MANIFEST_LINE_RE = re.compile(r"^([0-9a-f]{64}) [ *](.+)$")


class AttestationError(RuntimeError):
    """Raised when evidence or attestation data is unsafe or inconsistent."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_root(value: str | Path) -> Path:
    try:
        root = Path(value).resolve(strict=True)
    except OSError as exc:
        raise AttestationError(f"root does not exist: {value}") from exc
    if not root.is_dir():
        raise AttestationError(f"root is not a directory: {value}")
    return root


def canonical_relative(value: str) -> str:
    if not isinstance(value, str) or not value or "\\" in value:
        raise AttestationError(f"path is not a portable relative path: {value!r}")
    pure = PurePosixPath(value)
    parts = value.split("/")
    if pure.is_absolute() or any(part in {"", ".", ".."} for part in parts):
        raise AttestationError(f"path is not a safe relative path: {value!r}")
    canonical = pure.as_posix()
    if canonical != value:
        raise AttestationError(f"path is not canonical: {value!r}")
    return canonical


def input_relative(root: Path, value: str | Path) -> str:
    path = Path(value)
    if path.is_absolute():
        try:
            relative = path.relative_to(root)
        except ValueError as exc:
            raise AttestationError(f"input is outside root: {value}") from exc
        return canonical_relative(relative.as_posix())
    return canonical_relative(path.as_posix())


def secure_regular_file(root: Path, relative: str) -> Path:
    relative = canonical_relative(relative)
    current = root
    parts = relative.split("/")
    for index, part in enumerate(parts):
        current = current / part
        try:
            metadata = current.lstat()
        except OSError as exc:
            raise AttestationError(f"referenced file is missing: {relative}") from exc
        if stat.S_ISLNK(metadata.st_mode):
            raise AttestationError(f"referenced path contains a symlink: {relative}")
        if index < len(parts) - 1 and not stat.S_ISDIR(metadata.st_mode):
            raise AttestationError(f"referenced parent is not a directory: {relative}")
    if not stat.S_ISREG(metadata.st_mode):
        raise AttestationError(f"referenced path is not a regular file: {relative}")
    try:
        current.resolve(strict=True).relative_to(root)
    except (OSError, ValueError) as exc:
        raise AttestationError(f"referenced file is outside root: {relative}") from exc
    return current


def file_record(
    root: Path, relative: str, *, allow_empty: bool = False
) -> dict[str, Any]:
    path = secure_regular_file(root, relative)
    size = path.stat().st_size
    if size < 1 and not allow_empty:
        raise AttestationError(f"referenced file is empty: {relative}")
    return {
        "path": relative,
        "sha256": sha256_file(path),
        "bytes": size,
    }


def load_json_object(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise AttestationError(f"cannot load {label} JSON from {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise AttestationError(f"{label} must be a JSON object")
    return value


def is_pass(value: Any) -> bool:
    return isinstance(value, str) and value.upper() == "PASS"


def validate_image_inputs(image: str, digest: str, commit: str) -> None:
    if not IMAGE_RE.fullmatch(image):
        raise AttestationError(
            "image repository must be a lowercase OCI repository without tag or digest"
        )
    if not DIGEST_RE.fullmatch(digest):
        raise AttestationError(
            "image digest must be sha256 followed by 64 lowercase hex"
        )
    if not COMMIT_RE.fullmatch(commit):
        raise AttestationError("commit must be a full lowercase 40-character Git SHA")


def normalize_created_at(value: str | None) -> str:
    if value is None:
        return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    if (
        not isinstance(value, str)
        or "T" not in value
        or not value.endswith("Z")
    ):
        raise AttestationError(
            "created_at must be an ISO-8601 UTC timestamp ending in Z"
        )
    try:
        parsed = datetime.fromisoformat(value.removesuffix("Z") + "+00:00")
    except ValueError as exc:
        raise AttestationError("created_at is not a valid ISO-8601 timestamp") from exc
    if parsed.utcoffset() != timezone.utc.utcoffset(parsed):
        raise AttestationError("created_at must use UTC")
    return value


def bundle_relative(root: Path, bundle_dir: Path, value: str) -> str:
    entry = canonical_relative(value)
    try:
        bundle_prefix = bundle_dir.relative_to(root).as_posix()
    except ValueError as exc:
        raise AttestationError("result manifest directory is outside root") from exc
    combined = f"{bundle_prefix}/{entry}" if bundle_prefix != "." else entry
    combined = canonical_relative(combined)
    path = secure_regular_file(root, combined)
    try:
        path.resolve(strict=True).relative_to(bundle_dir)
    except (OSError, ValueError) as exc:
        raise AttestationError(
            f"result path escapes its evidence bundle: {entry}"
        ) from exc
    return combined


def parse_result_manifest(
    root: Path,
    manifest_relative: str,
) -> list[dict[str, Any]]:
    manifest = secure_regular_file(root, manifest_relative)
    try:
        lines = manifest.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        raise AttestationError(f"cannot read result manifest: {exc}") from exc
    if not lines:
        raise AttestationError("result manifest must contain at least one result")

    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for line_number, line in enumerate(lines, start=1):
        match = MANIFEST_LINE_RE.fullmatch(line)
        if match is None:
            raise AttestationError(
                f"invalid sha256sum line {line_number} in result manifest"
            )
        expected_hash, entry = match.groups()
        relative = bundle_relative(root, manifest.parent, entry)
        if relative in seen:
            raise AttestationError(f"duplicate result manifest path: {entry}")
        seen.add(relative)
        record = file_record(root, relative, allow_empty=True)
        if record["sha256"] != expected_hash:
            raise AttestationError(f"result hash mismatch: {entry}")
        records.append(record)

    paths = [record["path"] for record in records]
    if paths != sorted(paths):
        raise AttestationError("result manifest entries must be sorted by path")
    return records


def verify_summary_binding(
    summary: dict[str, Any],
    root: Path,
    summary_relative: str,
    manifest_relative: str,
    manifest_record: dict[str, Any],
    result_count: int,
) -> None:
    if not is_pass(summary.get("status")):
        raise AttestationError("acceptance summary status is not PASS")
    evidence = summary.get("evidence_manifest")
    if not isinstance(evidence, dict):
        raise AttestationError("acceptance summary has no evidence_manifest object")
    required = {"path", "entries", "sha256"}
    if not required.issubset(evidence):
        raise AttestationError("acceptance summary evidence_manifest is incomplete")

    summary_path = secure_regular_file(root, summary_relative)
    bound_manifest = bundle_relative(root, summary_path.parent, evidence["path"])
    if bound_manifest != manifest_relative:
        raise AttestationError("acceptance summary binds a different result manifest")
    if evidence["sha256"] != manifest_record["sha256"]:
        raise AttestationError("acceptance summary result-manifest hash mismatch")
    if type(evidence["entries"]) is not int or evidence["entries"] != result_count:
        raise AttestationError(
            "acceptance summary result-manifest entry count mismatch"
        )


def build_attestation(
    *,
    root: str | Path,
    acceptance_summary: str | Path,
    result_manifest: str | Path,
    image_repository: str,
    image_digest: str,
    source_commit: str,
    profile: str | Path,
    model_lock: str | Path,
    created_at: str | None = None,
) -> dict[str, Any]:
    root_path = resolve_root(root)
    validate_image_inputs(image_repository, image_digest, source_commit)
    summary_relative = input_relative(root_path, acceptance_summary)
    manifest_relative = input_relative(root_path, result_manifest)
    profile_relative = input_relative(root_path, profile)
    model_lock_relative = input_relative(root_path, model_lock)

    summary_record = file_record(root_path, summary_relative)
    manifest_record = file_record(root_path, manifest_relative)
    profile_record = file_record(root_path, profile_relative)
    model_lock_record = file_record(root_path, model_lock_relative)
    summary = load_json_object(
        secure_regular_file(root_path, summary_relative), "acceptance summary"
    )
    results = parse_result_manifest(root_path, manifest_relative)
    verify_summary_binding(
        summary,
        root_path,
        summary_relative,
        manifest_relative,
        manifest_record,
        len(results),
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "kind": KIND,
        "created_at": normalize_created_at(created_at),
        "subject": {
            "image_repository": image_repository,
            "image_digest": image_digest,
            "source_commit": source_commit,
        },
        "configuration": {
            "profile": profile_record,
            "model_lock": model_lock_record,
        },
        "acceptance": {
            "status": "PASS",
            "summary": summary_record,
            "result_manifest": manifest_record,
            "verified_result_count": len(results),
            "verified_result_bytes": sum(record["bytes"] for record in results),
            "results": results,
        },
    }


def validate_file_record(
    value: Any, label: str, *, allow_empty: bool = False
) -> None:
    if not isinstance(value, dict) or set(value) != {"path", "sha256", "bytes"}:
        raise AttestationError(f"{label} must be a strict file record")
    canonical_relative(value.get("path"))
    if not isinstance(value.get("sha256"), str) or not HEX64_RE.fullmatch(
        value["sha256"]
    ):
        raise AttestationError(f"{label}.sha256 is invalid")
    minimum = 0 if allow_empty else 1
    if type(value.get("bytes")) is not int or value["bytes"] < minimum:
        description = "non-negative" if allow_empty else "positive"
        raise AttestationError(f"{label}.bytes must be a {description} integer")


def validate_structure(value: dict[str, Any]) -> None:
    required_top = {
        "schema_version",
        "kind",
        "created_at",
        "subject",
        "configuration",
        "acceptance",
    }
    if set(value) != required_top:
        raise AttestationError(
            "attestation top-level keys do not match schema version 1"
        )
    if value.get("schema_version") != SCHEMA_VERSION or value.get("kind") != KIND:
        raise AttestationError("attestation schema_version or kind is invalid")
    normalize_created_at(value.get("created_at"))

    subject = value.get("subject")
    if not isinstance(subject, dict) or set(subject) != {
        "image_repository",
        "image_digest",
        "source_commit",
    }:
        raise AttestationError("subject must contain only image and source identity")
    validate_image_inputs(
        subject["image_repository"],
        subject["image_digest"],
        subject["source_commit"],
    )

    configuration = value.get("configuration")
    if not isinstance(configuration, dict) or set(configuration) != {
        "profile",
        "model_lock",
    }:
        raise AttestationError("configuration keys are invalid")
    validate_file_record(configuration["profile"], "configuration.profile")
    validate_file_record(configuration["model_lock"], "configuration.model_lock")

    acceptance = value.get("acceptance")
    if not isinstance(acceptance, dict) or set(acceptance) != {
        "status",
        "summary",
        "result_manifest",
        "verified_result_count",
        "verified_result_bytes",
        "results",
    }:
        raise AttestationError("acceptance keys are invalid")
    if acceptance.get("status") != "PASS":
        raise AttestationError("attestation acceptance status is not PASS")
    validate_file_record(acceptance["summary"], "acceptance.summary")
    validate_file_record(
        acceptance["result_manifest"], "acceptance.result_manifest"
    )
    results = acceptance.get("results")
    if not isinstance(results, list) or not results:
        raise AttestationError("acceptance.results must be a non-empty array")
    for index, record in enumerate(results):
        validate_file_record(
            record, f"acceptance.results[{index}]", allow_empty=True
        )
    paths = [record["path"] for record in results]
    if paths != sorted(paths) or len(paths) != len(set(paths)):
        raise AttestationError("acceptance.results paths must be sorted and unique")
    if (
        type(acceptance.get("verified_result_count")) is not int
        or acceptance["verified_result_count"] != len(results)
    ):
        raise AttestationError("verified_result_count does not match results")
    expected_bytes = sum(record["bytes"] for record in results)
    if (
        type(acceptance.get("verified_result_bytes")) is not int
        or acceptance["verified_result_bytes"] != expected_bytes
    ):
        raise AttestationError("verified_result_bytes does not match results")


def validate_attestation_identity(
    value: dict[str, Any],
    *,
    root: str | Path,
    expected_image: str,
    expected_digest: str,
    expected_commit: str,
    expected_profile: str | Path,
    expected_model_lock: str | Path,
) -> None:
    validate_structure(value)
    root_path = resolve_root(root)
    validate_image_inputs(expected_image, expected_digest, expected_commit)
    subject = value["subject"]
    expected_subject = {
        "image_repository": expected_image,
        "image_digest": expected_digest,
        "source_commit": expected_commit,
    }
    if subject != expected_subject:
        raise AttestationError("attestation subject does not match expected identity")

    expected_profile_relative = input_relative(root_path, expected_profile)
    expected_model_relative = input_relative(root_path, expected_model_lock)
    configuration = value["configuration"]
    if configuration["profile"]["path"] != expected_profile_relative:
        raise AttestationError(
            "attestation profile path does not match expected profile"
        )
    if configuration["model_lock"]["path"] != expected_model_relative:
        raise AttestationError(
            "attestation model-lock path does not match expected lock"
        )

    for record in (configuration["profile"], configuration["model_lock"]):
        actual = file_record(root_path, record["path"])
        if actual != record:
            raise AttestationError(f"file record mismatch: {record['path']}")


def validate_attestation(
    value: dict[str, Any],
    *,
    root: str | Path,
    expected_image: str,
    expected_digest: str,
    expected_commit: str,
    expected_profile: str | Path,
    expected_model_lock: str | Path,
) -> None:
    validate_attestation_identity(
        value,
        root=root,
        expected_image=expected_image,
        expected_digest=expected_digest,
        expected_commit=expected_commit,
        expected_profile=expected_profile,
        expected_model_lock=expected_model_lock,
    )
    root_path = resolve_root(root)

    acceptance = value["acceptance"]
    nonempty_records = [
        acceptance["summary"],
        acceptance["result_manifest"],
    ]
    for record in nonempty_records:
        actual = file_record(root_path, record["path"])
        if actual != record:
            raise AttestationError(f"file record mismatch: {record['path']}")
    for record in acceptance["results"]:
        actual = file_record(root_path, record["path"], allow_empty=True)
        if actual != record:
            raise AttestationError(f"file record mismatch: {record['path']}")

    summary_relative = acceptance["summary"]["path"]
    manifest_relative = acceptance["result_manifest"]["path"]
    summary = load_json_object(
        secure_regular_file(root_path, summary_relative), "acceptance summary"
    )
    manifest_results = parse_result_manifest(root_path, manifest_relative)
    if manifest_results != acceptance["results"]:
        raise AttestationError("result manifest does not match attested result records")
    verify_summary_binding(
        summary,
        root_path,
        summary_relative,
        manifest_relative,
        acceptance["result_manifest"],
        len(manifest_results),
    )


def load_attestation(path: str | Path) -> dict[str, Any]:
    candidate = Path(path)
    try:
        metadata = candidate.lstat()
    except OSError as exc:
        raise AttestationError(f"attestation file is missing: {path}") from exc
    if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISREG(metadata.st_mode):
        raise AttestationError("attestation must be a regular file, not a symlink")
    return load_json_object(candidate, "attestation")


def atomic_write_json(path: str | Path, value: dict[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink():
        raise AttestationError("refusing to overwrite a symlink output")
    payload = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    descriptor, temporary_name = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
