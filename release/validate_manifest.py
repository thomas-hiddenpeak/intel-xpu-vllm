#!/usr/bin/env python3
"""Validate release-manifest semantics without third-party dependencies."""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any


HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
VERSION_RE = re.compile(r"^v\d+\.\d+\.\d+(?:-rc\.\d+)?$")


def load_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot load JSON object from {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{path} is not a JSON object")
    return value


def valid_relative_path(value: Any) -> bool:
    if not isinstance(value, str) or not value or value.startswith("/"):
        return False
    parts = PurePosixPath(value).parts
    return ".." not in parts and "." not in parts


def validate_file_record(value: Any, label: str, errors: list[str]) -> None:
    if not isinstance(value, dict):
        errors.append(f"{label} must be an object")
        return
    if set(value) != {"path", "sha256", "bytes"}:
        errors.append(f"{label} has unexpected or missing keys")
    if not valid_relative_path(value.get("path")):
        errors.append(f"{label}.path is not a safe repository-relative path")
    if not isinstance(value.get("sha256"), str) or not HEX64_RE.fullmatch(
        value["sha256"]
    ):
        errors.append(f"{label}.sha256 is invalid")
    if not isinstance(value.get("bytes"), int) or value["bytes"] < 1:
        errors.append(f"{label}.bytes must be a positive integer")


def validate(value: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    required_top = {
        "schema_version",
        "release",
        "image",
        "components",
        "artifacts",
        "acceptance",
        "supply_chain",
        "known_limitations",
    }
    if set(value) != required_top:
        errors.append("top-level keys do not match schema version 1")
    if value.get("schema_version") != 1:
        errors.append("schema_version must be 1")

    release = value.get("release")
    if not isinstance(release, dict):
        errors.append("release must be an object")
        release = {}
    if set(release) != {
        "version",
        "created_at",
        "repository",
        "commit",
        "workflow_run_url",
    }:
        errors.append("release keys are invalid")
    version = release.get("version")
    if not isinstance(version, str) or not VERSION_RE.fullmatch(version):
        errors.append("release.version is invalid")
    try:
        datetime.fromisoformat(str(release.get("created_at", "")).replace("Z", "+00:00"))
    except ValueError:
        errors.append("release.created_at is not ISO-8601")
    if not re.fullmatch(r"https://github\.com/[^/]+/[^/]+", str(release.get("repository", ""))):
        errors.append("release.repository is invalid")
    if not re.fullmatch(r"[0-9a-f]{40}", str(release.get("commit", ""))):
        errors.append("release.commit is invalid")
    if not re.fullmatch(
        r"https://github\.com/.+/actions/runs/\d+",
        str(release.get("workflow_run_url", "")),
    ):
        errors.append("release.workflow_run_url is invalid")

    image = value.get("image")
    if not isinstance(image, dict):
        errors.append("image must be an object")
        image = {}
    if set(image) != {
        "repository",
        "tag",
        "digest",
        "platforms",
        "base",
        "build_definition",
        "patches",
    }:
        errors.append("image keys are invalid")
    if not re.fullmatch(
        r"ghcr\.io/[a-z0-9._-]+/[a-z0-9._-]+",
        str(image.get("repository", "")),
    ):
        errors.append("image.repository is invalid")
    if image.get("tag") != version:
        errors.append("image.tag must match release.version")
    if not isinstance(image.get("digest"), str) or not DIGEST_RE.fullmatch(
        image["digest"]
    ):
        errors.append("image.digest is invalid")
    if image.get("platforms") != ["linux/amd64"]:
        errors.append("image.platforms must currently be exactly ['linux/amd64']")
    base = image.get("base")
    if not isinstance(base, dict) or set(base) != {
        "reference",
        "digest",
        "pin_status",
    }:
        errors.append("image.base is invalid")
    else:
        pinned = base.get("pin_status") == "pinned"
        digest = base.get("digest")
        if base.get("pin_status") not in {"pinned", "unpinned"}:
            errors.append("image.base.pin_status is invalid")
        if pinned != (isinstance(digest, str) and bool(DIGEST_RE.fullmatch(digest))):
            errors.append("image.base digest and pin_status disagree")
        if not isinstance(base.get("reference"), str) or not base["reference"]:
            errors.append("image.base.reference is empty")
    validate_file_record(image.get("build_definition"), "image.build_definition", errors)
    patches = image.get("patches")
    if not isinstance(patches, list) or not patches:
        errors.append("image.patches must be a non-empty array")
    else:
        for index, record in enumerate(patches):
            validate_file_record(record, f"image.patches[{index}]", errors)
        patch_paths = [record.get("path") for record in patches if isinstance(record, dict)]
        if len(patch_paths) != len(set(patch_paths)):
            errors.append("image.patches contains duplicate paths")

    components = value.get("components")
    if not isinstance(components, dict) or not components:
        errors.append("components must be a non-empty object")
    elif any(
        not re.fullmatch(r"[a-z0-9_]+", str(key))
        or not isinstance(component, str)
        or not component
        for key, component in components.items()
    ):
        errors.append("components contains an invalid key or version")

    artifacts = value.get("artifacts")
    if not isinstance(artifacts, dict) or set(artifacts) != {
        "profile",
        "model_lock",
        "component_lock",
    }:
        errors.append("artifacts keys are invalid")
    else:
        for name, record in artifacts.items():
            validate_file_record(record, f"artifacts.{name}", errors)

    acceptance = value.get("acceptance")
    if not isinstance(acceptance, dict) or set(acceptance) != {
        "status",
        "execution",
        "attestation",
        "evidence",
        "note",
    }:
        errors.append("acceptance keys are invalid")
    else:
        if acceptance.get("status") not in {
            "not-run",
            "approval-required",
            "approved-outside-workflow",
        }:
            errors.append("acceptance.status is invalid")
        if acceptance.get("execution") != "external-intel-xpu":
            errors.append("acceptance.execution is invalid")
        attestation = acceptance.get("attestation")
        if acceptance.get("status") == "approved-outside-workflow":
            validate_file_record(attestation, "acceptance.attestation", errors)
        elif attestation is not None:
            errors.append(
                "acceptance.attestation must be null unless acceptance is approved"
            )
        if not isinstance(acceptance.get("note"), str) or not acceptance["note"]:
            errors.append("acceptance.note is empty")
        evidence = acceptance.get("evidence")
        if not isinstance(evidence, list):
            errors.append("acceptance.evidence must be an array")
        else:
            for index, record in enumerate(evidence):
                validate_file_record(record, f"acceptance.evidence[{index}]", errors)

    if value.get("supply_chain") != {
        "sbom": "oci-attestation",
        "provenance": "github-build-provenance",
        "signature": "sigstore-keyless",
    }:
        errors.append("supply_chain contract is invalid")
    limitations = value.get("known_limitations")
    if (
        not isinstance(limitations, list)
        or not limitations
        or any(not isinstance(item, str) or not item for item in limitations)
        or len(limitations) != len(set(limitations))
    ):
        errors.append("known_limitations must contain unique non-empty strings")
    return errors


def validate_schema_file(path: Path) -> list[str]:
    try:
        schema = load_object(path)
    except ValueError as exc:
        return [str(exc)]
    errors: list[str] = []
    if schema.get("$schema") != "https://json-schema.org/draft/2020-12/schema":
        errors.append("schema must use JSON Schema draft 2020-12")
    if schema.get("type") != "object" or schema.get("additionalProperties") is not False:
        errors.append("schema root must be a strict object")
    if "$defs" not in schema or "fileRecord" not in schema.get("$defs", {}):
        errors.append("schema is missing the fileRecord definition")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, nargs="?")
    parser.add_argument("--schema", type=Path, default=Path("release/manifest.schema.json"))
    args = parser.parse_args()

    errors = validate_schema_file(args.schema)
    if args.manifest is not None:
        try:
            errors.extend(validate(load_object(args.manifest)))
        except ValueError as exc:
            errors.append(str(exc))
    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print("release manifest validation: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
