#!/usr/bin/env python3
"""Generate or verify a portable model-directory integrity manifest."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any


SCHEMA_VERSION = 1
HASH_RE = re.compile(r"^[0-9a-f]{64}$")
READ_SIZE = 8 * 1024 * 1024


class ManifestError(RuntimeError):
    """Raised when a manifest or model tree violates the contract."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(READ_SIZE), b""):
                digest.update(block)
    except OSError as exc:
        raise ManifestError(f"cannot read {path}: {exc}") from exc
    return digest.hexdigest()


def _relative_path(raw: Any) -> str:
    if not isinstance(raw, str) or not raw or "\\" in raw:
        raise ManifestError(f"invalid manifest path: {raw!r}")
    value = PurePosixPath(raw)
    if value.is_absolute() or any(part in {"", ".", ".."} for part in value.parts):
        raise ManifestError(f"manifest path must be normalized and relative: {raw!r}")
    if value.as_posix() != raw:
        raise ManifestError(f"manifest path is not normalized: {raw!r}")
    return raw


def _walk_files(root: Path) -> list[tuple[str, Path]]:
    try:
        if not root.is_dir():
            raise ManifestError(f"model directory does not exist: {root}")
        candidates = sorted(root.rglob("*"), key=lambda p: p.relative_to(root).as_posix())
    except OSError as exc:
        raise ManifestError(f"cannot enumerate model directory {root}: {exc}") from exc

    files: list[tuple[str, Path]] = []
    for path in candidates:
        relative = path.relative_to(root).as_posix()
        try:
            if path.is_symlink():
                raise ManifestError(f"symbolic links are not allowed in a locked model: {relative}")
            if path.is_dir():
                continue
            if not path.is_file():
                raise ManifestError(f"unsupported filesystem entry: {relative}")
        except OSError as exc:
            raise ManifestError(f"cannot inspect {path}: {exc}") from exc
        files.append((_relative_path(relative), path))
    return files


def _manifest_entries(root: Path, size_only: bool) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for relative, path in _walk_files(root):
        try:
            size = path.stat().st_size
        except OSError as exc:
            raise ManifestError(f"cannot stat {path}: {exc}") from exc
        digest = None
        if not size_only:
            print(f"hashing {relative} ({size} bytes)", file=sys.stderr)
            digest = _sha256(path)
        entries.append({"path": relative, "size": size, "sha256": digest})
    return entries


def _write_json(path: Path, value: dict[str, Any], force: bool) -> None:
    if path.exists() and not force:
        raise ManifestError(f"output already exists (use --force): {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as handle:
            handle.write(data)
            temporary = Path(handle.name)
        os.replace(temporary, path)
    except OSError as exc:
        raise ManifestError(f"cannot write {path}: {exc}") from exc


def generate(args: argparse.Namespace) -> int:
    root = args.model_dir.resolve()
    output = args.output.resolve() if args.output != Path("-") else args.output
    if output != Path("-"):
        try:
            output.relative_to(root)
        except ValueError:
            pass
        else:
            raise ManifestError("manifest output must be outside the model directory")

    entries = _manifest_entries(root, args.size_only)
    complete = all(entry["sha256"] is not None for entry in entries)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "model_id": args.model_id or root.name,
        "artifact_kind": "model-checkpoint",
        "integrity": {
            "status": "complete" if complete else "incomplete-size-only",
            "file_count": len(entries),
            "total_bytes": sum(entry["size"] for entry in entries),
            "hash_algorithm": "sha256",
            "generated_at_utc": dt.datetime.now(dt.timezone.utc)
            .replace(microsecond=0)
            .isoformat(),
            "note": (
                "Every file has a SHA-256 digest."
                if complete
                else "SHA-256 values are intentionally absent; strict verification will fail."
            ),
        },
        "files": entries,
    }
    if output == Path("-"):
        json.dump(manifest, sys.stdout, ensure_ascii=False, indent=2)
        sys.stdout.write("\n")
    else:
        _write_json(output, manifest, args.force)
        print(f"wrote {output}")
    return 0


def _load_manifest(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ManifestError(f"cannot read valid JSON manifest {path}: {exc}") from exc
    if not isinstance(document, dict) or document.get("schema_version") != SCHEMA_VERSION:
        raise ManifestError(f"manifest schema_version must be {SCHEMA_VERSION}")
    raw_entries = document.get("files")
    if not isinstance(raw_entries, list):
        raise ManifestError("manifest files must be a list")

    entries: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, raw in enumerate(raw_entries):
        if not isinstance(raw, dict):
            raise ManifestError(f"files[{index}] must be an object")
        relative = _relative_path(raw.get("path"))
        if relative in seen:
            raise ManifestError(f"duplicate manifest path: {relative}")
        seen.add(relative)
        size = raw.get("size")
        digest = raw.get("sha256")
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            raise ManifestError(f"invalid size for {relative}: {size!r}")
        if digest is not None and (not isinstance(digest, str) or not HASH_RE.fullmatch(digest)):
            raise ManifestError(f"invalid sha256 for {relative}: {digest!r}")
        entries.append({"path": relative, "size": size, "sha256": digest})

    integrity = document.get("integrity")
    if isinstance(integrity, dict):
        declared_count = integrity.get("file_count")
        declared_bytes = integrity.get("total_bytes")
        if declared_count is not None and declared_count != len(entries):
            raise ManifestError("integrity.file_count does not match files")
        if declared_bytes is not None and declared_bytes != sum(e["size"] for e in entries):
            raise ManifestError("integrity.total_bytes does not match files")
    return document, entries


def verify(args: argparse.Namespace) -> int:
    root = args.model_dir.resolve()
    _, entries = _load_manifest(args.manifest.resolve())
    expected = {entry["path"] for entry in entries}
    try:
        actual = {relative for relative, _ in _walk_files(root)}
    except ManifestError:
        raise

    failures: list[str] = []
    warnings: list[str] = []
    for relative in sorted(expected - actual):
        failures.append(f"missing: {relative}")
    if not args.allow_extra:
        for relative in sorted(actual - expected):
            failures.append(f"unexpected: {relative}")

    checked_hashes = 0
    for entry in entries:
        relative = entry["path"]
        path = root / PurePosixPath(relative)
        if relative not in actual:
            continue
        try:
            size = path.stat().st_size
        except OSError as exc:
            failures.append(f"cannot stat {relative}: {exc}")
            continue
        if size != entry["size"]:
            failures.append(f"size mismatch: {relative}: expected {entry['size']}, got {size}")
            continue
        expected_hash = entry["sha256"]
        if expected_hash is None:
            warnings.append(f"unhashed entry: {relative}")
            continue
        print(f"hashing {relative} ({size} bytes)", file=sys.stderr)
        actual_hash = _sha256(path)
        checked_hashes += 1
        if actual_hash != expected_hash:
            failures.append(
                f"sha256 mismatch: {relative}: expected {expected_hash}, got {actual_hash}"
            )

    if warnings and not args.allow_incomplete:
        failures.append(
            f"manifest is incomplete: {len(warnings)} file(s) have no SHA-256; "
            "use --allow-incomplete only for a non-release size check"
        )
    for warning in warnings:
        print(f"WARNING {warning}", file=sys.stderr)
    for failure in failures:
        print(f"FAIL {failure}", file=sys.stderr)
    if failures:
        print(
            f"model verification: FAIL ({len(failures)} failure(s), "
            f"{checked_hashes}/{len(entries)} hashes checked)",
            file=sys.stderr,
        )
        return 1
    print(
        f"model verification: PASS ({len(entries)} files, "
        f"{sum(entry['size'] for entry in entries)} bytes, {checked_hashes} hashes)"
    )
    return 0


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)

    generate_parser = commands.add_parser("generate", help="create a model lock")
    generate_parser.add_argument("--model-dir", required=True, type=Path)
    generate_parser.add_argument("--output", required=True, type=Path)
    generate_parser.add_argument("--model-id", default="")
    generate_parser.add_argument(
        "--size-only",
        action="store_true",
        help="write an explicitly incomplete manifest without hashing files",
    )
    generate_parser.add_argument("--force", action="store_true")
    generate_parser.set_defaults(handler=generate)

    verify_parser = commands.add_parser("verify", help="verify a model against a lock")
    verify_parser.add_argument("--model-dir", required=True, type=Path)
    verify_parser.add_argument("--manifest", required=True, type=Path)
    verify_parser.add_argument("--allow-extra", action="store_true")
    verify_parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="accept size-only entries; never use this for a release gate",
    )
    verify_parser.set_defaults(handler=verify)
    return root


def main() -> int:
    args = parser().parse_args()
    try:
        return args.handler(args)
    except ManifestError as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
