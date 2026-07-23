#!/usr/bin/env python3
"""Generate a digest-bound proof of an external Intel XPU acceptance run."""

from __future__ import annotations

import argparse
from pathlib import Path

from acceptance_attestation import (
    AttestationError,
    atomic_write_json,
    build_attestation,
)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--root", default=".", help="repository/evidence trust root")
    result.add_argument(
        "--acceptance-summary",
        required=True,
        help="PASS acceptance-summary.json below --root",
    )
    result.add_argument(
        "--result-manifest",
        required=True,
        help="verified result-manifest.sha256 below --root",
    )
    result.add_argument(
        "--image",
        "--image-repository",
        dest="image_repository",
        required=True,
        help="lowercase OCI repository without a tag or digest",
    )
    result.add_argument(
        "--digest",
        "--image-digest",
        dest="image_digest",
        required=True,
        help="immutable image digest (sha256:...)",
    )
    result.add_argument(
        "--commit",
        "--source-commit",
        dest="source_commit",
        required=True,
        help="full lowercase 40-character Git commit",
    )
    result.add_argument(
        "--profile",
        default="profiles/qwen35-w4g32-mtp2.env",
        help="validated profile below --root",
    )
    result.add_argument(
        "--model-lock",
        default="model/model.lock.json",
        help="validated model lock below --root",
    )
    result.add_argument(
        "--created-at",
        help="optional reproducible ISO-8601 UTC timestamp ending in Z",
    )
    result.add_argument("--output", type=Path, required=True)
    return result


def main() -> int:
    args = parser().parse_args()
    try:
        attestation = build_attestation(
            root=args.root,
            acceptance_summary=args.acceptance_summary,
            result_manifest=args.result_manifest,
            image_repository=args.image_repository,
            image_digest=args.image_digest,
            source_commit=args.source_commit,
            profile=args.profile,
            model_lock=args.model_lock,
            created_at=args.created_at,
        )
        atomic_write_json(args.output, attestation)
    except AttestationError as exc:
        parser().error(str(exc))
    print(
        f"acceptance attestation: PASS "
        f"({attestation['acceptance']['verified_result_count']} verified results)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
