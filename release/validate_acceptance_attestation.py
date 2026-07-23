#!/usr/bin/env python3
"""Verify an external XPU attestation against exact expected release identity."""

from __future__ import annotations

import argparse

from acceptance_attestation import (
    AttestationError,
    load_attestation,
    validate_attestation,
    validate_attestation_identity,
)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("attestation", help="attestation JSON to verify")
    result.add_argument("--root", default=".", help="repository/evidence trust root")
    result.add_argument(
        "--expected-image",
        required=True,
        help="exact lowercase OCI repository without tag or digest",
    )
    result.add_argument(
        "--expected-digest",
        required=True,
        help="exact immutable image digest (sha256:...)",
    )
    result.add_argument(
        "--expected-commit",
        required=True,
        help="exact full lowercase 40-character Git commit",
    )
    result.add_argument(
        "--expected-profile",
        required=True,
        help="exact validated profile path below --root",
    )
    result.add_argument(
        "--expected-model-lock",
        required=True,
        help="exact validated model-lock path below --root",
    )
    result.add_argument(
        "--detached-evidence",
        action="store_true",
        help=(
            "validate identity, structure, profile and model-lock hashes without "
            "re-reading the external result bundle; use only behind manual approval"
        ),
    )
    return result


def main() -> int:
    args = parser().parse_args()
    try:
        value = load_attestation(args.attestation)
        validator = (
            validate_attestation_identity
            if args.detached_evidence
            else validate_attestation
        )
        validator(
            value,
            root=args.root,
            expected_image=args.expected_image,
            expected_digest=args.expected_digest,
            expected_commit=args.expected_commit,
            expected_profile=args.expected_profile,
            expected_model_lock=args.expected_model_lock,
        )
    except AttestationError as exc:
        parser().error(str(exc))
    mode = "detached identity" if args.detached_evidence else "full evidence"
    print(f"external XPU acceptance attestation: PASS ({mode})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
