from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

import pytest


RELEASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RELEASE_DIR))

from acceptance_attestation import (  # noqa: E402
    AttestationError,
    build_attestation,
    validate_attestation,
    validate_attestation_identity,
)


IMAGE = "ghcr.io/example/intel-xpu-vllm"
DIGEST = "sha256:" + "1" * 64
COMMIT = "2" * 40
CREATED_AT = "2026-07-23T12:00:00Z"


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")


def make_bundle(root: Path, status: str = "pass") -> dict:
    profile = root / "profiles/profile.env"
    model_lock = root / "model/model.lock.json"
    result = root / "evidence/run/report.json"
    profile.parent.mkdir(parents=True)
    model_lock.parent.mkdir(parents=True)
    result.parent.mkdir(parents=True)
    profile.write_text("MTP=2\n", encoding="utf-8")
    model_lock.write_text('{"model":"fixture"}\n', encoding="utf-8")
    result.write_text('{"throughput":28.7}\n', encoding="utf-8")

    manifest = result.parent / "result-manifest.sha256"
    manifest.write_text(f"{file_sha(result)}  report.json\n", encoding="utf-8")
    summary = result.parent / "acceptance-summary.json"
    write_json(
        summary,
        {
            "status": status,
            "evidence_manifest": {
                "path": "result-manifest.sha256",
                "entries": 1,
                "sha256": file_sha(manifest),
            },
        },
    )
    return build_attestation(
        root=root,
        acceptance_summary="evidence/run/acceptance-summary.json",
        result_manifest="evidence/run/result-manifest.sha256",
        image_repository=IMAGE,
        image_digest=DIGEST,
        source_commit=COMMIT,
        profile="profiles/profile.env",
        model_lock="model/model.lock.json",
        created_at=CREATED_AT,
    )


def validate(root: Path, value: dict, **overrides: str) -> None:
    expected = {
        "expected_image": IMAGE,
        "expected_digest": DIGEST,
        "expected_commit": COMMIT,
        "expected_profile": "profiles/profile.env",
        "expected_model_lock": "model/model.lock.json",
    }
    expected.update(overrides)
    validate_attestation(value, root=root, **expected)


def test_positive_attestation_binds_all_inputs(tmp_path: Path) -> None:
    value = make_bundle(tmp_path)
    validate(tmp_path, value)
    assert value["acceptance"]["status"] == "PASS"
    assert value["acceptance"]["verified_result_count"] == 1
    assert value["subject"]["image_digest"] == DIGEST


def test_generator_accepts_hashed_empty_result_file(tmp_path: Path) -> None:
    make_bundle(tmp_path)
    empty = tmp_path / "evidence/run/empty.stderr.log"
    empty.write_bytes(b"")
    result = tmp_path / "evidence/run/report.json"
    manifest = tmp_path / "evidence/run/result-manifest.sha256"
    manifest.write_text(
        f"{file_sha(result)}  report.json\n"
        f"{file_sha(empty)}  empty.stderr.log\n",
        encoding="utf-8",
    )
    summary = tmp_path / "evidence/run/acceptance-summary.json"
    summary_value = json.loads(summary.read_text(encoding="utf-8"))
    summary_value["evidence_manifest"].update(
        {"entries": 2, "sha256": file_sha(manifest)}
    )
    write_json(summary, summary_value)
    value = build_attestation(
        root=tmp_path,
        acceptance_summary="evidence/run/acceptance-summary.json",
        result_manifest="evidence/run/result-manifest.sha256",
        image_repository=IMAGE,
        image_digest=DIGEST,
        source_commit=COMMIT,
        profile="profiles/profile.env",
        model_lock="model/model.lock.json",
        created_at=CREATED_AT,
    )
    validate(tmp_path, value)
    assert value["acceptance"]["results"][0]["bytes"] == 0


def test_detached_identity_checks_repo_configuration_without_result_bundle(
    tmp_path: Path,
) -> None:
    value = make_bundle(tmp_path)
    for path in (tmp_path / "evidence").rglob("*"):
        if path.is_file():
            path.unlink()
    validate_attestation_identity(
        value,
        root=tmp_path,
        expected_image=IMAGE,
        expected_digest=DIGEST,
        expected_commit=COMMIT,
        expected_profile="profiles/profile.env",
        expected_model_lock="model/model.lock.json",
    )


def test_generator_rejects_non_pass_summary(tmp_path: Path) -> None:
    with pytest.raises(AttestationError, match="status is not PASS"):
        make_bundle(tmp_path, status="fail")


@pytest.mark.parametrize(
    ("field", "wrong"),
    [
        ("expected_image", "ghcr.io/example/other"),
        ("expected_digest", "sha256:" + "3" * 64),
        ("expected_commit", "4" * 40),
        ("expected_profile", "profiles/other.env"),
        ("expected_model_lock", "model/other.json"),
    ],
)
def test_validator_rejects_expected_identity_mismatch(
    tmp_path: Path, field: str, wrong: str
) -> None:
    value = make_bundle(tmp_path)
    with pytest.raises(AttestationError):
        validate(tmp_path, value, **{field: wrong})


def test_validator_rejects_outside_path(tmp_path: Path) -> None:
    value = make_bundle(tmp_path)
    forged = copy.deepcopy(value)
    forged["configuration"]["profile"]["path"] = "../outside.env"
    with pytest.raises(AttestationError, match="safe relative path"):
        validate(tmp_path, forged)


def test_validator_rejects_symlinked_evidence(tmp_path: Path) -> None:
    value = make_bundle(tmp_path)
    profile = tmp_path / "profiles/profile.env"
    original = tmp_path / "profiles/original.env"
    profile.rename(original)
    profile.symlink_to(original.name)
    with pytest.raises(AttestationError, match="symlink"):
        validate(tmp_path, value)


def test_validator_rejects_tampered_result(tmp_path: Path) -> None:
    value = make_bundle(tmp_path)
    (tmp_path / "evidence/run/report.json").write_text(
        '{"throughput":1}\n', encoding="utf-8"
    )
    with pytest.raises(AttestationError, match="file record mismatch"):
        validate(tmp_path, value)
