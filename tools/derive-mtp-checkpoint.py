#!/usr/bin/env python3
"""Attach a standalone Qwen3.6 35B-A3B BF16 MTP head to a checkpoint.

The source checkpoint is never modified. Existing safetensors files are hard
linked into a new directory, while config.json and the safetensors index are
copied and adjusted so vLLM can discover the added ``mtp.*`` tensors.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import tempfile
from pathlib import Path
from typing import Any


MTP_FILENAME = "mtp.safetensors"
MTP_IGNORE_PATTERN = r"re:^mtp\."
EXPECTED_MODEL_TYPE = "qwen3_5_moe"
EXPECTED_ARCHITECTURE = "Qwen3_5MoeForConditionalGeneration"
EXPECTED_TENSOR_COUNT = 19


class DerivationError(RuntimeError):
    """Raised when an input or safety invariant is violated."""


def json_load(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DerivationError(f"Cannot read valid JSON from {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise DerivationError(f"Expected a JSON object in {path}")
    return value


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_safetensors_header(path: Path) -> tuple[dict[str, Any], int, int]:
    try:
        with path.open("rb") as handle:
            prefix = handle.read(8)
            if len(prefix) != 8:
                raise DerivationError(f"Safetensors file is truncated: {path}")
            header_bytes = struct.unpack("<Q", prefix)[0]
            if header_bytes <= 0 or header_bytes > 64 * 1024 * 1024:
                raise DerivationError(
                    f"Implausible safetensors header length {header_bytes}: {path}"
                )
            raw_header = handle.read(header_bytes)
    except OSError as exc:
        raise DerivationError(f"Cannot read {path}: {exc}") from exc

    try:
        header = json.loads(raw_header)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DerivationError(f"Invalid safetensors JSON header in {path}: {exc}") from exc
    if not isinstance(header, dict):
        raise DerivationError(f"Safetensors header is not an object: {path}")

    tensors = {name: value for name, value in header.items() if name != "__metadata__"}
    end_offset = 0
    for name, spec in tensors.items():
        if not isinstance(spec, dict):
            raise DerivationError(f"Invalid tensor metadata for {name}")
        offsets = spec.get("data_offsets")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(value, int) for value in offsets)
            or offsets[0] < 0
            or offsets[1] < offsets[0]
        ):
            raise DerivationError(f"Invalid data_offsets for {name}: {offsets}")
        end_offset = max(end_offset, offsets[1])

    expected_size = 8 + header_bytes + end_offset
    actual_size = path.stat().st_size
    if actual_size != expected_size:
        raise DerivationError(
            f"Safetensors size mismatch: header describes {expected_size} bytes, "
            f"file has {actual_size} bytes"
        )
    return tensors, header_bytes, end_offset


def tensor_shape(tensors: dict[str, Any], name: str) -> list[int]:
    try:
        shape = tensors[name]["shape"]
    except (KeyError, TypeError) as exc:
        raise DerivationError(f"Missing required MTP tensor {name}") from exc
    if not isinstance(shape, list) or not all(isinstance(value, int) for value in shape):
        raise DerivationError(f"Invalid shape for {name}: {shape}")
    return shape


def validate_source(config: dict[str, Any], index: dict[str, Any]) -> None:
    if config.get("model_type") != EXPECTED_MODEL_TYPE:
        raise DerivationError(
            f"Expected model_type={EXPECTED_MODEL_TYPE}, got {config.get('model_type')}"
        )
    architectures = config.get("architectures")
    if not isinstance(architectures, list) or EXPECTED_ARCHITECTURE not in architectures:
        raise DerivationError(f"Expected architecture {EXPECTED_ARCHITECTURE}")

    text_config = config.get("text_config")
    if not isinstance(text_config, dict):
        raise DerivationError("config.json has no text_config object")
    expected = {
        "hidden_size": 2048,
        "num_hidden_layers": 40,
        "num_experts": 256,
        "moe_intermediate_size": 512,
        "mtp_num_hidden_layers": 1,
    }
    mismatches = {
        key: (text_config.get(key), value)
        for key, value in expected.items()
        if text_config.get(key) != value
    }
    if mismatches:
        raise DerivationError(f"Source is not the expected Qwen3.6 35B-A3B: {mismatches}")

    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict):
        raise DerivationError("model.safetensors.index.json has no weight_map object")
    existing_mtp = [name for name in weight_map if name.startswith("mtp.")]
    if existing_mtp:
        raise DerivationError(
            f"Source index already contains {len(existing_mtp)} MTP tensors"
        )
    metadata = index.get("metadata")
    if not isinstance(metadata, dict) or not isinstance(metadata.get("total_size"), int):
        raise DerivationError("Index metadata.total_size is missing or invalid")


def validate_mtp(tensors: dict[str, Any]) -> None:
    if len(tensors) != EXPECTED_TENSOR_COUNT:
        raise DerivationError(
            f"Expected {EXPECTED_TENSOR_COUNT} MTP tensors, found {len(tensors)}"
        )
    foreign = sorted(name for name in tensors if not name.startswith("mtp."))
    if foreign:
        raise DerivationError(f"Standalone MTP file has non-MTP tensors: {foreign}")
    non_bf16 = sorted(
        name for name, spec in tensors.items() if spec.get("dtype") != "BF16"
    )
    if non_bf16:
        raise DerivationError(f"Expected an all-BF16 MTP head; mismatches: {non_bf16}")

    expected_shapes = {
        "mtp.fc.weight": [2048, 4096],
        "mtp.layers.0.mlp.experts.gate_up_proj": [256, 1024, 2048],
        "mtp.layers.0.mlp.experts.down_proj": [256, 2048, 512],
        "mtp.layers.0.self_attn.q_proj.weight": [8192, 2048],
        "mtp.layers.0.self_attn.k_proj.weight": [512, 2048],
        "mtp.layers.0.self_attn.v_proj.weight": [512, 2048],
        "mtp.layers.0.self_attn.o_proj.weight": [2048, 4096],
    }
    mismatches = {
        name: (tensor_shape(tensors, name), expected)
        for name, expected in expected_shapes.items()
        if tensor_shape(tensors, name) != expected
    }
    if mismatches:
        raise DerivationError(f"MTP tensor shapes do not match 35B-A3B: {mismatches}")


def derive(
    source: Path,
    mtp_path: Path,
    output: Path,
    expected_sha256: str | None,
    source_url: str | None,
    source_id: str | None,
) -> dict[str, Any]:
    source = source.resolve()
    mtp_path = mtp_path.resolve()
    output = output.resolve()

    if not source.is_dir():
        raise DerivationError(f"Source model directory does not exist: {source}")
    if not mtp_path.is_file():
        raise DerivationError(f"MTP file does not exist: {mtp_path}")
    if output.exists():
        raise DerivationError(f"Output path already exists: {output}")
    if output == source or source in output.parents:
        raise DerivationError("Output must not be the source or a child of the source")

    config = json_load(source / "config.json")
    index = json_load(source / "model.safetensors.index.json")
    validate_source(config, index)

    tensors, header_bytes, data_bytes = read_safetensors_header(mtp_path)
    validate_mtp(tensors)
    actual_sha256 = sha256(mtp_path)
    if expected_sha256 and actual_sha256.lower() != expected_sha256.lower():
        raise DerivationError(
            f"MTP SHA256 mismatch: expected {expected_sha256}, got {actual_sha256}"
        )

    quantization = config.get("quantization_config")
    if not isinstance(quantization, dict):
        raise DerivationError("Source config has no quantization_config object")
    if quantization.get("quant_method") != "compressed-tensors":
        raise DerivationError("Source is not a compressed-tensors checkpoint")
    ignore = quantization.get("ignore")
    if not isinstance(ignore, list) or not all(isinstance(value, str) for value in ignore):
        raise DerivationError("quantization_config.ignore must be a list of strings")
    if MTP_IGNORE_PATTERN not in ignore:
        ignore.append(MTP_IGNORE_PATTERN)

    weight_map = index["weight_map"]
    for name in sorted(tensors):
        weight_map[name] = MTP_FILENAME
    original_total_size = index["metadata"]["total_size"]
    index["metadata"]["total_size"] = original_total_size + data_bytes

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{output.name}.", dir=str(output.parent))
    )
    try:
        for item in source.iterdir():
            if not item.is_file() or item.name in {
                "config.json",
                "model.safetensors.index.json",
                MTP_FILENAME,
                "mtp-provenance.json",
            }:
                continue
            destination = temporary / item.name
            if item.suffix == ".safetensors":
                os.link(item, destination)
            else:
                shutil.copy2(item, destination)

        os.link(mtp_path, temporary / MTP_FILENAME)
        (temporary / "config.json").write_text(
            json.dumps(config, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        (temporary / "model.safetensors.index.json").write_text(
            json.dumps(index, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        provenance = {
            "source_checkpoint": source_id or source.name,
            "standalone_mtp_file": mtp_path.name,
            "standalone_mtp_source_url": source_url,
            "mtp_sha256": actual_sha256,
            "mtp_file_bytes": mtp_path.stat().st_size,
            "mtp_header_bytes": header_bytes,
            "mtp_tensor_data_bytes": data_bytes,
            "mtp_tensor_count": len(tensors),
            "quantization_ignore_added": MTP_IGNORE_PATTERN,
            "original_index_total_size": original_total_size,
            "derived_index_total_size": index["metadata"]["total_size"],
            "storage": "hardlinks for all safetensors files",
        }
        (temporary / "mtp-provenance.json").write_text(
            json.dumps(provenance, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.rename(output)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return provenance


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--mtp", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--expected-sha256")
    parser.add_argument("--source-url")
    parser.add_argument(
        "--source-id",
        help="stable source identifier recorded instead of a machine-specific path",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        provenance = derive(
            args.source,
            args.mtp,
            args.output,
            args.expected_sha256,
            args.source_url,
            args.source_id,
        )
    except (DerivationError, OSError) as exc:
        print(f"error: {exc}", file=os.sys.stderr)
        return 1
    print(json.dumps(provenance, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
