#!/usr/bin/env python3
"""Derive a checkpoint whose ``lm_head`` is CT W4A16 group-quantized.

The source directory is opened read-only. Existing safetensors shards are hard
linked into a new directory, while the BF16 lm_head is read and quantized in
row chunks. Only the packed result and its scales (at most roughly 273 MiB for
G32) are preallocated in RAM; the roughly 0.95 GiB source lm_head is never
materialized as a whole.

This tool targets compressed_tensors 0.15.0.1. Run it inside the same vLLM
image that will consume the derived checkpoint.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any


TOOL_VERSION = "3"
EXPECTED_CT_VERSION = "0.15.0.1"
SOURCE_WEIGHT = "lm_head.weight"
VLLM_TARGET = "ParallelLMHead"
PACKED_WEIGHT = "lm_head.weight_packed"
WEIGHT_SCALE = "lm_head.weight_scale"
WEIGHT_SHAPE = "lm_head.weight_shape"
DERIVED_SHARD = "model-lm-head-w4g128.safetensors"
GROUP_SIZE = 128
SUPPORTED_GROUP_SIZES = (32, 64, 128)
LM_HEAD_CONFIG_GROUP = "lm_head_group"
NUM_BITS = 4
MAX_SMALL_FILE_BYTES = 64 * 1024 * 1024

LOADER_WARNING = (
    "The original shard is hard linked and still physically contains "
    "lm_head.weight even though the derived index no longer maps that key. "
    "vLLM 0.21 filters shard filenames through model.safetensors.index.json, "
    "but its default iterator then yields every key inside each selected shard. "
    "Use this checkpoint only with a loader that both dispatches ParallelLMHead "
    "through the quantization config and safely ignores the stale physical "
    "lm_head.weight tensor, such as this repository's ctmoe-lmhead image."
)


class DerivationError(RuntimeError):
    """Raised for an input or safety invariant violation."""


@dataclass(frozen=True)
class TensorSpec:
    dtype: str
    shape: tuple[int, ...]
    itemsize: int

    @property
    def nbytes(self) -> int:
        return math.prod(self.shape) * self.itemsize


@dataclass(frozen=True)
class Plan:
    source: Path
    output: Path
    source_shard: Path
    source_shard_name: str
    rows: int
    columns: int
    source_dtype: str
    group_size: int
    config_group: str
    derived_shard_name: str
    original_total_size: int
    derived_total_size: int
    derived_shard_data_bytes: int
    hardlink_files: tuple[Path, ...]
    copy_files: tuple[Path, ...]
    config: dict[str, Any]
    index: dict[str, Any]


def _json_load(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DerivationError(f"Cannot read valid JSON from {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise DerivationError(f"Expected a JSON object in {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _import_quant_api(allow_version_mismatch: bool) -> dict[str, Any]:
    try:
        import compressed_tensors
        import torch
        from compressed_tensors.compressors.pack_quantized.helpers import (
            pack_to_int32,
            unpack_from_int32,
        )
        from compressed_tensors.quantization import QuantizationArgs, QuantizationConfig
        from compressed_tensors.quantization.lifecycle.forward import (
            dequantize,
            quantize,
        )
        from compressed_tensors.quantization.utils.helpers import calculate_qparams
        from safetensors import safe_open
        from safetensors.torch import save_file
    except (ImportError, OSError) as exc:
        raise DerivationError(
            "Required runtime packages are unavailable. Run this tool inside the "
            "vLLM image after sourcing /opt/intel/oneapi/setvars.sh. "
            f"Original error: {exc}"
        ) from exc

    version = getattr(compressed_tensors, "__version__", "unknown")
    if version != EXPECTED_CT_VERSION and not allow_version_mismatch:
        raise DerivationError(
            f"compressed_tensors {version} is installed; exactly "
            f"{EXPECTED_CT_VERSION} was validated. Pass "
            "--allow-compressed-tensors-version-mismatch only after revalidation."
        )
    return {
        "ct_version": version,
        "torch": torch,
        "QuantizationArgs": QuantizationArgs,
        "QuantizationConfig": QuantizationConfig,
        "calculate_qparams": calculate_qparams,
        "quantize": quantize,
        "dequantize": dequantize,
        "pack_to_int32": pack_to_int32,
        "unpack_from_int32": unpack_from_int32,
        "safe_open": safe_open,
        "save_file": save_file,
    }


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _existing_ancestor(path: Path) -> Path:
    candidate = path
    while not candidate.exists():
        if candidate.parent == candidate:
            raise DerivationError(f"No existing ancestor for {path}")
        candidate = candidate.parent
    return candidate


def _head_config_group(group_size: int) -> str:
    return "group_0" if group_size == GROUP_SIZE else LM_HEAD_CONFIG_GROUP


def _derived_shard_name(group_size: int) -> str:
    if group_size == GROUP_SIZE:
        return DERIVED_SHARD
    return f"model-lm-head-w4g{group_size}.safetensors"


def _validate_group_size(group_size: int) -> None:
    if group_size <= 0 or group_size % 32:
        raise DerivationError("lm_head group size must be a positive multiple of 32")
    if group_size not in SUPPORTED_GROUP_SIZES:
        allowed = ", ".join(str(value) for value in SUPPORTED_GROUP_SIZES)
        raise DerivationError(f"unsupported lm_head group size {group_size}; use {allowed}")


def _validate_group_and_update_config(
    config: dict[str, Any], group_size: int = GROUP_SIZE
) -> dict[str, Any]:
    _validate_group_size(group_size)
    derived = copy.deepcopy(config)
    quant = derived.get("quantization_config")
    if not isinstance(quant, dict):
        raise DerivationError("config.json has no quantization_config object")
    if quant.get("format") != "pack-quantized":
        raise DerivationError("quantization_config.format must be pack-quantized")
    if quant.get("quant_method") != "compressed-tensors":
        raise DerivationError("quantization_config.quant_method must be compressed-tensors")

    groups = quant.get("config_groups")
    if not isinstance(groups, dict) or not isinstance(groups.get("group_0"), dict):
        raise DerivationError("quantization_config.config_groups.group_0 is required")
    group = groups["group_0"]
    weights = group.get("weights")
    if not isinstance(weights, dict):
        raise DerivationError("group_0.weights is required")

    expected = {
        "num_bits": NUM_BITS,
        "type": "int",
        "strategy": "group",
        "group_size": GROUP_SIZE,
        "symmetric": True,
        "dynamic": False,
    }
    mismatches = {
        key: (weights.get(key), value)
        for key, value in expected.items()
        if weights.get(key) != value
    }
    if mismatches:
        raise DerivationError(f"group_0 is not the required W4A16 scheme: {mismatches}")

    targets = group.get("targets")
    if not isinstance(targets, list) or not all(isinstance(x, str) for x in targets):
        raise DerivationError("group_0.targets must be a string list")
    # Qwen3.5 is hosted by a multimodal wrapper in vLLM, so the runtime layer
    # name is prefixed (for example ``model.language_model.lm_head``).  A bare
    # ``lm_head`` target only matches exact layer paths in compressed_tensors
    # and therefore silently falls back to BF16.  Match the module class name
    # instead; this is stable across wrapper prefixes.
    if group_size == GROUP_SIZE:
        # Keep the original G128 representation byte-for-byte compatible with
        # tool v2: ParallelLMHead joins the source Linear scheme in group_0.
        targets[:] = [target for target in targets if target != "lm_head"]
        if VLLM_TARGET not in targets:
            targets.append(VLLM_TARGET)
    else:
        # The backbone and RoutedExperts inherit group_0's Linear/G128 scheme.
        # Do not change that group when lm_head asks for a finer scale grid.
        # A class-only target also avoids wrapper-dependent layer paths.
        if LM_HEAD_CONFIG_GROUP in groups:
            raise DerivationError(
                f"config_groups already contains reserved {LM_HEAD_CONFIG_GROUP}"
            )
        for name, candidate in groups.items():
            if not isinstance(candidate, dict):
                continue
            candidate_targets = candidate.get("targets")
            if isinstance(candidate_targets, list) and VLLM_TARGET in candidate_targets:
                raise DerivationError(
                    f"{VLLM_TARGET} is already targeted by config group {name}; "
                    "cannot add an unambiguous lm_head-only scheme"
                )
        lm_head_group = copy.deepcopy(group)
        lm_head_group["targets"] = [VLLM_TARGET]
        lm_head_group["weights"]["group_size"] = group_size
        groups[LM_HEAD_CONFIG_GROUP] = lm_head_group

    ignore = quant.get("ignore")
    if not isinstance(ignore, list) or not all(isinstance(x, str) for x in ignore):
        raise DerivationError("quantization_config.ignore must be a string list")
    if "lm_head" not in ignore:
        raise DerivationError(
            "Source config does not ignore lm_head; it may already be derived or use "
            "an unsupported configuration"
        )
    quant["ignore"] = [entry for entry in ignore if entry != "lm_head"]
    return derived


def _tensor_specs(
    rows: int, columns: int, group_size: int = GROUP_SIZE
) -> dict[str, TensorSpec]:
    pack_factor = 32 // NUM_BITS
    return {
        PACKED_WEIGHT: TensorSpec("I32", (rows, math.ceil(columns / pack_factor)), 4),
        WEIGHT_SCALE: TensorSpec("BF16", (rows, columns // group_size), 2),
        WEIGHT_SHAPE: TensorSpec("I64", (2,), 8),
    }


def _build_plan(
    source_arg: str,
    output_arg: str,
    api: dict[str, Any],
    group_size: int = GROUP_SIZE,
) -> Plan:
    _validate_group_size(group_size)
    source = Path(source_arg).expanduser().resolve(strict=True)
    output = Path(output_arg).expanduser().resolve(strict=False)
    if not source.is_dir():
        raise DerivationError(f"Source is not a directory: {source}")
    if output.exists():
        raise DerivationError(f"Output already exists; refusing to overwrite: {output}")
    if output == source or _is_relative_to(output, source):
        raise DerivationError("Output must not equal or be nested inside the source")
    if _is_relative_to(source, output):
        raise DerivationError("Source must not be nested inside the output")

    config_path = source / "config.json"
    index_path = source / "model.safetensors.index.json"
    config = _validate_group_and_update_config(_json_load(config_path), group_size)
    index = copy.deepcopy(_json_load(index_path))
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict):
        raise DerivationError("Index has no weight_map object")
    shard_name = weight_map.get(SOURCE_WEIGHT)
    if not isinstance(shard_name, str):
        raise DerivationError(f"Index does not map {SOURCE_WEIGHT}")
    if any(key in weight_map for key in (PACKED_WEIGHT, WEIGHT_SCALE, WEIGHT_SHAPE)):
        raise DerivationError("Index already contains derived lm_head tensors")

    relative_shard = Path(shard_name)
    if relative_shard.is_absolute() or ".." in relative_shard.parts:
        raise DerivationError(f"Unsafe source shard path in index: {shard_name}")
    source_shard = (source / relative_shard).resolve(strict=True)
    if not _is_relative_to(source_shard, source):
        raise DerivationError(f"Source shard escapes model directory: {source_shard}")
    if source_shard.suffix != ".safetensors":
        raise DerivationError(f"lm_head source is not safetensors: {source_shard}")

    with api["safe_open"](str(source_shard), framework="pt", device="cpu") as handle:
        keys = set(handle.keys())
        if SOURCE_WEIGHT not in keys:
            raise DerivationError(f"{SOURCE_WEIGHT} is absent from {source_shard}")
        tensor_slice = handle.get_slice(SOURCE_WEIGHT)
        shape = tensor_slice.get_shape()
        dtype = tensor_slice.get_dtype()
    if len(shape) != 2 or any(not isinstance(x, int) or x <= 0 for x in shape):
        raise DerivationError(f"Expected a non-empty 2-D lm_head, got {shape}")
    rows, columns = shape
    if dtype != "BF16":
        raise DerivationError(f"Expected BF16 lm_head, got {dtype}")
    if columns % group_size:
        raise DerivationError(f"lm_head width {columns} is not divisible by {group_size}")
    if columns % (32 // NUM_BITS):
        raise DerivationError(f"lm_head width {columns} cannot be packed into int32")

    hardlinks = tuple(sorted(source.glob("*.safetensors")))
    if not hardlinks:
        raise DerivationError("Source has no top-level safetensors files")
    derived_shard_name = _derived_shard_name(group_size)
    for path in hardlinks:
        if path.is_symlink() or not path.is_file():
            raise DerivationError(f"Safetensors source must be a regular file: {path}")
        if path.name == derived_shard_name:
            raise DerivationError(f"Derived shard name collides with source: {path}")

    copies: list[Path] = []
    for path in sorted(source.iterdir()):
        if path.name in {"config.json", "model.safetensors.index.json"}:
            continue
        if path.suffix == ".safetensors":
            continue
        if path.is_symlink():
            raise DerivationError(f"Refusing to copy a source symlink: {path}")
        if path.is_file():
            if path.stat().st_size > MAX_SMALL_FILE_BYTES:
                raise DerivationError(
                    f"Non-safetensors file exceeds the {MAX_SMALL_FILE_BYTES} byte "
                    f"copy safety limit: {path}"
                )
            copies.append(path)

    metadata = index.get("metadata")
    if not isinstance(metadata, dict) or not isinstance(metadata.get("total_size"), int):
        raise DerivationError("Index metadata.total_size must be an integer")
    original_total = metadata["total_size"]
    source_bytes = rows * columns * 2
    specs = _tensor_specs(rows, columns, group_size)
    derived_data_bytes = sum(spec.nbytes for spec in specs.values())
    derived_total = original_total - source_bytes + derived_data_bytes
    if derived_total <= 0:
        raise DerivationError("Calculated derived total_size is invalid")

    del weight_map[SOURCE_WEIGHT]
    weight_map[PACKED_WEIGHT] = derived_shard_name
    weight_map[WEIGHT_SCALE] = derived_shard_name
    weight_map[WEIGHT_SHAPE] = derived_shard_name
    metadata["total_size"] = derived_total

    return Plan(
        source=source,
        output=output,
        source_shard=source_shard,
        source_shard_name=shard_name,
        rows=rows,
        columns=columns,
        source_dtype=dtype,
        group_size=group_size,
        config_group=_head_config_group(group_size),
        derived_shard_name=derived_shard_name,
        original_total_size=original_total,
        derived_total_size=derived_total,
        derived_shard_data_bytes=derived_data_bytes,
        hardlink_files=hardlinks,
        copy_files=tuple(copies),
        config=config,
        index=index,
    )


def _format_mib(value: int) -> str:
    return f"{value / (1024 * 1024):.2f} MiB"


def _print_plan(plan: Plan, chunk_rows: int, ct_version: str) -> None:
    working_set = chunk_rows * plan.columns * (2 + 1) + chunk_rows * (
        plan.columns // (32 // NUM_BITS)
    ) * 4
    print(f"source:              {plan.source}")
    print(f"output:              {plan.output}")
    print(f"compressed_tensors:  {ct_version}")
    print(f"lm_head:             [{plan.rows}, {plan.columns}] {plan.source_dtype}")
    print(f"lm_head group size:  {plan.group_size}")
    print(f"lm_head config group: {plan.config_group}")
    print(f"chunk rows:          {chunk_rows}")
    print(f"rough chunk tensors: {_format_mib(working_set)} plus API temporaries")
    print(f"derived shard data:  {_format_mib(plan.derived_shard_data_bytes)}")
    print(f"index total_size:    {plan.original_total_size} -> {plan.derived_total_size}")
    print(f"hard-linked shards:  {len(plan.hardlink_files)}")
    print(f"copied small files:  {len(plan.copy_files)}")
    print(f"warning:              {LOADER_WARNING}")


def _make_quant_args(
    api: dict[str, Any], config: dict[str, Any], config_group: str = "group_0"
) -> Any:
    weights = config["quantization_config"]["config_groups"][config_group]["weights"]
    return api["QuantizationArgs"].model_validate(weights)


def _quantize_chunk(
    x: Any,
    args: Any,
    api: dict[str, Any],
    group_size: int = GROUP_SIZE,
) -> tuple[Any, Any]:
    torch = api["torch"]
    if getattr(args, "group_size", None) != group_size:
        raise DerivationError(
            "quantization config group_size does not match the requested lm_head "
            f"group size: {getattr(args, 'group_size', None)} != {group_size}"
        )
    grouped = x.unflatten(-1, (x.shape[-1] // group_size, group_size))
    min_values = torch.amin(grouped, dim=-1)
    max_values = torch.amax(grouped, dim=-1)
    scales, zero_points = api["calculate_qparams"](
        min_values, max_values, args
    )
    quantized = api["quantize"](
        x=x,
        scale=scales,
        zero_point=zero_points,
        args=args,
        dtype=torch.int8,
    )
    packed = api["pack_to_int32"](
        quantized, NUM_BITS, packed_dim=1
    ).contiguous()
    return packed, scales.contiguous()


def _write_json(path: Path, value: dict[str, Any]) -> None:
    payload = json.dumps(value, indent=2, ensure_ascii=False, sort_keys=False) + "\n"
    path.write_text(payload, encoding="utf-8")


def _validate_derived_shard(path: Path, plan: Plan, api: dict[str, Any]) -> None:
    expected = _tensor_specs(plan.rows, plan.columns, plan.group_size)
    with api["safe_open"](str(path), framework="pt", device="cpu") as handle:
        if set(handle.keys()) != set(expected):
            raise DerivationError(f"Unexpected derived shard keys: {list(handle.keys())}")
        for name, spec in expected.items():
            value = handle.get_slice(name)
            if tuple(value.get_shape()) != spec.shape or value.get_dtype() != spec.dtype:
                raise DerivationError(
                    f"Derived tensor metadata mismatch for {name}: "
                    f"{value.get_shape()} {value.get_dtype()}"
                )
        # Force small reads at both ends so an offset/truncation bug is detected.
        handle.get_slice(PACKED_WEIGHT)[0:1, :]
        handle.get_slice(PACKED_WEIGHT)[plan.rows - 1 : plan.rows, :]
        handle.get_slice(WEIGHT_SCALE)[0:1, :]
        handle.get_slice(WEIGHT_SCALE)[plan.rows - 1 : plan.rows, :]
        shape = handle.get_tensor(WEIGHT_SHAPE).tolist()
        if shape != [plan.rows, plan.columns]:
            raise DerivationError(f"weight_shape is invalid: {shape}")


def _materialize(
    plan: Plan,
    chunk_rows: int,
    api: dict[str, Any],
    acknowledge_loader_risk: bool,
) -> None:
    if not acknowledge_loader_risk:
        raise DerivationError(
            f"{LOADER_WARNING} Refusing materialization without "
            "--acknowledge-unindexed-source-tensor."
        )

    parent = plan.output.parent
    parent.mkdir(parents=True, exist_ok=True)
    if plan.output.exists():
        raise DerivationError(f"Output appeared during validation: {plan.output}")
    if plan.source.stat().st_dev != parent.stat().st_dev:
        raise DerivationError(
            "Source and output parent are on different filesystems; hard links are required"
        )
    copy_bytes = sum(path.stat().st_size for path in plan.copy_files)
    required = plan.derived_shard_data_bytes + copy_bytes + 64 * 1024 * 1024
    free = shutil.disk_usage(parent).free
    if free < required:
        raise DerivationError(
            f"Insufficient free space: {_format_mib(free)} available, "
            f"at least {_format_mib(required)} required"
        )

    source_hashes = {
        "config.json": _sha256(plan.source / "config.json"),
        "model.safetensors.index.json": _sha256(
            plan.source / "model.safetensors.index.json"
        ),
    }
    shard_stats = {
        path: (path.stat().st_ino, path.stat().st_size, path.stat().st_mtime_ns)
        for path in plan.hardlink_files
    }
    temp_dir = Path(tempfile.mkdtemp(prefix=f".{plan.output.name}.tmp-", dir=parent))
    try:
        for source_file in plan.hardlink_files:
            os.link(source_file, temp_dir / source_file.name)
        for source_file in plan.copy_files:
            shutil.copy2(source_file, temp_dir / source_file.name)
        _write_json(temp_dir / "config.json", plan.config)
        _write_json(temp_dir / "model.safetensors.index.json", plan.index)

        shard_path = temp_dir / plan.derived_shard_name
        torch = api["torch"]
        packed_output = torch.empty(
            (plan.rows, plan.columns // (32 // NUM_BITS)), dtype=torch.int32
        )
        scale_output = torch.empty(
            (plan.rows, plan.columns // plan.group_size), dtype=torch.bfloat16
        )
        args = _make_quant_args(api, plan.config, plan.config_group)
        with api["safe_open"](
            str(plan.source_shard), framework="pt", device="cpu"
        ) as source_handle:
            source_slice = source_handle.get_slice(SOURCE_WEIGHT)
            for start in range(0, plan.rows, chunk_rows):
                end = min(start + chunk_rows, plan.rows)
                x = source_slice[start:end, :].contiguous()
                packed, scales = _quantize_chunk(
                    x, args, api, group_size=plan.group_size
                )
                packed_output[start:end].copy_(packed)
                scale_output[start:end].copy_(scales)
                print(
                    f"quantized rows {end}/{plan.rows} ({end / plan.rows:.1%})",
                    file=sys.stderr,
                )
        shape_tensor = torch.tensor([plan.rows, plan.columns], dtype=torch.int64)
        api["save_file"](
            {
                PACKED_WEIGHT: packed_output,
                WEIGHT_SCALE: scale_output,
                WEIGHT_SHAPE: shape_tensor,
            },
            str(shard_path),
            metadata={"format": "pt"},
        )
        _validate_derived_shard(shard_path, plan, api)

        manifest = {
            "tool": Path(__file__).name,
            "tool_version": TOOL_VERSION,
            "source": plan.source.name,
            "source_lm_head": {
                "key": SOURCE_WEIGHT,
                "file": plan.source_shard_name,
                "shape": [plan.rows, plan.columns],
                "dtype": plan.source_dtype,
            },
            "derived_lm_head": {
                "file": plan.derived_shard_name,
                "keys": [PACKED_WEIGHT, WEIGHT_SCALE, WEIGHT_SHAPE],
                "vllm_target": VLLM_TARGET,
                "format": "pack-quantized",
                "num_bits": NUM_BITS,
                "type": "int",
                "strategy": "group",
                "group_size": plan.group_size,
                "symmetric": True,
                "observer": "memoryless_minmax",
                "scale_dtype": "BF16",
            },
            "compressed_tensors_version": api["ct_version"],
            "source_small_file_sha256": source_hashes,
            "requires_stale_tensor_aware_loader": True,
            "loader_warning": LOADER_WARNING,
        }
        _write_json(temp_dir / "derived-lm-head.json", manifest)

        for name, expected_hash in source_hashes.items():
            if _sha256(plan.source / name) != expected_hash:
                raise DerivationError(f"Source file changed unexpectedly: {name}")
        for path, expected in shard_stats.items():
            current = (path.stat().st_ino, path.stat().st_size, path.stat().st_mtime_ns)
            if current != expected:
                raise DerivationError(f"Source shard changed unexpectedly: {path}")
        os.replace(temp_dir, plan.output)
        print(f"derived checkpoint created: {plan.output}")
    except BaseException:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise


def _self_test(api: dict[str, Any]) -> None:
    torch = api["torch"]
    torch.manual_seed(7)
    rows, columns = 7, 256
    x = (torch.randn(rows, columns, dtype=torch.float32) * 0.125).to(torch.bfloat16)
    source_config = {
        "quantization_config": {
            "format": "pack-quantized",
            "quant_method": "compressed-tensors",
            "quantization_status": "compressed",
            "config_groups": {
                "group_0": {
                    "format": "pack-quantized",
                    "input_activations": None,
                    "output_activations": None,
                    "targets": ["Linear"],
                    "weights": {
                        "actorder": "static",
                        "block_structure": None,
                        "dynamic": False,
                        "group_size": GROUP_SIZE,
                        "num_bits": NUM_BITS,
                        "observer": "memoryless_minmax",
                        "observer_kwargs": {},
                        "scale_dtype": None,
                        "strategy": "group",
                        "symmetric": True,
                        "type": "int",
                        "zp_dtype": None,
                    }
                }
            },
            "ignore": ["lm_head", "model.layers.0.mlp.gate"],
        }
    }
    original_source = copy.deepcopy(source_config)

    try:
        from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
            CompressedTensorsConfig,
        )
    except (ImportError, OSError) as exc:
        raise DerivationError(
            "vLLM compressed-tensors target resolver is unavailable for self-test: "
            f"{exc}"
        ) from exc

    with tempfile.TemporaryDirectory(prefix="lm-head-self-test-") as temp:
        for group_size in SUPPORTED_GROUP_SIZES:
            derived_config = _validate_group_and_update_config(
                source_config, group_size=group_size
            )
            assert source_config == original_source, "source config was mutated"
            quant = derived_config["quantization_config"]
            groups = quant["config_groups"]
            config_group = _head_config_group(group_size)

            # Default G128 remains compatible with tool v2. Finer head groups
            # preserve the complete backbone group_0 and add one class-only
            # target, so Linear/RoutedExperts cannot inherit the head setting.
            if group_size == GROUP_SIZE:
                assert list(groups) == ["group_0"]
                assert groups["group_0"]["targets"] == ["Linear", VLLM_TARGET]
            else:
                assert list(groups) == ["group_0", LM_HEAD_CONFIG_GROUP]
                assert groups["group_0"] == original_source["quantization_config"][
                    "config_groups"
                ]["group_0"]
                assert groups[LM_HEAD_CONFIG_GROUP]["targets"] == [VLLM_TARGET]
                assert groups[LM_HEAD_CONFIG_GROUP]["weights"]["group_size"] == group_size
            assert "lm_head" not in quant["ignore"]
            assert "model.layers.0.mlp.gate" in quant["ignore"]

            # Validate against both compressed_tensors' public schema and the
            # exact vLLM resolver used by the candidate runtime image.
            api["QuantizationConfig"].model_validate(quant)
            target_map = CompressedTensorsConfig._quantization_scheme_map_from_config(
                quant
            )
            assert target_map["Linear"]["weights"].group_size == GROUP_SIZE
            assert target_map[VLLM_TARGET]["weights"].group_size == group_size

            args = _make_quant_args(api, derived_config, config_group)
            packed, scales = _quantize_chunk(
                x, args, api, group_size=group_size
            )
            assert packed.shape == (rows, columns // 8)
            assert packed.dtype == torch.int32
            assert scales.shape == (rows, columns // group_size)
            assert scales.dtype == torch.bfloat16
            unpacked = api["unpack_from_int32"](
                packed, NUM_BITS, torch.Size([rows, columns]), packed_dim=1
            )
            dequantized = api["dequantize"](
                unpacked, scales, zero_point=None, args=args, dtype=torch.bfloat16
            )
            assert torch.isfinite(dequantized).all()
            max_error = (dequantized - x).abs().max().float()
            max_scale = scales.max().float()
            assert max_error <= max_scale * 0.51 + 1e-5, (max_error, max_scale)

            path = Path(temp) / f"test-w4g{group_size}.safetensors"
            api["save_file"](
                {
                    PACKED_WEIGHT: packed,
                    WEIGHT_SCALE: scales,
                    WEIGHT_SHAPE: torch.tensor(
                        [rows, columns], dtype=torch.int64
                    ),
                },
                str(path),
                metadata={"format": "pt"},
            )
            with api["safe_open"](
                str(path), framework="pt", device="cpu"
            ) as handle:
                assert torch.equal(handle.get_tensor(PACKED_WEIGHT), packed)
                assert torch.equal(handle.get_tensor(WEIGHT_SCALE), scales)
                assert handle.get_tensor(WEIGHT_SHAPE).tolist() == [rows, columns]
    print(
        "self-test PASS: G32/G64/G128 config isolation, compressed_tensors and "
        "vLLM target resolution, calculate_qparams -> quantize -> pack_to_int32, "
        "and safetensors round-trip"
    )


def _parse_group_size(value: str) -> int:
    try:
        group_size = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("group size must be an integer") from exc
    try:
        _validate_group_size(group_size)
    except DerivationError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return group_size


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", help="original model directory")
    parser.add_argument("output", nargs="?", help="new derived model directory")
    parser.add_argument(
        "--chunk-rows",
        type=int,
        default=4096,
        help="lm_head rows processed per chunk (default: 4096)",
    )
    parser.add_argument(
        "--group-size",
        type=_parse_group_size,
        default=GROUP_SIZE,
        metavar="{32,64,128}",
        help=(
            "lm_head-only W4 group size; must be a supported multiple of 32 "
            "(default: 128)"
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate source and print the exact plan without writing anything",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="run a tiny in-memory API and safetensors writer test",
    )
    parser.add_argument(
        "--acknowledge-unindexed-source-tensor",
        action="store_true",
        help="acknowledge that hard-linked shards retain an unindexed BF16 lm_head key",
    )
    parser.add_argument(
        "--allow-compressed-tensors-version-mismatch",
        action="store_true",
        help="bypass the exact compressed_tensors 0.15.0.1 version guard",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.chunk_rows <= 0:
        raise DerivationError("--chunk-rows must be positive")
    api = _import_quant_api(args.allow_compressed_tensors_version_mismatch)
    if args.self_test:
        _self_test(api)
        if args.source is None and args.output is None:
            return 0
    if not args.source or not args.output:
        raise DerivationError("source and output are required unless only --self-test is used")
    plan = _build_plan(args.source, args.output, api, group_size=args.group_size)
    _print_plan(plan, args.chunk_rows, api["ct_version"])
    if args.dry_run:
        print("dry-run PASS: no files were written")
        return 0
    _materialize(
        plan,
        args.chunk_rows,
        api,
        args.acknowledge_unindexed_source_tensor,
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except DerivationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
