#!/usr/bin/env python3
"""Fail-closed analyzer for the portable W4G32 + MTP2 acceptance bundle.

The live runner only talks to an already-running OpenAI-compatible endpoint.
This module validates the saved EvalScope, Prometheus, and quality artifacts and
writes a machine-readable summary last as the bundle's commit marker.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sqlite3
import statistics
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlsplit


HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
PROM_SAMPLE_RE = re.compile(
    r"^(?P<metric>[^\s{]+)(?:\{(?P<labels>[^}]*)\})?\s+"
    r"(?P<value>[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
)


class ContractError(ValueError):
    """An artifact or contract is malformed or inconsistent."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def read_json_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ContractError(f"{path}: cannot read JSON: {error}") from error
    if not isinstance(value, dict):
        raise ContractError(f"{path}: expected a JSON object")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise ContractError(f"{path}: cannot read JSONL: {error}") from error
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ContractError(f"{path}:{line_number}: invalid JSON: {error}") from error
        if not isinstance(row, dict):
            raise ContractError(f"{path}:{line_number}: expected an object")
        rows.append(row)
    return rows


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as source:
            while block := source.read(1024 * 1024):
                digest.update(block)
    except OSError as error:
        raise ContractError(f"{path}: cannot hash file: {error}") from error
    return digest.hexdigest()


def atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as output:
            output.write(content)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_write_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(content)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_write_json(path: Path, value: Any) -> None:
    atomic_write_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def require_number(value: Any, label: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractError(f"{label}: expected a number")
    result = float(value)
    if not math.isfinite(result):
        raise ContractError(f"{label}: expected a finite number")
    if minimum is not None and result < minimum:
        raise ContractError(f"{label}: expected >= {minimum}, got {result}")
    return result


def require_integer(value: Any, label: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ContractError(f"{label}: expected an integer >= {minimum}")
    return value


def validate_thresholds(thresholds: dict[str, Any]) -> None:
    if thresholds.get("schema_version") != 1:
        raise ContractError("thresholds.schema_version must be 1")
    if not isinstance(thresholds.get("contract_version"), str):
        raise ContractError("thresholds.contract_version is required")
    framework = thresholds.get("framework")
    if not isinstance(framework, dict) or framework.get("version") != "1.9.0":
        raise ContractError("framework.version must be 1.9.0")
    if framework.get("version_output") != "evalscope 1.9.0":
        raise ContractError("framework.version_output must be 'evalscope 1.9.0'")

    performance = thresholds.get("performance")
    if not isinstance(performance, dict):
        raise ContractError("performance thresholds are required")
    for key, expected in (
        ("repetitions", 3),
        ("parallel", 1),
        ("warmup_requests", 2),
        ("formal_requests", 20),
        ("prompt_tokens_per_request", 256),
        ("output_tokens_per_request", 64),
        ("seed", 42),
    ):
        if performance.get(key) != expected:
            raise ContractError(f"performance.{key} must be {expected}")
    if performance.get("temperature") != 0:
        raise ContractError("performance.temperature must be 0")
    if performance.get("stream") is not True or performance.get("ignore_eos") is not True:
        raise ContractError("performance streaming and ignore_eos must be enabled")
    payload_hash = performance.get("normalized_payload_sha256")
    if not isinstance(payload_hash, str) or not HEX64_RE.fullmatch(payload_hash):
        raise ContractError("performance.normalized_payload_sha256 is invalid")
    require_number(
        performance.get("minimum_median_output_throughput_tok_s"),
        "performance.minimum_median_output_throughput_tok_s",
        minimum=0.0,
    )
    require_number(
        performance.get("minimum_single_run_output_throughput_tok_s"),
        "performance.minimum_single_run_output_throughput_tok_s",
        minimum=0.0,
    )
    require_number(
        performance.get("maximum_population_cv"),
        "performance.maximum_population_cv",
        minimum=0.0,
    )
    require_number(
        performance.get("summary_reconciliation_abs_tolerance_tok_s"),
        "performance.summary_reconciliation_abs_tolerance_tok_s",
        minimum=0.0,
    )

    mtp = thresholds.get("mtp")
    if not isinstance(mtp, dict):
        raise ContractError("MTP thresholds are required")
    if mtp.get("method") != "mtp" or mtp.get("num_speculative_tokens") != 2:
        raise ContractError("the release contract requires MTP=2")
    if mtp.get("expected_requests_per_window") != 22:
        raise ContractError("MTP counter window must cover 2 warmups + 20 formal requests")
    if mtp.get("expected_prompt_tokens_per_window") != 5632:
        raise ContractError("MTP prompt-token window must equal 22 * 256")
    if mtp.get("expected_generation_tokens_per_window") != 1408:
        raise ContractError("MTP generation-token window must equal 22 * 64")
    required_counters = mtp.get("required_counters")
    if not isinstance(required_counters, list) or len(required_counters) != 5:
        raise ContractError("MTP requires exactly five audited counters")
    if len(set(required_counters)) != len(required_counters):
        raise ContractError("MTP counter names must be unique")
    require_number(
        mtp.get("minimum_exact_acceptance"),
        "mtp.minimum_exact_acceptance",
        minimum=0.0,
    )

    quality = thresholds.get("quality")
    if not isinstance(quality, dict):
        raise ContractError("quality thresholds are required")
    required_quality = {
        "eval_backend": "Native",
        "dataset_hub": "modelscope",
        "eval_batch_size": 1,
        "judge_strategy": "rule",
        "temperature": 0,
        "seed": 42,
        "stream": True,
        "enable_thinking": False,
        "maximum_api_errors": 0,
        "maximum_correct_to_wrong": 0,
        "generated_text_byte_equality_is_gate": False,
    }
    for key, expected in required_quality.items():
        if quality.get(key) != expected:
            raise ContractError(f"quality.{key} must be {expected!r}")
    datasets = quality.get("datasets")
    if not isinstance(datasets, dict) or set(datasets) != {"arc", "ceval"}:
        raise ContractError("quality.datasets must contain arc and ceval")
    for key, expected_samples, minimum_correct in (("arc", 20, 15), ("ceval", 19, 13)):
        dataset = datasets[key]
        if not isinstance(dataset, dict):
            raise ContractError(f"quality.datasets.{key} is invalid")
        if dataset.get("expected_samples") != expected_samples:
            raise ContractError(f"{key}: unexpected sample count")
        if dataset.get("minimum_correct") != minimum_correct:
            raise ContractError(f"{key}: unexpected minimum correct count")
        for hash_key in ("source_arrow_sha256", "source_dataset_info_sha256"):
            digest = dataset.get(hash_key)
            if not isinstance(digest, str) or not HEX64_RE.fullmatch(digest):
                raise ContractError(f"{key}.{hash_key} is invalid")


def validate_golden(golden: dict[str, Any], thresholds: dict[str, Any]) -> None:
    if golden.get("schema_version") != 1:
        raise ContractError("golden.schema_version must be 1")
    if not isinstance(golden.get("served_model"), str) or not golden["served_model"]:
        raise ContractError("golden.served_model is required")
    datasets = golden.get("datasets")
    expected_specs = thresholds["quality"]["datasets"]
    if not isinstance(datasets, dict) or set(datasets) != set(expected_specs):
        raise ContractError("golden datasets do not match the threshold contract")
    for dataset_key, spec in expected_specs.items():
        dataset = datasets[dataset_key]
        expected_samples = spec["expected_samples"]
        if dataset.get("samples") != expected_samples:
            raise ContractError(f"golden {dataset_key}: unexpected sample count")
        items = dataset.get("items")
        if not isinstance(items, list) or len(items) != expected_samples:
            raise ContractError(f"golden {dataset_key}: malformed item ledger")
        indexes: set[int] = set()
        correct = 0
        for item in items:
            if not isinstance(item, dict):
                raise ContractError(f"golden {dataset_key}: item is not an object")
            index = item.get("index")
            if isinstance(index, bool) or not isinstance(index, int) or index in indexes:
                raise ContractError(f"golden {dataset_key}: invalid index {index!r}")
            indexes.add(index)
            if not isinstance(item.get("sample_id"), str):
                raise ContractError(f"golden {dataset_key} index={index}: invalid sample_id")
            if not isinstance(item.get("target"), str):
                raise ContractError(f"golden {dataset_key} index={index}: invalid target")
            if item.get("acc") not in (0, 1):
                raise ContractError(f"golden {dataset_key} index={index}: invalid acc")
            if not isinstance(item.get("prediction"), str):
                raise ContractError(f"golden {dataset_key} index={index}: invalid prediction")
            prompt_hash = item.get("prompt_sha256")
            if not isinstance(prompt_hash, str) or not HEX64_RE.fullmatch(prompt_hash):
                raise ContractError(f"golden {dataset_key} index={index}: invalid prompt hash")
            correct += item["acc"]
        if indexes != set(range(expected_samples)):
            raise ContractError(f"golden {dataset_key}: indexes are not contiguous")
        if correct != dataset.get("correct") or correct != spec["minimum_correct"]:
            raise ContractError(f"golden {dataset_key}: correct count is inconsistent")
        score = require_number(dataset.get("score"), f"golden {dataset_key}.score")
        if not math.isclose(score, correct / expected_samples, abs_tol=5.1e-5):
            raise ContractError(f"golden {dataset_key}: score is inconsistent")


def load_contracts(threshold_path: Path, golden_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    thresholds = read_json_object(threshold_path)
    validate_thresholds(thresholds)
    golden = read_json_object(golden_path)
    validate_golden(golden, thresholds)
    return thresholds, golden


def normalize_http_origin(value: str) -> str:
    parsed = urlsplit(value)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.netloc
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
    ):
        raise ContractError(
            "base URL must be an HTTP(S) origin without credentials, path, query, or fragment"
        )
    return f"{parsed.scheme}://{parsed.netloc}"


def require_one(root: Path, pattern: str) -> Path:
    matches = sorted(root.glob(pattern))
    if len(matches) != 1:
        raise ContractError(
            f"{root}: expected exactly one {pattern!r}, found {len(matches)}"
        )
    path = matches[0]
    if path.is_symlink() or not path.is_file():
        raise ContractError(f"{path}: artifact must be a regular non-symlink file")
    return path


def canonical_payload(request: dict[str, Any]) -> bytes:
    normalized = dict(request)
    normalized.pop("model", None)
    return (
        json.dumps(normalized, ensure_ascii=False, separators=(",", ":")) + "\n"
    ).encode("utf-8")


def inspect_benchmark_db(
    path: Path,
    expected_model: str,
    performance: dict[str, Any],
) -> dict[str, Any]:
    try:
        connection = sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True)
    except sqlite3.Error as error:
        raise ContractError(f"{path}: cannot open SQLite DB read-only: {error}") from error
    try:
        integrity = connection.execute("PRAGMA integrity_check").fetchone()
        if not integrity or integrity[0] != "ok":
            raise ContractError(f"{path}: SQLite integrity check failed: {integrity}")
        rows = connection.execute(
            "SELECT request, success, prompt_tokens, completion_tokens "
            "FROM result ORDER BY rowid"
        ).fetchall()
    except sqlite3.Error as error:
        raise ContractError(f"{path}: malformed EvalScope DB: {error}") from error
    finally:
        connection.close()

    expected_rows = performance["formal_requests"]
    if len(rows) != expected_rows:
        raise ContractError(f"{path}: expected {expected_rows} rows, found {len(rows)}")
    payloads: list[bytes] = []
    success = 0
    prompt_tokens = 0
    output_tokens = 0
    for row_number, (request_text, row_success, prompt, output) in enumerate(rows, start=1):
        try:
            request = json.loads(request_text)
        except (TypeError, json.JSONDecodeError) as error:
            raise ContractError(f"{path}: row {row_number} request is invalid") from error
        if not isinstance(request, dict) or request.get("model") != expected_model:
            raise ContractError(f"{path}: row {row_number} has the wrong served model")
        payloads.append(canonical_payload(request))
        success += int(row_success or 0)
        prompt_tokens += int(prompt or 0)
        output_tokens += int(output or 0)
    expected_prompt = expected_rows * performance["prompt_tokens_per_request"]
    expected_output = expected_rows * performance["output_tokens_per_request"]
    if success != expected_rows or prompt_tokens != expected_prompt or output_tokens != expected_output:
        raise ContractError(
            f"{path}: rows/success/prompt/output={len(rows)}/{success}/"
            f"{prompt_tokens}/{output_tokens}, expected {expected_rows}/{expected_rows}/"
            f"{expected_prompt}/{expected_output}"
        )
    if len(set(payloads)) != expected_rows:
        raise ContractError(f"{path}: formal payloads are not unique")
    payload_hash = hashlib.sha256(b"".join(payloads)).hexdigest()
    if payload_hash != performance["normalized_payload_sha256"]:
        raise ContractError(
            f"{path}: normalized payload SHA-256 {payload_hash} does not match contract"
        )
    return {
        "rows": len(rows),
        "success": success,
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "unique_payloads": len(set(payloads)),
        "normalized_payload_sha256": payload_hash,
        "sha256": sha256_file(path),
    }


def validate_benchmark_args(
    args: dict[str, Any],
    expected_model: str,
    tokenizer_path: str,
    base_url: str,
    performance: dict[str, Any],
) -> None:
    expected: dict[str, Any] = {
        "model": expected_model,
        "model_id": expected_model,
        "name": expected_model,
        "api": "openai",
        "url": f"{base_url.rstrip('/')}/v1/completions",
        "tokenizer_path": tokenizer_path,
        "no_test_connection": True,
        "number": performance["formal_requests"],
        "parallel": performance["parallel"],
        "warmup_num": float(performance["warmup_requests"]),
        "dataset": "random",
        "min_prompt_length": performance["prompt_tokens_per_request"],
        "max_prompt_length": performance["prompt_tokens_per_request"],
        "prefix_length": 0,
        "min_tokens": performance["output_tokens_per_request"],
        "max_tokens": performance["output_tokens_per_request"],
        "tokenize_prompt": True,
        "temperature": float(performance["temperature"]),
        "seed": performance["seed"],
        "stream": performance["stream"],
        "no_timestamp": True,
    }
    failures = [
        f"{key}={args.get(key)!r}"
        for key, expected_value in expected.items()
        if args.get(key) != expected_value
    ]
    if args.get("extra_args") != {"ignore_eos": performance["ignore_eos"]}:
        failures.append(f"extra_args={args.get('extra_args')!r}")
    if failures:
        raise ContractError("EvalScope benchmark args mismatch: " + ", ".join(failures))


def read_exit_status(path: Path) -> int:
    try:
        text = path.read_text(encoding="utf-8").strip()
        value = int(text)
    except (OSError, ValueError) as error:
        raise ContractError(f"{path}: invalid or missing exit status") from error
    return value


def inspect_performance_run(
    run_root: Path,
    run_number: int,
    run_config: dict[str, Any],
    thresholds: dict[str, Any],
) -> dict[str, Any]:
    failures: list[str] = []
    result: dict[str, Any] = {"run": run_number, "status": "fail", "failures": failures}
    try:
        exit_status = read_exit_status(run_root / "exit-status.txt")
        result["evalscope_exit_status"] = exit_status
        if exit_status != 0:
            raise ContractError(f"EvalScope exited with status {exit_status}")
        args_path = require_one(run_root, "perf256x64/**/benchmark_args.json")
        summary_path = require_one(run_root, "perf256x64/**/benchmark_summary.json")
        percentile_path = require_one(run_root, "perf256x64/**/benchmark_percentile.json")
        db_path = require_one(run_root, "perf256x64/**/benchmark_data.db")
        args = read_json_object(args_path)
        summary = read_json_object(summary_path)
        validate_benchmark_args(
            args,
            run_config["served_model"],
            run_config["tokenizer_path"],
            run_config["base_url"],
            thresholds["performance"],
        )
        db = inspect_benchmark_db(
            db_path, run_config["served_model"], thresholds["performance"]
        )
        expected_summary = {
            "Concurrency": thresholds["performance"]["parallel"],
            "Total Requests": thresholds["performance"]["formal_requests"],
            "Success Requests": thresholds["performance"]["formal_requests"],
            "Failed Requests": 0,
            "Avg Input Tokens": float(
                thresholds["performance"]["prompt_tokens_per_request"]
            ),
            "Avg Output Tokens": float(
                thresholds["performance"]["output_tokens_per_request"]
            ),
        }
        mismatches = [
            f"{key}={summary.get(key)!r}"
            for key, expected in expected_summary.items()
            if summary.get(key) != expected
        ]
        if mismatches:
            raise ContractError("EvalScope summary mismatch: " + ", ".join(mismatches))
        duration = require_number(summary.get("Test Duration (s)"), "Test Duration", minimum=1e-9)
        output_tps = require_number(
            summary.get("Output Throughput (tok/s)"), "Output Throughput", minimum=0.0
        )
        recomputed = db["output_tokens"] / duration
        tolerance = thresholds["performance"][
            "summary_reconciliation_abs_tolerance_tok_s"
        ]
        if abs(output_tps - recomputed) > tolerance:
            raise ContractError(
                f"summary output throughput {output_tps} disagrees with "
                f"{db['output_tokens']}/{duration}={recomputed}"
            )
        for metric in ("TTFT (ms)", "TPOT (ms)", "ITL (ms)", "Avg Latency (s)"):
            require_number(summary.get(metric), metric, minimum=0.0)
        result.update(
            {
                "status": "pass",
                "output_throughput_tok_s": output_tps,
                "recomputed_output_throughput_tok_s": recomputed,
                "test_duration_s": duration,
                "ttft_ms": float(summary["TTFT (ms)"]),
                "tpot_ms": float(summary["TPOT (ms)"]),
                "itl_ms": float(summary["ITL (ms)"]),
                "avg_latency_s": float(summary["Avg Latency (s)"]),
                "db": db,
                "artifacts": {
                    "benchmark_args": str(args_path.relative_to(run_config["run_root"])),
                    "benchmark_args_sha256": sha256_file(args_path),
                    "benchmark_summary": str(summary_path.relative_to(run_config["run_root"])),
                    "benchmark_summary_sha256": sha256_file(summary_path),
                    "benchmark_percentile": str(
                        percentile_path.relative_to(run_config["run_root"])
                    ),
                    "benchmark_percentile_sha256": sha256_file(percentile_path),
                    "benchmark_db": str(db_path.relative_to(run_config["run_root"])),
                },
            }
        )
    except (ContractError, KeyError, OSError, ValueError) as error:
        failures.append(str(error))
    return result


def evaluate_performance_aggregate(
    runs: list[dict[str, Any]], performance: dict[str, Any]
) -> dict[str, Any]:
    failures: list[str] = []
    values = [
        float(run["output_throughput_tok_s"])
        for run in runs
        if run.get("status") == "pass" and "output_throughput_tok_s" in run
    ]
    if len(runs) != performance["repetitions"] or len(values) != performance["repetitions"]:
        failures.append(
            f"expected {performance['repetitions']} valid performance runs, got {len(values)}"
        )
    median = statistics.median(values) if values else 0.0
    mean = statistics.fmean(values) if values else 0.0
    population_cv = statistics.pstdev(values) / mean if len(values) > 1 and mean else 0.0
    minimum = min(values) if values else 0.0
    if median < performance["minimum_median_output_throughput_tok_s"]:
        failures.append(
            f"median output throughput {median:.4f} < "
            f"{performance['minimum_median_output_throughput_tok_s']:.4f} tok/s"
        )
    if minimum < performance["minimum_single_run_output_throughput_tok_s"]:
        failures.append(
            f"minimum output throughput {minimum:.4f} < "
            f"{performance['minimum_single_run_output_throughput_tok_s']:.4f} tok/s"
        )
    if population_cv > performance["maximum_population_cv"]:
        failures.append(
            f"population CV {population_cv:.6f} > {performance['maximum_population_cv']:.6f}"
        )
    return {
        "status": "pass" if not failures else "fail",
        "failures": failures,
        "valid_runs": len(values),
        "output_throughput_values_tok_s": values,
        "median_output_throughput_tok_s": median,
        "mean_output_throughput_tok_s": mean,
        "minimum_output_throughput_tok_s": minimum,
        "population_cv": population_cv,
        "thresholds": {
            "minimum_median_output_throughput_tok_s": performance[
                "minimum_median_output_throughput_tok_s"
            ],
            "minimum_single_run_output_throughput_tok_s": performance[
                "minimum_single_run_output_throughput_tok_s"
            ],
            "maximum_population_cv": performance["maximum_population_cv"],
        },
    }


def parse_prometheus(path: Path, model: str, required: Iterable[str]) -> dict[str, float]:
    names = tuple(required)
    totals = {name: 0.0 for name in names}
    found = {name: False for name in names}
    marker = f'model_name="{model}"'
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise ContractError(f"{path}: cannot read Prometheus snapshot: {error}") from error
    for line in lines:
        if not line or line.startswith("#"):
            continue
        match = PROM_SAMPLE_RE.match(line)
        if not match:
            continue
        metric = match.group("metric")
        if metric not in totals or marker not in (match.group("labels") or ""):
            continue
        value = float(match.group("value"))
        if not math.isfinite(value):
            raise ContractError(f"{path}: {metric} is non-finite")
        totals[metric] += value
        found[metric] = True
    missing = [name for name, present in found.items() if not present]
    if missing:
        raise ContractError(f"{path}: missing counters: {', '.join(missing)}")
    return totals


def evaluate_mtp_counters(
    before: dict[str, float], after: dict[str, float], mtp: dict[str, Any]
) -> dict[str, Any]:
    failures: list[str] = []
    deltas = {name: after[name] - before[name] for name in mtp["required_counters"]}
    if any(value < 0 for value in deltas.values()):
        failures.append("one or more counters decreased during the isolated window")
    drafts = deltas["vllm:spec_decode_num_drafts_total"]
    draft_tokens = deltas["vllm:spec_decode_num_draft_tokens_total"]
    accepted = deltas["vllm:spec_decode_num_accepted_tokens_total"]
    prompt = deltas["vllm:prompt_tokens_total"]
    generated = deltas["vllm:generation_tokens_total"]
    for name, value in deltas.items():
        if not math.isfinite(value) or not math.isclose(value, round(value), abs_tol=1e-6):
            failures.append(f"counter delta {name}={value} is not a finite integer")
    if drafts <= 0:
        failures.append("MTP drafts did not increase")
    if not math.isclose(
        draft_tokens, mtp["num_speculative_tokens"] * drafts, abs_tol=1e-6
    ):
        failures.append(
            f"draft token conservation failed: {draft_tokens} != "
            f"{mtp['num_speculative_tokens']} * {drafts}"
        )
    if accepted < 0 or accepted > draft_tokens:
        failures.append(f"accepted tokens {accepted} are outside [0, {draft_tokens}]")
    if not math.isclose(prompt, mtp["expected_prompt_tokens_per_window"], abs_tol=1e-6):
        failures.append(
            f"prompt-token delta {prompt} != {mtp['expected_prompt_tokens_per_window']}"
        )
    if not math.isclose(
        generated, mtp["expected_generation_tokens_per_window"], abs_tol=1e-6
    ):
        failures.append(
            f"generation-token delta {generated} != "
            f"{mtp['expected_generation_tokens_per_window']}"
        )
    acceptance = accepted / draft_tokens if draft_tokens > 0 else 0.0
    if acceptance < mtp["minimum_exact_acceptance"]:
        failures.append(
            f"exact acceptance {acceptance:.6f} < {mtp['minimum_exact_acceptance']:.6f}"
        )
    returned_per_iter = (
        (generated - mtp["expected_requests_per_window"]) / drafts if drafts > 0 else 0.0
    )
    return {
        "status": "pass" if not failures else "fail",
        "failures": failures,
        "deltas": deltas,
        "exact_acceptance": acceptance,
        "returned_tokens_per_iter": returned_per_iter,
        "minimum_exact_acceptance": mtp["minimum_exact_acceptance"],
    }


def inspect_mtp_run(
    run_root: Path,
    run_number: int,
    run_config: dict[str, Any],
    thresholds: dict[str, Any],
) -> dict[str, Any]:
    failures: list[str] = []
    result: dict[str, Any] = {"run": run_number, "status": "fail", "failures": failures}
    try:
        before_status = read_exit_status(run_root / "metrics-before.exit-status.txt")
        after_status = read_exit_status(run_root / "metrics-after.exit-status.txt")
        if before_status != 0 or after_status != 0:
            raise ContractError(
                f"metrics capture exited with before/after status {before_status}/{after_status}"
            )
        before_path = run_root / "metrics-before.prom"
        after_path = run_root / "metrics-after.prom"
        required = thresholds["mtp"]["required_counters"]
        before = parse_prometheus(before_path, run_config["served_model"], required)
        after = parse_prometheus(after_path, run_config["served_model"], required)
        evaluated = evaluate_mtp_counters(before, after, thresholds["mtp"])
        result.update(evaluated)
        result["artifacts"] = {
            "before": str(before_path.relative_to(run_config["run_root"])),
            "before_sha256": sha256_file(before_path),
            "after": str(after_path.relative_to(run_config["run_root"])),
            "after_sha256": sha256_file(after_path),
        }
    except (ContractError, KeyError, OSError, ValueError) as error:
        failures.append(str(error))
    return result


def canonical_id(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def prompt_signature(row: dict[str, Any]) -> str:
    messages = row.get("messages")
    if not isinstance(messages, list):
        raise ContractError(f"review index={row.get('index')}: messages is not a list")
    prompt: list[dict[str, str]] = []
    for message in messages:
        if not isinstance(message, dict):
            raise ContractError(f"review index={row.get('index')}: invalid message")
        role = message.get("role")
        if role == "assistant":
            continue
        content = message.get("content")
        if not isinstance(role, str) or not isinstance(content, str):
            raise ContractError(f"review index={row.get('index')}: invalid prompt message")
        prompt.append({"role": role, "content": content})
    if not prompt:
        raise ContractError(f"review index={row.get('index')}: prompt is empty")
    encoded = json.dumps(
        prompt, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def parse_review_items(path: Path, expected_samples: int) -> dict[int, dict[str, Any]]:
    rows = read_jsonl(path)
    if len(rows) != expected_samples:
        raise ContractError(f"{path}: expected {expected_samples} reviews, found {len(rows)}")
    items: dict[int, dict[str, Any]] = {}
    for row in rows:
        index = row.get("index")
        if isinstance(index, bool) or not isinstance(index, int) or index in items:
            raise ContractError(f"{path}: invalid or duplicate review index {index!r}")
        try:
            score = row["sample_score"]["score"]
            acc = float(score["value"]["acc"])
        except (KeyError, TypeError, ValueError) as error:
            raise ContractError(f"{path}: review index={index} lacks binary acc") from error
        if acc not in (0.0, 1.0):
            raise ContractError(f"{path}: review index={index} has non-binary acc")
        prediction = score.get("extracted_prediction")
        if prediction is None:
            prediction = ""
        target = row.get("target")
        metadata = row.get("sample_score", {}).get("sample_metadata")
        if (
            not isinstance(prediction, str)
            or not isinstance(target, str)
            or not isinstance(metadata, dict)
            or "id" not in metadata
        ):
            raise ContractError(f"{path}: review index={index} has malformed identity")
        items[index] = {
            "index": index,
            "sample_id": canonical_id(metadata["id"]),
            "target": target,
            "acc": int(acc),
            "prediction": prediction,
            "prompt_sha256": prompt_signature(row),
        }
    if set(items) != set(range(expected_samples)):
        raise ContractError(f"{path}: review indexes are not contiguous")
    return items


def count_prediction_errors(path: Path, expected_samples: int) -> int:
    rows = read_jsonl(path)
    if len(rows) != expected_samples:
        raise ContractError(
            f"{path}: expected {expected_samples} predictions, found {len(rows)}"
        )
    indexes: set[int] = set()
    errors = 0
    for row in rows:
        index = row.get("index")
        if isinstance(index, bool) or not isinstance(index, int) or index in indexes:
            raise ContractError(f"{path}: invalid or duplicate prediction index")
        indexes.add(index)
        model_output = row.get("model_output")
        if not isinstance(model_output, dict) or model_output.get("error") is not None:
            errors += 1
    if indexes != set(range(expected_samples)):
        raise ContractError(f"{path}: prediction indexes are not contiguous")
    return errors


def indented_block(text: str, key: str) -> str:
    match = re.search(
        rf"(?m)^{re.escape(key)}:\s*\n(?P<body>(?:^[ \t]+.*(?:\n|$)|^\s*$)*)",
        text,
    )
    if not match:
        raise ContractError(f"task_config.yaml: missing {key} block")
    return match.group("body")


def require_regex(text: str, pattern: str, label: str, path: Path) -> None:
    if re.search(pattern, text, flags=re.MULTILINE) is None:
        raise ContractError(f"{path}: task config does not prove {label}")


def audit_task_config(
    path: Path,
    dataset_key: str,
    spec: dict[str, Any],
    run_config: dict[str, Any],
    quality: dict[str, Any],
) -> None:
    text = path.read_text(encoding="utf-8")
    generation = indented_block(text, "generation_config")
    checks = (
        (r"^evalscope_version:\s*1\.9\.0\s*$", "EvalScope 1.9.0"),
        (rf"^model:\s*{re.escape(run_config['served_model'])}\s*$", "served model"),
        (rf"^model_id:\s*{re.escape(run_config['served_model'])}\s*$", "model id"),
        (r"^eval_type:\s*openai_api\s*$", "OpenAI API evaluation"),
        (rf"^eval_backend:\s*{quality['eval_backend']}\s*$", "Native backend"),
        (rf"^dataset_hub:\s*{quality['dataset_hub']}\s*$", "ModelScope hub"),
        (rf"^eval_batch_size:\s*{quality['eval_batch_size']}\s*$", "batch size"),
        (rf"^judge_strategy:\s*{quality['judge_strategy']}\s*$", "rule judge"),
        (rf"^limit:\s*{spec['limit']}\s*$", "dataset limit"),
        (rf"^seed:\s*{quality['seed']}\s*$", "top-level seed"),
        (rf"(?m)^datasets:\s*\n-\s*{re.escape(spec['dataset_name'])}\s*$", "dataset"),
        (r"^\s+few_shot_num:\s*0\s*$", "zero-shot"),
        (rf"^\s+-\s*{re.escape(spec['subset'])}\s*$", "subset"),
    )
    for pattern, label in checks:
        require_regex(text, pattern, label, path)
    generation_checks = (
        (rf"^\s+max_tokens:\s*{spec['max_tokens']}\s*$", "max tokens"),
        (r"^\s+temperature:\s*0(?:\.0)?\s*$", "temperature zero"),
        (rf"^\s+seed:\s*{quality['seed']}\s*$", "generation seed"),
        (r"^\s+stream:\s*true\s*$", "streaming"),
        (r"^\s+enable_thinking:\s*false\s*$", "thinking disabled"),
    )
    for pattern, label in generation_checks:
        require_regex(generation, pattern, label, path)
    expected_url = f"{run_config['base_url'].rstrip('/')}/v1"
    require_regex(text, rf"^api_url:\s*{re.escape(expected_url)}\s*$", "API URL", path)
    if dataset_key == "ceval":
        required_prompt = (
            "你是选择题答题器。必须且只能输出一行：答案：A、答案：B、"
            "答案：C 或答案：D。严禁解释。"
        )
        if required_prompt not in text:
            raise ContractError(f"{path}: strict C-Eval system prompt is missing")


def compare_quality_items(
    golden_items: list[dict[str, Any]], candidate: dict[int, dict[str, Any]], dataset: str
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    baseline = {item["index"]: item for item in golden_items}
    if set(baseline) != set(candidate):
        raise ContractError(f"{dataset}: golden/candidate indexes differ")
    deltas: list[dict[str, Any]] = []
    counts = {
        "correct_to_wrong": 0,
        "wrong_to_correct": 0,
        "prediction_changes": 0,
        "prediction_changed_same_score": 0,
    }
    for index in sorted(baseline):
        first = baseline[index]
        second = candidate[index]
        identity_fields = ("sample_id", "target", "prompt_sha256")
        mismatches = [field for field in identity_fields if first[field] != second[field]]
        if mismatches:
            raise ContractError(
                f"{dataset} index={index}: item identity mismatch: {', '.join(mismatches)}"
            )
        prediction_changed = first["prediction"] != second["prediction"]
        if first["acc"] == 1 and second["acc"] == 0:
            change = "correct_to_wrong"
            counts[change] += 1
        elif first["acc"] == 0 and second["acc"] == 1:
            change = "wrong_to_correct"
            counts[change] += 1
        elif prediction_changed:
            change = "prediction_changed_same_score"
            counts[change] += 1
        else:
            change = "unchanged"
        if prediction_changed:
            counts["prediction_changes"] += 1
        deltas.append(
            {
                "dataset": dataset,
                "index": index,
                "sample_id": first["sample_id"],
                "target": first["target"],
                "prompt_sha256": first["prompt_sha256"],
                "golden_acc": first["acc"],
                "candidate_acc": second["acc"],
                "golden_prediction": first["prediction"],
                "candidate_prediction": second["prediction"],
                "change": change,
            }
        )
    return deltas, counts


def inspect_quality_dataset(
    quality_root: Path,
    dataset_key: str,
    run_config: dict[str, Any],
    thresholds: dict[str, Any],
    golden: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    failures: list[str] = []
    result: dict[str, Any] = {"dataset": dataset_key, "status": "fail", "failures": failures}
    deltas: list[dict[str, Any]] = []
    try:
        spec = thresholds["quality"]["datasets"][dataset_key]
        dataset_root = quality_root / spec["directory"]
        exit_status = read_exit_status(quality_root / f"{dataset_key}.exit-status.txt")
        result["evalscope_exit_status"] = exit_status
        if exit_status != 0:
            raise ContractError(f"EvalScope exited with status {exit_status}")
        report_path = require_one(dataset_root, f"reports/*/{spec['report_name']}")
        predictions_path = require_one(
            dataset_root, f"predictions/*/{spec['prediction_name']}"
        )
        reviews_path = require_one(dataset_root, f"reviews/*/{spec['review_name']}")
        config_path = require_one(dataset_root, "configs/task_config.yaml")
        audit_task_config(
            config_path, dataset_key, spec, run_config, thresholds["quality"]
        )
        candidate = parse_review_items(reviews_path, spec["expected_samples"])
        api_errors = count_prediction_errors(predictions_path, spec["expected_samples"])
        report = read_json_object(report_path)
        if report.get("dataset_name") != spec["dataset_name"]:
            raise ContractError(f"{report_path}: wrong dataset_name")
        if report.get("model_name") != run_config["served_model"]:
            raise ContractError(f"{report_path}: wrong model_name")
        try:
            report_score = float(report["score"])
            metric_samples = int(report["metrics"][0]["num"])
            report_samples = int(report["num"])
        except (KeyError, IndexError, TypeError, ValueError) as error:
            raise ContractError(f"{report_path}: malformed aggregate report") from error
        correct = sum(item["acc"] for item in candidate.values())
        exact_score = correct / spec["expected_samples"]
        if metric_samples != spec["expected_samples"] or report_samples != spec["expected_samples"]:
            raise ContractError(f"{report_path}: report sample count mismatch")
        if not math.isclose(report_score, exact_score, abs_tol=5.1e-5):
            raise ContractError(
                f"{report_path}: score {report_score} != {correct}/{spec['expected_samples']}"
            )
        deltas, counts = compare_quality_items(
            golden["datasets"][dataset_key]["items"], candidate, dataset_key
        )
        if api_errors > thresholds["quality"]["maximum_api_errors"]:
            failures.append(f"API errors {api_errors} exceed allowed maximum")
        if correct < spec["minimum_correct"]:
            failures.append(f"correct count {correct} < {spec['minimum_correct']}")
        if counts["correct_to_wrong"] > thresholds["quality"]["maximum_correct_to_wrong"]:
            failures.append(
                f"correct-to-wrong count {counts['correct_to_wrong']} exceeds allowed maximum"
            )
        result.update(
            {
                "status": "pass" if not failures else "fail",
                "samples": spec["expected_samples"],
                "correct": correct,
                "score": exact_score,
                "minimum_correct": spec["minimum_correct"],
                "api_errors": api_errors,
                **counts,
                "generated_text_byte_equality_is_gate": False,
                "artifacts": {
                    "report": str(report_path.relative_to(run_config["run_root"])),
                    "report_sha256": sha256_file(report_path),
                    "predictions": str(
                        predictions_path.relative_to(run_config["run_root"])
                    ),
                    "predictions_sha256": sha256_file(predictions_path),
                    "reviews": str(reviews_path.relative_to(run_config["run_root"])),
                    "reviews_sha256": sha256_file(reviews_path),
                    "task_config": str(config_path.relative_to(run_config["run_root"])),
                    "task_config_sha256": sha256_file(config_path),
                },
            }
        )
    except (ContractError, KeyError, OSError, ValueError) as error:
        failures.append(str(error))
    return result, deltas


def inspect_endpoint(run_root: Path, run_config: dict[str, Any]) -> dict[str, Any]:
    failures: list[str] = []
    result: dict[str, Any] = {"status": "fail", "failures": failures}
    try:
        health_status = read_exit_status(run_root / "preflight/health.exit-status.txt")
        models_status = read_exit_status(run_root / "preflight/models.exit-status.txt")
        if health_status != 0:
            failures.append(f"health request exited with status {health_status}")
        if models_status != 0:
            failures.append(f"models request exited with status {models_status}")
        models_path = run_root / "preflight/models.json"
        models = read_json_object(models_path)
        data = models.get("data")
        if not isinstance(data, list) or not any(
            isinstance(item, dict) and item.get("id") == run_config["served_model"]
            for item in data
        ):
            failures.append(f"/v1/models does not contain {run_config['served_model']}")
        version_path = run_root / "preflight/evalscope-version.txt"
        version = version_path.read_text(encoding="utf-8").strip()
        if version != "evalscope 1.9.0":
            failures.append(f"unexpected EvalScope version output: {version!r}")
        result.update(
            {
                "status": "pass" if not failures else "fail",
                "base_url": run_config["base_url"],
                "served_model": run_config["served_model"],
                "evalscope_version_output": version,
                "models_sha256": sha256_file(models_path),
            }
        )
    except (ContractError, KeyError, OSError, ValueError) as error:
        failures.append(str(error))
    return result


def validate_run_config(
    config: dict[str, Any],
    run_root: Path,
    threshold_path: Path,
    golden_path: Path,
    thresholds: dict[str, Any],
) -> dict[str, Any]:
    required_strings = ("base_url", "served_model", "tokenizer_path", "evalscope_binary")
    for key in required_strings:
        if not isinstance(config.get(key), str) or not config[key]:
            raise ContractError(f"run-config.{key} is required")
    if config.get("schema_version") != 1:
        raise ContractError("run-config.schema_version must be 1")
    if config.get("contract_version") != thresholds["contract_version"]:
        raise ContractError("run-config contract version mismatch")
    if config.get("evalscope_version") != "1.9.0":
        raise ContractError("run-config EvalScope version mismatch")
    if config.get("performance_repetitions") != thresholds["performance"]["repetitions"]:
        raise ContractError("run-config performance repetition mismatch")
    if config.get("mtp") != {
        "method": thresholds["mtp"]["method"],
        "num_speculative_tokens": thresholds["mtp"]["num_speculative_tokens"],
    }:
        raise ContractError("run-config MTP declaration mismatch")
    if config.get("thresholds_sha256") != sha256_file(threshold_path):
        raise ContractError("run-config threshold hash mismatch")
    if config.get("golden_quality_sha256") != sha256_file(golden_path):
        raise ContractError("run-config golden hash mismatch")
    recorded_root = Path(config.get("run_root", "")).resolve()
    if recorded_root != run_root.resolve():
        raise ContractError("run-config root does not match the analyzed root")
    config["run_root"] = run_root.resolve()
    return config


def build_manifest(run_root: Path, excluded_names: set[str]) -> tuple[str, int]:
    rows: list[str] = []
    for path in sorted(run_root.rglob("*")):
        if path.is_symlink():
            raise ContractError(f"manifest refuses symlink artifact: {path}")
        if not path.is_file() or path.name in excluded_names or path.name.endswith(".tmp"):
            continue
        relative = path.relative_to(run_root).as_posix()
        rows.append(f"{sha256_file(path)}  {relative}\n")
    content = "".join(rows)
    atomic_write_text(run_root / "result-manifest.sha256", content)
    return hashlib.sha256(content.encode("utf-8")).hexdigest(), len(rows)


def analyze_bundle(
    run_root: Path,
    threshold_path: Path,
    golden_path: Path,
) -> tuple[dict[str, Any], int]:
    thresholds, golden = load_contracts(threshold_path, golden_path)
    failures: list[str] = []
    try:
        config_path = run_root / "run-config.json"
        config = validate_run_config(
            read_json_object(config_path),
            run_root,
            threshold_path,
            golden_path,
            thresholds,
        )
    except (ContractError, OSError, ValueError) as error:
        config = {
            "run_root": run_root.resolve(),
            "base_url": "unknown",
            "served_model": "unknown",
            "tokenizer_path": "unknown",
        }
        failures.append(f"run_config: {error}")

    endpoint = inspect_endpoint(run_root, config)
    if endpoint["status"] != "pass":
        failures.extend(f"endpoint: {reason}" for reason in endpoint["failures"])

    performance_runs: list[dict[str, Any]] = []
    mtp_runs: list[dict[str, Any]] = []
    for run_number in range(1, thresholds["performance"]["repetitions"] + 1):
        perf_root = run_root / "performance" / f"run-{run_number}"
        performance_result = inspect_performance_run(
            perf_root, run_number, config, thresholds
        )
        performance_runs.append(performance_result)
        if performance_result["status"] != "pass":
            failures.extend(
                f"performance.run-{run_number}: {reason}"
                for reason in performance_result["failures"]
            )
        mtp_result = inspect_mtp_run(perf_root, run_number, config, thresholds)
        mtp_runs.append(mtp_result)
        if mtp_result["status"] != "pass":
            failures.extend(
                f"mtp.run-{run_number}: {reason}" for reason in mtp_result["failures"]
            )
    performance_aggregate = evaluate_performance_aggregate(
        performance_runs, thresholds["performance"]
    )
    if performance_aggregate["status"] != "pass":
        failures.extend(
            f"performance.aggregate: {reason}"
            for reason in performance_aggregate["failures"]
        )

    quality_results: dict[str, Any] = {}
    quality_deltas: list[dict[str, Any]] = []
    for dataset_key in ("arc", "ceval"):
        dataset_result, deltas = inspect_quality_dataset(
            run_root / "quality", dataset_key, config, thresholds, golden
        )
        quality_results[dataset_key] = dataset_result
        quality_deltas.extend(deltas)
        if dataset_result["status"] != "pass":
            failures.extend(
                f"quality.{dataset_key}: {reason}" for reason in dataset_result["failures"]
            )
    quality_status = (
        "pass" if all(result["status"] == "pass" for result in quality_results.values()) else "fail"
    )

    atomic_write_json(run_root / "quality-item-deltas.json", quality_deltas)
    manifest_sha = ""
    manifest_count = 0
    try:
        manifest_sha, manifest_count = build_manifest(
            run_root,
            {"acceptance-summary.json", "result-manifest.sha256"},
        )
    except ContractError as error:
        failures.append(f"manifest: {error}")

    failures = list(dict.fromkeys(failures))
    status = "pass" if not failures else "fail"
    summary = {
        "schema_version": 1,
        "kind": "intel_xpu_vllm_release_acceptance",
        "generated_at_utc": utc_now(),
        "status": status,
        "failure_reasons": failures,
        "contract": {
            "version": thresholds["contract_version"],
            "thresholds": str(threshold_path.resolve()),
            "thresholds_sha256": sha256_file(threshold_path),
            "golden_quality": str(golden_path.resolve()),
            "golden_quality_sha256": sha256_file(golden_path),
            "scope_warning": (
                "The fixed 39-item quality canary and single-concurrency 256-to-64 "
                "performance workload do not constitute a full production qualification."
            ),
        },
        "endpoint": endpoint,
        "performance": {
            "status": performance_aggregate["status"],
            "runs": performance_runs,
            "aggregate": performance_aggregate,
        },
        "mtp": {
            "status": "pass" if all(run["status"] == "pass" for run in mtp_runs) else "fail",
            "method": "mtp",
            "num_speculative_tokens": 2,
            "counter_semantics": "exact Prometheus deltas; not EvalScope approximate acceptance",
            "runs": mtp_runs,
        },
        "quality": {
            "status": quality_status,
            "generated_text_byte_equality_is_gate": False,
            "datasets": quality_results,
            "item_deltas": "quality-item-deltas.json",
        },
        "evidence_manifest": {
            "path": "result-manifest.sha256",
            "entries": manifest_count,
            "sha256": manifest_sha,
            "excludes": ["acceptance-summary.json", "result-manifest.sha256"],
        },
    }
    atomic_write_json(run_root / "acceptance-summary.json", summary)
    return summary, 0 if status == "pass" else 1


def make_run_config(args: argparse.Namespace) -> int:
    thresholds, _ = load_contracts(args.thresholds, args.golden)
    evalscope_binary = args.evalscope_binary.resolve()
    if not evalscope_binary.is_file():
        raise ContractError(f"EvalScope binary does not exist: {evalscope_binary}")
    run_root = args.run_root.resolve()
    config = {
        "schema_version": 1,
        "kind": "intel_xpu_vllm_acceptance_run_config",
        "created_at_utc": utc_now(),
        "contract_version": thresholds["contract_version"],
        "evalscope_version": thresholds["framework"]["version"],
        "evalscope_binary": str(evalscope_binary),
        "evalscope_binary_sha256": sha256_file(evalscope_binary),
        "base_url": normalize_http_origin(args.base_url),
        "served_model": args.model,
        "tokenizer_path": str(args.tokenizer_path.resolve()),
        "run_root": str(run_root),
        "performance_repetitions": thresholds["performance"]["repetitions"],
        "mtp": {
            "method": thresholds["mtp"]["method"],
            "num_speculative_tokens": thresholds["mtp"]["num_speculative_tokens"],
        },
        "thresholds_sha256": sha256_file(args.thresholds),
        "golden_quality_sha256": sha256_file(args.golden),
        "modelscope_cache": str(args.modelscope_cache.resolve()),
        "evalscope_cache": str(args.evalscope_cache.resolve()),
        "secrets_recorded": False,
    }
    atomic_write_json(run_root / "run-config.json", config)
    return 0


def check_models(path: Path, model: str) -> int:
    models = read_json_object(path)
    data = models.get("data")
    if not isinstance(data, list) or not any(
        isinstance(item, dict) and item.get("id") == model for item in data
    ):
        raise ContractError(f"{path}: /v1/models does not contain {model}")
    return 0


def run_selftest(thresholds: dict[str, Any], golden: dict[str, Any]) -> dict[str, Any]:
    checks: dict[str, bool] = {}
    good_runs = [
        {"status": "pass", "output_throughput_tok_s": value}
        for value in (28.2431, 28.3538, 28.2985)
    ]
    checks["stable_performance_passes"] = (
        evaluate_performance_aggregate(good_runs, thresholds["performance"])["status"]
        == "pass"
    )
    bad_runs = [
        {"status": "pass", "output_throughput_tok_s": value}
        for value in (20.0, 28.3, 28.4)
    ]
    checks["slow_or_unstable_performance_fails"] = (
        evaluate_performance_aggregate(bad_runs, thresholds["performance"])["status"]
        == "fail"
    )
    zero = {name: 0.0 for name in thresholds["mtp"]["required_counters"]}
    good_after = {
        "vllm:spec_decode_num_drafts_total": 578.0,
        "vllm:spec_decode_num_draft_tokens_total": 1156.0,
        "vllm:spec_decode_num_accepted_tokens_total": 821.0,
        "vllm:prompt_tokens_total": 5632.0,
        "vllm:generation_tokens_total": 1408.0,
    }
    checks["mtp_conservation_passes"] = (
        evaluate_mtp_counters(zero, good_after, thresholds["mtp"])["status"] == "pass"
    )
    bad_after = dict(good_after)
    bad_after["vllm:spec_decode_num_draft_tokens_total"] = 1155.0
    checks["mtp_conservation_failure_is_rejected"] = (
        evaluate_mtp_counters(zero, bad_after, thresholds["mtp"])["status"] == "fail"
    )
    for dataset_key in ("arc", "ceval"):
        baseline_items = golden["datasets"][dataset_key]["items"]
        candidate = {item["index"]: dict(item) for item in baseline_items}
        _, counts = compare_quality_items(baseline_items, candidate, dataset_key)
        checks[f"{dataset_key}_golden_identity_passes"] = counts["correct_to_wrong"] == 0
        first_correct = next(item for item in candidate.values() if item["acc"] == 1)
        first_correct["acc"] = 0
        _, changed = compare_quality_items(baseline_items, candidate, dataset_key)
        checks[f"{dataset_key}_correct_to_wrong_detected"] = (
            changed["correct_to_wrong"] == 1
        )
    status = "pass" if all(checks.values()) else "fail"
    return {"status": status, "checks": checks}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate-config", help="validate frozen JSON assets")
    validate.add_argument("--thresholds", type=Path, required=True)
    validate.add_argument("--golden", type=Path, required=True)

    selftest = subparsers.add_parser("selftest", help="run deterministic offline checks")
    selftest.add_argument("--thresholds", type=Path, required=True)
    selftest.add_argument("--golden", type=Path, required=True)

    models = subparsers.add_parser("check-models", help="check the served model alias")
    models.add_argument("--path", type=Path, required=True)
    models.add_argument("--model", required=True)

    config = subparsers.add_parser("make-run-config", help="write a non-secret run config")
    config.add_argument("--run-root", type=Path, required=True)
    config.add_argument("--thresholds", type=Path, required=True)
    config.add_argument("--golden", type=Path, required=True)
    config.add_argument("--evalscope-binary", type=Path, required=True)
    config.add_argument("--base-url", required=True)
    config.add_argument("--model", required=True)
    config.add_argument("--tokenizer-path", type=Path, required=True)
    config.add_argument("--modelscope-cache", type=Path, required=True)
    config.add_argument("--evalscope-cache", type=Path, required=True)

    analyze = subparsers.add_parser("analyze", help="analyze a saved acceptance bundle")
    analyze.add_argument("--run-root", type=Path, required=True)
    analyze.add_argument("--thresholds", type=Path, required=True)
    analyze.add_argument("--golden", type=Path, required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        if args.command == "validate-config":
            thresholds, golden = load_contracts(args.thresholds, args.golden)
            print(
                json.dumps(
                    {
                        "status": "pass",
                        "contract_version": thresholds["contract_version"],
                        "quality_items": sum(
                            dataset["samples"] for dataset in golden["datasets"].values()
                        ),
                    },
                    ensure_ascii=False,
                )
            )
            return 0
        if args.command == "selftest":
            thresholds, golden = load_contracts(args.thresholds, args.golden)
            result = run_selftest(thresholds, golden)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0 if result["status"] == "pass" else 1
        if args.command == "check-models":
            return check_models(args.path, args.model)
        if args.command == "make-run-config":
            return make_run_config(args)
        if args.command == "analyze":
            summary, exit_status = analyze_bundle(
                args.run_root.resolve(), args.thresholds.resolve(), args.golden.resolve()
            )
            print(json.dumps({"status": summary["status"], "summary": str(args.run_root / "acceptance-summary.json")}, ensure_ascii=False))
            return exit_status
    except (ContractError, OSError, ValueError) as error:
        print(f"acceptance analyzer failed: {error}", file=sys.stderr)
        return 2
    raise AssertionError("unreachable")


if __name__ == "__main__":
    raise SystemExit(main())
