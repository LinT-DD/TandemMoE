#!/usr/bin/env python3
"""Calibrate and autotune a portable TandemMoE device profile."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import os
from pathlib import Path
import shlex
import statistics
import subprocess
import sys
from typing import Any

from tandem_device_profile import (
    DEVICE_PROFILE_FORMAT,
    collect_hardware_fingerprint,
    write_device_profile,
)
from tandem_policy import parse_cpu_infer_threads, resolve_cpu_infer_threads


PROJECT_DIR = Path(__file__).resolve().parent


def parse_int_list(value: str) -> list[int]:
    result = []
    for item in value.split(","):
        item = item.strip()
        if item:
            result.append(int(item))
    if not result:
        raise argparse.ArgumentTypeError("at least one integer is required")
    return result


def run_command(
    command: list[str],
    *,
    environment: dict[str, str],
    log_path: Path,
    dry_run: bool,
) -> None:
    print(f"$ {shlex.join(command)}", flush=True)
    if dry_run:
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as handle:
        process = subprocess.Popen(
            command,
            cwd=PROJECT_DIR,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="")
            handle.write(line)
        returncode = process.wait()
    if returncode:
        raise RuntimeError(
            f"calibration command failed with code {returncode}: {log_path}"
        )


def common_runtime_args(args: argparse.Namespace) -> list[str]:
    command = [
        "--model_path",
        str(Path(args.model_path).resolve()),
        "--gguf_path",
        str(Path(args.gguf_path).resolve()),
        "--cpu_infer_threads",
        str(args.cpu_infer_threads),
        "--decode_main_cpu",
        str(args.decode_main_cpu),
        "--memory_ratio",
        str(args.memory_ratio),
        "--gpu_memory_reserve_gb",
        str(args.gpu_memory_reserve_gb),
        "--gpu_memory_reserve_ratio",
        str(args.gpu_memory_reserve_ratio),
        "--greedy_decode",
        "--ignore_eos",
        "--no-stream_output",
        "--decode_loop_fastpath",
    ]
    if args.mtbench_path:
        command.extend(
            ["--mtbench_path", str(Path(args.mtbench_path).resolve())]
        )
    return command


def read_mode_rate(summary_path: Path, mode: str) -> float:
    with summary_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    values = [
        float(row["decode_rate_mean_tps"])
        for row in rows
        if row["mode"] == mode and row.get("decode_rate_mean_tps")
    ]
    if not values:
        raise RuntimeError(f"no successful {mode} rows in {summary_path}")
    return statistics.fmean(values)


def validate_benchmark_cases(
    output_dir: Path,
    *,
    modes: list[str],
    tokens: list[int],
    repeats: int,
) -> None:
    raw_path = output_dir / "benchmark_compare.csv"
    with raw_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    successful = {
        (
            str(row["mode"]),
            int(row["max_new_tokens"]),
            int(row["repeat"]),
        )
        for row in rows
        if int(row.get("returncode") or -1) == 0
        and row.get("decode_eval_rate_tps")
    }
    expected = {
        (mode, int(length), repeat)
        for mode in modes
        for length in tokens
        for repeat in range(1, repeats + 1)
    }
    missing = sorted(expected - successful)
    if missing:
        preview = ", ".join(
            f"{mode}/tokens={length}/repeat={repeat}"
            for mode, length, repeat in missing[:8]
        )
        if len(missing) > 8:
            preview += f", ... ({len(missing)} missing)"
        raise RuntimeError(f"incomplete benchmark in {raw_path}: {preview}")


def read_tandem_score(
    output_dir: Path,
    *,
    expected_length_count: int | None = None,
) -> tuple[float, float]:
    overall_path = output_dir / "benchmark_overall.csv"
    with overall_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    row = next(
        (
            item
            for item in rows
            if item["mode"] == "tandem_auto"
        ),
        None,
    )
    if row is None:
        raise RuntimeError(f"tandem_auto result missing from {overall_path}")
    if (
        expected_length_count is not None
        and int(row["length_count"]) != expected_length_count
    ):
        raise RuntimeError(
            f"incomplete tandem_auto score in {overall_path}: "
            f"length_count={row['length_count']} expected={expected_length_count}"
        )
    geometric = float(row["geometric_mean_speedup"])
    minimum = float(row["minimum_speedup"])
    if not (
        math.isfinite(geometric)
        and geometric > 0
        and math.isfinite(minimum)
        and minimum > 0
    ):
        raise RuntimeError(
            f"invalid tandem_auto score in {overall_path}: "
            f"geometric={geometric} minimum={minimum}"
        )
    return geometric, minimum


def gpu_slot_candidates(maximum_slots: int, minimum_slots: int) -> list[int]:
    if minimum_slots < 1:
        raise ValueError("minimum_slots must be positive")
    if maximum_slots < minimum_slots:
        raise ValueError(
            f"maximum_slots={maximum_slots} is below minimum_slots={minimum_slots}"
        )
    return sorted(
        {
            max(
                minimum_slots,
                min(maximum_slots, value),
            )
            for value in (
                maximum_slots,
                math.floor(maximum_slots * 0.95),
                math.floor(maximum_slots * 0.90),
            )
        },
        reverse=True,
    )


def select_contiguous_static_threshold(
    records: list[dict[str, float | int]],
) -> int:
    threshold = 0
    for record in sorted(records, key=lambda item: int(item["tokens"])):
        if float(record["static_tps"]) < float(record["dynamic_tps"]):
            break
        threshold = int(record["tokens"])
    return threshold


def resolve_model_metadata(
    capacity: dict[str, Any],
    *,
    packed_store: Path,
    model_path: Path,
) -> dict[str, Any]:
    sources: list[dict[str, Any]] = []
    capacity_model = (capacity.get("packed_store") or {}).get("model") or {}
    if isinstance(capacity_model, dict):
        sources.append(capacity_model)

    manifest_path = packed_store / "manifest.json"
    if manifest_path.exists():
        with manifest_path.open(encoding="utf-8") as handle:
            manifest = json.load(handle)
        manifest_model = manifest.get("model") or {}
        if isinstance(manifest_model, dict):
            sources.append(manifest_model)

    config_path = model_path / "config.json"
    if config_path.exists():
        with config_path.open(encoding="utf-8") as handle:
            config = json.load(handle)
        if isinstance(config, dict):
            sources.append(config)

    def first_value(*keys: str) -> Any:
        for source in sources:
            for key in keys:
                value = source.get(key)
                if value is not None:
                    return value
        return None

    architectures = first_value("architectures")
    architecture = first_value("architecture")
    if architecture is None and isinstance(architectures, list) and architectures:
        architecture = architectures[0]
    if architecture is None:
        architecture = first_value("model_type")
    num_layers = int(first_value("num_layers", "num_hidden_layers") or 0)
    num_experts_per_layer = int(
        first_value(
            "num_experts_per_layer",
            "num_local_experts",
            "n_routed_experts",
            "num_experts",
        )
        or 0
    )
    if num_layers < 1 or num_experts_per_layer < 1:
        raise RuntimeError(
            "unable to determine model topology from capacity report, "
            f"{manifest_path}, or {config_path}"
        )
    return {
        "architecture": architecture,
        "num_layers": num_layers,
        "num_experts_per_layer": num_experts_per_layer,
        "total_experts": num_layers * num_experts_per_layer,
    }


def select_cpu_threads(
    args: argparse.Namespace,
    environment: dict[str, str],
    output_root: Path,
) -> tuple[int, list[dict[str, Any]]]:
    automatic = int(resolve_cpu_infer_threads("auto"))
    if args.cpu_thread_candidates:
        candidates = sorted(set(args.cpu_thread_candidates))
    else:
        candidates = sorted(set([max(2, automatic // 2), automatic]))
    if not args.tune_cpu_threads or len(candidates) == 1:
        return automatic if not args.cpu_thread_candidates else candidates[-1], []

    records = []
    for threads in candidates:
        case_dir = output_root / "cpu_thread_tuning" / f"threads_{threads}"
        command = [
            args.python,
            str(PROJECT_DIR / "benchmark_compare.py"),
            "--model_path",
            str(Path(args.model_path).resolve()),
            "--gguf_path",
            str(Path(args.gguf_path).resolve()),
            "--modes",
            "tandem_cpu",
            "--tokens",
            str(args.cpu_tune_tokens),
            "--num_samples",
            str(args.tune_num_samples),
            "--sample_offset",
            str(args.profile_sample_offset),
            "--repeats",
            str(args.tune_repeats),
            "--cpu_infer_threads",
            str(threads),
            "--decode_main_cpu",
            str(args.decode_main_cpu),
            "--greedy_decode",
            "--ignore_eos",
            "--no-stream_output",
            "--decode_loop_fastpath",
            "--out_dir",
            str(case_dir),
            "--continue_on_error",
        ]
        if args.mtbench_path:
            command.extend(
                ["--mtbench_path", str(Path(args.mtbench_path).resolve())]
            )
        run_command(
            command,
            environment=environment,
            log_path=case_dir / "driver.log",
            dry_run=args.dry_run,
        )
        if args.dry_run:
            continue
        try:
            validate_benchmark_cases(
                case_dir,
                modes=["tandem_cpu"],
                tokens=[args.cpu_tune_tokens],
                repeats=args.tune_repeats,
            )
            rate = read_mode_rate(
                case_dir / "benchmark_summary.csv",
                "tandem_cpu",
            )
        except (OSError, ValueError, RuntimeError) as exc:
            records.append(
                {
                    "cpu_infer_threads": threads,
                    "status": "failed",
                    "error": str(exc),
                }
            )
            print(
                f"CPU thread candidate {threads} failed: {exc}",
                flush=True,
            )
            continue
        records.append(
            {
                "cpu_infer_threads": threads,
                "decode_rate_tps": rate,
                "status": "success",
            }
        )
    if args.dry_run:
        return automatic, records
    successful = [
        record for record in records if record.get("status") == "success"
    ]
    if not successful:
        raise RuntimeError("all CPUInfer thread candidates failed")
    best = max(successful, key=lambda item: item["decode_rate_tps"])
    return int(best["cpu_infer_threads"]), records


def benchmark_candidate(
    args: argparse.Namespace,
    environment: dict[str, str],
    output_dir: Path,
    *,
    performance_profile: Path,
    decode_heat: Path,
    packed_store: Path,
    runtime: dict[str, Any],
) -> tuple[float, float]:
    command = [
        args.python,
        str(PROJECT_DIR / "benchmark_compare.py"),
        "--model_path",
        str(Path(args.model_path).resolve()),
        "--gguf_path",
        str(Path(args.gguf_path).resolve()),
        "--performance_model_path",
        str(performance_profile),
        "--decode_heat_path",
        str(decode_heat),
        "--marlin_packed_store",
        str(packed_store),
        "--modes",
        "baseline,tandem_auto",
        "--tokens",
        ",".join(map(str, args.tune_tokens)),
        "--num_samples",
        str(args.tune_num_samples),
        "--sample_offset",
        str(args.eval_sample_offset),
        "--repeats",
        str(args.tune_repeats),
        "--cpu_infer_threads",
        str(args.cpu_infer_threads),
        "--decode_main_cpu",
        str(args.decode_main_cpu),
        "--cache_size",
        "auto",
        "--gpu_expert_slots",
        str(runtime["gpu_expert_slots"]),
        "--memory_ratio",
        str(args.memory_ratio),
        "--gpu_memory_reserve_gb",
        str(args.gpu_memory_reserve_gb),
        "--gpu_memory_reserve_ratio",
        str(args.gpu_memory_reserve_ratio),
        "--tandem_lookahead_layers",
        str(runtime["tandem_lookahead_layers"]),
        "--tandem_decision_interval",
        str(runtime["tandem_decision_interval"]),
        "--transfer_chunks",
        str(runtime["transfer_chunks"]),
        "--tandem_short_request_static_tokens",
        str(runtime["tandem_short_request_static_tokens"]),
        "--eager_tandem_materialize",
        "--greedy_decode",
        "--ignore_eos",
        "--no-stream_output",
        "--decode_loop_fastpath",
        "--out_dir",
        str(output_dir),
        "--continue_on_error",
    ]
    if args.mtbench_path:
        command.extend(
            ["--mtbench_path", str(Path(args.mtbench_path).resolve())]
        )
    run_command(
        command,
        environment=environment,
        log_path=output_dir / "driver.log",
        dry_run=args.dry_run,
    )
    if args.dry_run:
        return 0.0, 0.0
    validate_benchmark_cases(
        output_dir,
        modes=["baseline", "tandem_auto"],
        tokens=args.tune_tokens,
        repeats=args.tune_repeats,
    )
    return read_tandem_score(
        output_dir,
        expected_length_count=len(set(args.tune_tokens)),
    )


def coordinate_autotune(
    args: argparse.Namespace,
    environment: dict[str, str],
    output_root: Path,
    *,
    performance_profile: Path,
    decode_heat: Path,
    packed_store: Path,
    maximum_slots: int,
    minimum_slots: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    runtime = {
        "gpu_expert_slots": maximum_slots,
        "tandem_lookahead_layers": 3,
        "tandem_decision_interval": 12,
        "transfer_chunks": 3,
        "tandem_short_request_static_tokens": 0,
    }
    records = []
    dimensions = [
        (
            "gpu_expert_slots",
            gpu_slot_candidates(maximum_slots, minimum_slots),
        ),
        ("tandem_lookahead_layers", [1, 2, 3]),
        ("tandem_decision_interval", [8, 12, 16]),
        ("transfer_chunks", [1, 2, 3]),
    ]
    for key, values in dimensions:
        best_value = runtime[key]
        best_score = None
        for value in values:
            candidate = dict(runtime)
            candidate[key] = value
            case_dir = output_root / "autotune" / key / str(value)
            try:
                geometric, minimum = benchmark_candidate(
                    args,
                    environment,
                    case_dir,
                    performance_profile=performance_profile,
                    decode_heat=decode_heat,
                    packed_store=packed_store,
                    runtime=candidate,
                )
            except (OSError, ValueError, RuntimeError) as exc:
                records.append(
                    {
                        "dimension": key,
                        "value": value,
                        "status": "failed",
                        "error": str(exc),
                    }
                )
                print(
                    f"Autotune candidate {key}={value} failed: {exc}",
                    flush=True,
                )
                continue
            score = geometric * 0.75 + minimum * 0.25
            record = {
                "dimension": key,
                "value": value,
                "geometric_mean_speedup": geometric,
                "minimum_speedup": minimum,
                "score": score,
                "status": "success",
            }
            records.append(record)
            if best_score is None or score > best_score:
                best_score = score
                best_value = value
        if best_score is None and not args.dry_run:
            print(
                f"All candidates for {key} failed; keeping {key}={best_value}",
                flush=True,
            )
        runtime[key] = best_value
    return runtime, records


def tune_short_request_threshold(
    args: argparse.Namespace,
    environment: dict[str, str],
    output_root: Path,
    *,
    performance_profile: Path,
    decode_heat: Path,
    packed_store: Path,
    runtime: dict[str, Any],
) -> tuple[int, list[dict[str, Any]]]:
    output_dir = output_root / "autotune" / "static_dynamic_threshold"
    command = [
        args.python,
        str(PROJECT_DIR / "benchmark_compare.py"),
        "--model_path",
        str(Path(args.model_path).resolve()),
        "--gguf_path",
        str(Path(args.gguf_path).resolve()),
        "--performance_model_path",
        str(performance_profile),
        "--decode_heat_path",
        str(decode_heat),
        "--marlin_packed_store",
        str(packed_store),
        "--modes",
        "tandem_static,tandem_dynamic",
        "--tokens",
        ",".join(map(str, args.tune_tokens)),
        "--num_samples",
        str(args.tune_num_samples),
        "--sample_offset",
        str(args.eval_sample_offset),
        "--repeats",
        str(args.tune_repeats),
        "--cpu_infer_threads",
        str(args.cpu_infer_threads),
        "--decode_main_cpu",
        str(args.decode_main_cpu),
        "--gpu_expert_slots",
        str(runtime["gpu_expert_slots"]),
        "--tandem_lookahead_layers",
        str(runtime["tandem_lookahead_layers"]),
        "--tandem_decision_interval",
        str(runtime["tandem_decision_interval"]),
        "--transfer_chunks",
        str(runtime["transfer_chunks"]),
        "--eager_tandem_materialize",
        "--greedy_decode",
        "--ignore_eos",
        "--no-stream_output",
        "--decode_loop_fastpath",
        "--out_dir",
        str(output_dir),
        "--continue_on_error",
    ]
    if args.mtbench_path:
        command.extend(
            ["--mtbench_path", str(Path(args.mtbench_path).resolve())]
        )
    run_command(
        command,
        environment=environment,
        log_path=output_dir / "driver.log",
        dry_run=args.dry_run,
    )
    if args.dry_run:
        return int(runtime["tandem_short_request_static_tokens"]), []

    validate_benchmark_cases(
        output_dir,
        modes=["tandem_static", "tandem_dynamic"],
        tokens=args.tune_tokens,
        repeats=args.tune_repeats,
    )
    with (output_dir / "benchmark_summary.csv").open(
        newline="",
        encoding="utf-8",
    ) as handle:
        rows = list(csv.DictReader(handle))
    by_length: dict[int, dict[str, float]] = {}
    for row in rows:
        by_length.setdefault(int(row["max_new_tokens"]), {})[row["mode"]] = float(
            row["decode_rate_mean_tps"]
        )
    records = []
    for length in sorted(by_length):
        rates = by_length[length]
        static_rate = rates.get("tandem_static")
        dynamic_rate = rates.get("tandem_dynamic")
        if static_rate is None or dynamic_rate is None:
            continue
        records.append(
            {
                "tokens": length,
                "static_tps": static_rate,
                "dynamic_tps": dynamic_rate,
            }
        )
    return select_contiguous_static_threshold(records), records


def relative_to_profile(path: Path, profile_path: Path) -> str:
    return os.path.relpath(path.resolve(), profile_path.parent.resolve())


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Calibrate hardware-specific TandemMoE artifacts and runtime settings"
    )
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--gguf_path", required=True)
    parser.add_argument("--packed_store", required=True)
    parser.add_argument("--output_dir", default="tandem_calibration")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--mtbench_path", default=None)
    parser.add_argument(
        "--cpu_infer_threads",
        type=parse_cpu_infer_threads,
        default="auto",
        help="Initial CPUInfer thread choice; auto may be tuned",
    )
    parser.add_argument(
        "--cpu_thread_candidates",
        type=parse_int_list,
        default=None,
    )
    parser.add_argument(
        "--tune_cpu_threads",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--cpu_tune_tokens", type=int, default=64)
    parser.add_argument("--decode_main_cpu", default="auto")
    parser.add_argument("--profile_tokens", type=int, default=128)
    parser.add_argument("--profile_num_samples", type=int, default=16)
    parser.add_argument("--profile_sample_offset", type=int, default=0)
    parser.add_argument("--eval_sample_offset", type=int, default=16)
    parser.add_argument(
        "--tune_tokens",
        type=parse_int_list,
        default=parse_int_list("32,128,512,640"),
    )
    parser.add_argument("--tune_num_samples", type=int, default=1)
    parser.add_argument("--tune_repeats", type=int, default=1)
    parser.add_argument(
        "--autotune",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--memory_ratio", type=float, default=1.0)
    parser.add_argument("--gpu_memory_reserve_gb", type=float, default=0.75)
    parser.add_argument("--gpu_memory_reserve_ratio", type=float, default=0.05)
    parser.add_argument("--transfer_samples", type=int, default=8)
    parser.add_argument("--transfer_warmup", type=int, default=2)
    parser.add_argument("--transfer_repeats", type=int, default=8)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument(
        "--allow_dataset_network",
        action="store_true",
    )
    args = parser.parse_args()

    output_root = Path(args.output_dir).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    packed_store = Path(args.packed_store).resolve()
    decode_heat = output_root / "decode_heat.json"
    cpu_profile = output_root / "performance_cpu_runtime.json"
    runtime_profile = output_root / "performance_runtime.json"
    performance_profile = output_root / "performance_staged.json"
    capacity_report = output_root / "capacity.json"
    device_profile_path = output_root / "tandem_device_profile.json"

    environment = dict(os.environ)
    if not args.allow_dataset_network:
        environment.setdefault("HF_DATASETS_OFFLINE", "1")
        environment.setdefault("TRANSFORMERS_OFFLINE", "1")
    environment.setdefault("CUDA_VISIBLE_DEVICES", "0")

    requested_threads = args.cpu_infer_threads
    if requested_threads == "auto":
        selected_threads, thread_records = select_cpu_threads(
            args,
            environment,
            output_root,
        )
    else:
        selected_threads = int(resolve_cpu_infer_threads(requested_threads))
        thread_records = []
    args.cpu_infer_threads = selected_threads
    print(f"Selected CPUInfer threads: {selected_threads}")

    cpu_command = [
        args.python,
        str(PROJECT_DIR / "run_tandem.py"),
        *common_runtime_args(args),
        "--tandem_mode",
        "cpu",
        "--use_tandem_scheduler",
        "--enable_cpu_tandem_runtime",
        "--tandem_decision_interval",
        "1",
        "--max_new_tokens",
        str(args.profile_tokens),
        "--num_samples",
        str(args.profile_num_samples),
        "--sample_offset",
        str(args.profile_sample_offset),
        "--save_decode_heat_path",
        str(decode_heat),
        "--save_runtime_performance_path",
        str(cpu_profile),
    ]
    if args.force or not (decode_heat.exists() and cpu_profile.exists()):
        run_command(
            cpu_command,
            environment=environment,
            log_path=output_root / "cpu_profile.log",
            dry_run=args.dry_run,
        )

    manifest_path = packed_store / "manifest.json"
    build_command = [
        args.python,
        str(PROJECT_DIR / "run_tandem.py"),
        *common_runtime_args(args),
        "--tandem_mode",
        "static",
        "--performance_model_path",
        str(cpu_profile),
        "--decode_heat_path",
        str(decode_heat),
        "--cache_size",
        "1",
        "--marlin_packed_store",
        str(packed_store),
        "--build_marlin_packed_store",
    ]
    if args.force or not manifest_path.exists():
        run_command(
            build_command,
            environment=environment,
            log_path=output_root / "packed_store_build.log",
            dry_run=args.dry_run,
        )

    gpu_command = [
        args.python,
        str(PROJECT_DIR / "run_tandem.py"),
        *common_runtime_args(args),
        "--tandem_mode",
        "static",
        "--performance_model_path",
        str(cpu_profile),
        "--decode_heat_path",
        str(decode_heat),
        "--marlin_packed_store",
        str(packed_store),
        "--gpu_expert_slots",
        "auto",
        "--eager_tandem_materialize",
        "--max_new_tokens",
        str(args.profile_tokens),
        "--num_samples",
        str(args.profile_num_samples),
        "--sample_offset",
        str(args.profile_sample_offset),
        "--save_runtime_performance_path",
        str(runtime_profile),
        "--save_capacity_report",
        str(capacity_report),
    ]
    if args.force or not (runtime_profile.exists() and capacity_report.exists()):
        run_command(
            gpu_command,
            environment=environment,
            log_path=output_root / "gpu_profile.log",
            dry_run=args.dry_run,
        )

    transfer_command = [
        args.python,
        str(PROJECT_DIR / "profile_packed_transfer.py"),
        "--packed_store",
        str(packed_store),
        "--input_profile",
        str(runtime_profile),
        "--output_profile",
        str(performance_profile),
        "--samples",
        str(args.transfer_samples),
        "--warmup",
        str(args.transfer_warmup),
        "--repeats",
        str(args.transfer_repeats),
    ]
    if args.force or not performance_profile.exists():
        run_command(
            transfer_command,
            environment=environment,
            log_path=output_root / "transfer_profile.log",
            dry_run=args.dry_run,
        )

    if args.dry_run:
        print("Dry run complete; no device profile was written.")
        return 0

    with capacity_report.open(encoding="utf-8") as handle:
        capacity = json.load(handle)
    if not isinstance(capacity, dict):
        raise RuntimeError(f"capacity report must be a JSON object: {capacity_report}")
    try:
        maximum_slots = int(capacity["resolved_total_slots"])
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(
            f"capacity report is missing resolved_total_slots: {capacity_report}"
        ) from exc
    model_metadata = resolve_model_metadata(
        capacity,
        packed_store=packed_store,
        model_path=Path(args.model_path).resolve(),
    )
    num_layers = int(model_metadata["num_layers"])
    if maximum_slots < num_layers:
        print(
            "Note: free GPU memory holds fewer than one expert slot per layer "
            f"(resolved_total_slots={maximum_slots}, num_layers={num_layers}); "
            "enabling partial-layer / CPU-cooperative edge residency."
        )
    runtime = {
        "cpu_infer_threads": selected_threads,
        "decode_main_cpu": args.decode_main_cpu,
        "cache_size": "auto",
        "gpu_expert_slots": maximum_slots,
        "memory_ratio": args.memory_ratio,
        "gpu_memory_reserve_gb": args.gpu_memory_reserve_gb,
        "gpu_memory_reserve_ratio": args.gpu_memory_reserve_ratio,
        "tandem_lookahead_layers": 3,
        "tandem_decision_interval": 12,
        "transfer_chunks": 3,
        "tandem_dynamic_start_tokens": 16,
        "tandem_short_request_static_tokens": 0,
        "tandem_host_candidates_per_layer": 1,
        "tandem_replacement_warmup_margin": 1.5,
        "tandem_replacement_warmup_tokens": 16,
        "tandem_replacement_margin_decay_tokens": 32,
        "tandem_pinned_staging_slots": 2,
        "eager_tandem_materialize": bool(maximum_slots > 0),
        "decode_loop_fastpath": True,
    }
    if maximum_slots == 0:
        runtime["tandem_mode"] = "cpu"
    autotune_records = []
    threshold_records = []
    if args.autotune and maximum_slots > 0:
        effective_min_slots = min(maximum_slots, num_layers)
        tuned, autotune_records = coordinate_autotune(
            args,
            environment,
            output_root,
            performance_profile=performance_profile,
            decode_heat=decode_heat,
            packed_store=packed_store,
            maximum_slots=maximum_slots,
            minimum_slots=effective_min_slots,
        )
        runtime.update(tuned)
        threshold, threshold_records = tune_short_request_threshold(
            args,
            environment,
            output_root,
            performance_profile=performance_profile,
            decode_heat=decode_heat,
            packed_store=packed_store,
            runtime=runtime,
        )
        runtime["tandem_short_request_static_tokens"] = threshold

    profile = {
        "format": DEVICE_PROFILE_FORMAT,
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "hardware": collect_hardware_fingerprint(),
        "model": {
            "model_path": str(Path(args.model_path).resolve()),
            "gguf_path": str(Path(args.gguf_path).resolve()),
            **model_metadata,
        },
        "artifacts": {
            "performance_model_path": relative_to_profile(
                performance_profile,
                device_profile_path,
            ),
            "decode_heat_path": relative_to_profile(
                decode_heat,
                device_profile_path,
            ),
            "marlin_packed_store": relative_to_profile(
                packed_store,
                device_profile_path,
            ),
        },
        "runtime": runtime,
        "calibration": {
            "routing_semantics": "exact_topk",
            "profile_tokens": args.profile_tokens,
            "profile_num_samples": args.profile_num_samples,
            "profile_sample_offset": args.profile_sample_offset,
            "evaluation_sample_offset": args.eval_sample_offset,
            "tune_tokens": args.tune_tokens,
            "tune_num_samples": args.tune_num_samples,
            "tune_repeats": args.tune_repeats,
            "cpu_thread_results": thread_records,
            "capacity": capacity,
            "autotune_results": autotune_records,
            "static_dynamic_results": threshold_records,
        },
    }
    output = write_device_profile(device_profile_path, profile)
    print(f"TandemMoE device profile written: {output}")
    print(
        "Run with: "
        f"{args.python} run_tandem.py --device_profile {shlex.quote(output)} "
        "--tandem_mode auto"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
