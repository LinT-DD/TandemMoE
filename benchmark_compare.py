"""Run comparable static-cache baseline and TandemMoE inference benchmarks.

The script keeps model loading inside each measured process, but parses the
runtime logs so CSV output separates wall-clock time from prompt/decode time.
"""
import argparse
import csv
import datetime as dt
import json
import math
import os
import re
import shlex
import statistics
import subprocess
import sys
import time
from pathlib import Path

from tandem_policy import (
    parse_cpu_infer_threads,
    parse_expert_cache_size,
    resolve_cpu_infer_threads,
)
from tandem_device_profile import (
    apply_device_profile,
    load_device_profile,
    parse_gpu_expert_slots,
)


PROJECT_DIR = Path(__file__).resolve().parent

METRIC_PATTERNS = {
    "prompt_eval_count": re.compile(r"^prompt eval count:\s+([0-9.]+) token", re.MULTILINE),
    "prompt_eval_duration_s": re.compile(r"^prompt eval duration:\s+([0-9.]+)s", re.MULTILINE),
    "prompt_eval_rate_tps": re.compile(r"^prompt eval rate:\s+([0-9.]+) tokens/s", re.MULTILINE),
    "decode_eval_count": re.compile(r"^eval count:\s+([0-9.]+) token", re.MULTILINE),
    "decode_eval_duration_s": re.compile(r"^eval duration:\s+([0-9.]+)s", re.MULTILINE),
    "decode_eval_rate_tps": re.compile(r"^eval rate:\s+([0-9.]+) tokens/s", re.MULTILINE),
    "generated_length_tokens": re.compile(r"^Generation complete, length:\s+([0-9.]+) tokens", re.MULTILINE),
}
SELECTED_MODE_PATTERN = re.compile(r"^TandemMoE runtime mode:\s+(\w+)", re.MULTILINE)
AUTO_REASON_PATTERN = re.compile(
    r"^TandemMoE auto policy:\s+\w+;\s+reason:\s+(.+)$",
    re.MULTILINE,
)


def parse_tokens(value: str) -> list[int]:
    tokens = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        tokens.append(int(item))
    if not tokens:
        raise argparse.ArgumentTypeError("at least one token count is required")
    return tokens


def parse_modes(value: str) -> list[str]:
    aliases = {"tandemoe": "tandem_dynamic"}
    valid = {
        "baseline",
        "tandem_auto",
        "tandem_cpu",
        "tandem_dynamic",
        "tandem_static",
        "tandemoe",
    }
    modes = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        if item not in valid:
            raise argparse.ArgumentTypeError(
                f"unknown mode '{item}', expected one of {sorted(valid)}"
            )
        item = aliases.get(item, item)
        if item in modes:
            continue
        modes.append(item)
    if not modes:
        raise argparse.ArgumentTypeError("at least one mode is required")
    return modes


def build_command(args: argparse.Namespace, mode: str, max_new_tokens: int) -> list[str]:
    command = [
        sys.executable,
        str(PROJECT_DIR / "run_tandem.py"),
        "--model_path",
        args.model_path,
        "--gguf_path",
        args.gguf_path,
        "--max_new_tokens",
        str(max_new_tokens),
        "--cache_size",
        str(args.cache_size),
        "--prefetch_size",
        str(args.prefetch_size),
    ]
    if getattr(args, "device_profile", None):
        command.extend(
            ["--device_profile", str(Path(args.device_profile).resolve())]
        )
    if args.cpu_infer_threads is not None:
        command.extend(["--cpu_infer_threads", str(args.cpu_infer_threads)])
    if args.decode_main_cpu is not None:
        command.extend(["--decode_main_cpu", str(args.decode_main_cpu)])
    if args.layer_cache_sizes:
        command.extend(["--layer_cache_sizes", args.layer_cache_sizes])
    if args.gpu_expert_slots is not None:
        command.extend(["--gpu_expert_slots", str(args.gpu_expert_slots)])

    if args.optimize_config_path:
        command.extend(["--optimize_config_path", args.optimize_config_path])

    if not args.full_mtbench:
        command.extend(["--num_samples", str(args.num_samples)])
    command.extend(["--sample_offset", str(args.sample_offset)])
    command.extend(["--mtbench_repeats", str(args.mtbench_repeats)])
    if args.mtbench_path:
        command.extend(["--mtbench_path", str(Path(args.mtbench_path).resolve())])
    if args.greedy_decode:
        command.append("--greedy_decode")
    if args.ignore_eos:
        command.append("--ignore_eos")
    command.append("--stream_output" if args.stream_output else "--no-stream_output")
    if args.decode_loop_fastpath:
        command.append("--decode_loop_fastpath")

    if mode == "baseline":
        command.append("--disable_tandem_scheduler")
        return command

    tandem_mode = None
    if mode == "tandem_auto":
        tandem_mode = "auto"
    elif mode == "tandem_cpu":
        tandem_mode = "cpu"
    elif mode == "tandem_dynamic":
        tandem_mode = "dynamic"
    elif mode == "tandem_static":
        tandem_mode = "static"

    command.extend(
        [
            "--use_tandem_scheduler",
            "--tandem_execution_mode",
            (
                "auto"
                if mode == "tandem_auto"
                else "cpu"
                if mode == "tandem_cpu"
                else "gpu"
            ),
            "--gpu_memory_gb",
            str(args.gpu_memory_gb),
            "--memory_ratio",
            str(args.memory_ratio),
            "--gpu_memory_reserve_gb",
            str(args.gpu_memory_reserve_gb),
            "--gpu_memory_reserve_ratio",
            str(args.gpu_memory_reserve_ratio),
            "--tandem_materialize_hit_threshold",
            str(args.tandem_materialize_hit_threshold),
            "--tandem_host_candidates_per_layer",
            str(args.tandem_host_candidates_per_layer),
            "--tandem_prefetch_reuse_horizon",
            str(args.tandem_prefetch_reuse_horizon),
            "--tandem_stable_heat_coverage",
            str(args.tandem_stable_heat_coverage),
            "--tandem_min_elastic_slots",
            str(args.tandem_min_elastic_slots),
            "--tandem_replacement_margin",
            str(args.tandem_replacement_margin),
            "--tandem_replacement_warmup_margin",
            str(args.tandem_replacement_warmup_margin),
            "--tandem_replacement_warmup_tokens",
            str(args.tandem_replacement_warmup_tokens),
            "--tandem_replacement_margin_decay_tokens",
            str(args.tandem_replacement_margin_decay_tokens),
            "--tandem_dynamic_start_tokens",
            str(args.tandem_dynamic_start_tokens),
            "--tandem_short_request_static_tokens",
            str(args.tandem_short_request_static_tokens),
            "--tandem_replacement_cooldown",
            str(args.tandem_replacement_cooldown),
            "--tandem_min_net_benefit_ms",
            str(args.tandem_min_net_benefit_ms),
            "--tandem_pinned_staging_slots",
            str(args.tandem_pinned_staging_slots),
            "--tandem_prefetch_priority_threshold",
            str(args.tandem_prefetch_priority_threshold),
            "--tandem_prefetch_confidence_threshold",
            str(args.tandem_prefetch_confidence_threshold),
        ]
    )
    if tandem_mode is not None:
        command.extend(["--tandem_mode", tandem_mode])
        command.extend(
            [
                "--tandem_cpu_gpu_ratio_threshold",
                str(args.tandem_cpu_gpu_ratio_threshold),
            ]
        )
    if tandem_mode in {"auto", "dynamic"} or tandem_mode is None:
        command.extend(
            [
                "--transfer_chunks",
                str(args.transfer_chunks),
                "--tandem_decision_interval",
                str(args.tandem_decision_interval),
                "--tandem_lookahead_layers",
                str(args.tandem_lookahead_layers),
            ]
        )
        if tandem_mode != "auto":
            command.extend(
                [
                    "--tandem_prediction_policy",
                    (
                        "deadline"
                        if tandem_mode == "dynamic"
                        else args.tandem_prediction_policy
                    ),
                ]
            )
    if args.performance_model_path:
        command.extend(
            [
                "--performance_model_path",
                str(Path(args.performance_model_path).resolve()),
            ]
        )
    if args.enable_cpu_tandem_runtime:
        command.append("--enable_cpu_tandem_runtime")
    if args.eager_tandem_materialize is not None:
        command.append(
            "--eager_tandem_materialize"
            if args.eager_tandem_materialize
            else "--no-eager_tandem_materialize"
        )
    if tandem_mode == "dynamic" or tandem_mode is None:
        command.append(
            "--tandem_prefetch_materialize"
            if args.tandem_prefetch_materialize
            else "--no-tandem_prefetch_materialize"
        )
        command.append(
            "--tandem_prefetch_replace"
            if args.tandem_prefetch_replace
            else "--no-tandem_prefetch_replace"
        )
    if args.prefill_heat_init:
        command.append("--prefill_heat_init")
    if args.decode_heat_path:
        command.extend(["--decode_heat_path", str(Path(args.decode_heat_path).resolve())])
    if args.save_decode_heat_path:
        command.extend([
            "--save_decode_heat_path",
            str(Path(args.save_decode_heat_path).resolve()),
        ])
    if args.marlin_packed_store:
        command.extend([
            "--marlin_packed_store",
            str(Path(args.marlin_packed_store).resolve()),
        ])
    if args.gpu_full_hit_only:
        command.append("--gpu_full_hit_only")
    if args.drop_cpu_top2:
        command.append("--drop_cpu_top2")
    if args.resident_only_fallback:
        command.append("--resident_only_fallback")
    if args.static_tandem_placement and tandem_mode is None:
        command.append("--static_tandem_placement")
    return command


def parse_metrics(output: str) -> dict[str, float | None]:
    metrics: dict[str, float | None] = {key: None for key in METRIC_PATTERNS}
    for key, pattern in METRIC_PATTERNS.items():
        matches = pattern.findall(output)
        if matches:
            values = [float(value) for value in matches]
            if key in {
                "prompt_eval_count",
                "prompt_eval_duration_s",
                "decode_eval_count",
                "decode_eval_duration_s",
                "generated_length_tokens",
            }:
                metrics[key] = sum(values)
            else:
                metrics[key] = values[-1]
    prompt_count = metrics.get("prompt_eval_count")
    prompt_duration = metrics.get("prompt_eval_duration_s")
    if prompt_count is not None and prompt_duration:
        metrics["prompt_eval_rate_tps"] = prompt_count / prompt_duration
    decode_count = metrics.get("decode_eval_count")
    decode_duration = metrics.get("decode_eval_duration_s")
    if decode_count is not None and decode_duration:
        metrics["decode_eval_rate_tps"] = decode_count / decode_duration
    selected_mode = SELECTED_MODE_PATTERN.search(output)
    metrics["tandem_selected_mode"] = selected_mode.group(1) if selected_mode else None
    auto_reason = AUTO_REASON_PATTERN.search(output)
    metrics["tandem_auto_reason"] = auto_reason.group(1).strip() if auto_reason else None
    return metrics


def run_once(
    args: argparse.Namespace,
    mode: str,
    max_new_tokens: int,
    repeat: int,
    out_dir: Path,
) -> dict[str, str | int | float | None]:
    command = build_command(args, mode, max_new_tokens)
    log_path = out_dir / f"{mode}_tokens{max_new_tokens}_repeat{repeat}.log"
    run_dir = out_dir / f"{mode}_tokens{max_new_tokens}_repeat{repeat}"
    run_dir.mkdir(parents=True, exist_ok=True)
    started_at = dt.datetime.now().isoformat(timespec="seconds")

    start = time.perf_counter()
    env = os.environ.copy()
    if not args.allow_dataset_network:
        env.setdefault("HF_DATASETS_OFFLINE", "1")

    output_parts = []
    with log_path.open("w", encoding="utf-8") as log_handle:
        process = subprocess.Popen(
            command,
            cwd=run_dir,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
        )
        assert process.stdout is not None
        for line in process.stdout:
            output_parts.append(line)
            log_handle.write(line)
            log_handle.flush()
        returncode = process.wait()
    wall_time_s = time.perf_counter() - start

    output = "".join(output_parts)
    metrics = parse_metrics(output)
    inference_time = 0.0
    if metrics["prompt_eval_duration_s"] is not None:
        inference_time += float(metrics["prompt_eval_duration_s"])
    if metrics["decode_eval_duration_s"] is not None:
        inference_time += float(metrics["decode_eval_duration_s"])

    row: dict[str, str | int | float | None] = {
        "started_at": started_at,
        "mode": mode,
        "max_new_tokens": max_new_tokens,
        "repeat": repeat,
        "returncode": returncode,
        "wall_time_s": wall_time_s,
        "parsed_inference_time_s": inference_time if inference_time > 0 else None,
        "non_inference_time_s": wall_time_s - inference_time if inference_time > 0 else None,
        "log_path": str(log_path),
        "run_dir": str(run_dir),
        "command": shlex.join(command),
        "routing_semantics": (
            "approximate"
            if args.drop_cpu_top2 or args.resident_only_fallback
            else "exact_topk"
        ),
    }
    row.update(metrics)
    return row


def write_csv(csv_path: Path, rows: list[dict[str, str | int | float | None]]) -> None:
    if not rows:
        return
    fieldnames = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_summary(
    summary_path: Path,
    rows: list[dict[str, str | int | float | None]],
    overall_path: Path | None = None,
) -> None:
    successful = [
        row
        for row in rows
        if row.get("returncode") == 0 and row.get("decode_eval_rate_tps") is not None
    ]
    grouped: dict[tuple[int, str], list[dict[str, str | int | float | None]]] = {}
    for row in successful:
        key = (int(row["max_new_tokens"]), str(row["mode"]))
        grouped.setdefault(key, []).append(row)

    baseline_by_length = {
        length: mode_rows
        for (length, mode), mode_rows in grouped.items()
        if mode == "baseline"
    }
    summary_rows = []
    for (length, mode), mode_rows in sorted(grouped.items()):
        rates = [float(row["decode_eval_rate_tps"]) for row in mode_rows]
        walls = [float(row["wall_time_s"]) for row in mode_rows]
        baseline_rows = baseline_by_length.get(length, [])
        baseline_by_repeat = {
            int(row["repeat"]): float(row["decode_eval_rate_tps"])
            for row in baseline_rows
        }
        paired_speedups = [
            float(row["decode_eval_rate_tps"]) / baseline_by_repeat[int(row["repeat"])]
            for row in mode_rows
            if int(row["repeat"]) in baseline_by_repeat
        ]
        baseline_mean = (
            statistics.fmean(
                float(row["decode_eval_rate_tps"]) for row in baseline_rows
            )
            if baseline_rows
            else None
        )
        summary_rows.append(
            {
                "max_new_tokens": length,
                "mode": mode,
                "successful_runs": len(mode_rows),
                "decode_rate_mean_tps": statistics.fmean(rates),
                "decode_rate_stdev_tps": statistics.stdev(rates) if len(rates) > 1 else 0.0,
                "wall_time_mean_s": statistics.fmean(walls),
                "speedup_vs_baseline_ratio_of_means": (
                    statistics.fmean(rates) / baseline_mean
                    if baseline_mean and mode != "baseline"
                    else 1.0 if mode == "baseline" else None
                ),
                "paired_speedup_mean": (
                    statistics.fmean(paired_speedups)
                    if paired_speedups
                    else 1.0 if mode == "baseline" else None
                ),
                "paired_speedup_stdev": (
                    statistics.stdev(paired_speedups)
                    if len(paired_speedups) > 1
                    else 0.0 if paired_speedups or mode == "baseline" else None
                ),
                "selected_internal_modes": ",".join(
                    sorted(
                        {
                            str(row["tandem_selected_mode"])
                            for row in mode_rows
                            if row.get("tandem_selected_mode")
                        }
                    )
                ),
            }
        )
    write_csv(summary_path, summary_rows)
    if overall_path is not None:
        overall_rows = []
        modes = sorted({str(row["mode"]) for row in summary_rows})
        for mode in modes:
            mode_rows = [
                row
                for row in summary_rows
                if row["mode"] == mode
                and row["speedup_vs_baseline_ratio_of_means"] is not None
            ]
            speedups = [
                float(row["speedup_vs_baseline_ratio_of_means"])
                for row in mode_rows
            ]
            if not speedups:
                continue
            overall_rows.append(
                {
                    "mode": mode,
                    "length_count": len(speedups),
                    "arithmetic_mean_speedup": statistics.fmean(speedups),
                    "geometric_mean_speedup": math.prod(speedups) ** (1.0 / len(speedups)),
                    "minimum_speedup": min(speedups),
                    "maximum_speedup": max(speedups),
                }
            )
        write_csv(overall_path, overall_rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare baseline and TandemMoE inference runs")
    parser.add_argument(
        "--device_profile",
        default=None,
        help="Optional TandemMoE device profile forwarded to each runtime",
    )
    parser.add_argument(
        "--model_path",
        default=None,
        help="Hugging Face model directory (optional when provided by --device_profile)",
    )
    parser.add_argument(
        "--gguf_path",
        default=None,
        help="GGUF file or directory (optional when provided by --device_profile)",
    )
    parser.add_argument(
        "--performance_model_path",
        default=None,
        help="Expert performance JSON used by TandemMoE scheduling modes",
    )
    parser.add_argument(
        "--cpu_infer_threads",
        type=parse_cpu_infer_threads,
        default="auto",
        help=(
            "CPUInfer workers for every mode; auto uses one socket's physical "
            "core count"
        ),
    )
    parser.add_argument(
        "--decode_main_cpu",
        default="auto",
        help=(
            "Main CUDA submission thread affinity for every mode: auto selects "
            "a GPU-local physical CPU, none disables it, or pass a CPU id"
        ),
    )
    parser.add_argument(
        "--tandem_cpu_gpu_ratio_threshold",
        type=float,
        default=3.0,
        help="Median CPU/GPU expert latency ratio below which auto selects CPU",
    )
    parser.add_argument(
        "--modes",
        type=parse_modes,
        default=parse_modes("baseline,tandem_auto"),
        help=(
            "Comma-separated modes: baseline,tandem_auto,tandem_cpu,tandem_dynamic,"
            "tandem_static; "
            "tandemoe is an alias for tandem_dynamic"
        ),
    )
    parser.add_argument(
        "--tokens",
        type=parse_tokens,
        default=parse_tokens("32,64,128,256,512"),
        help="Comma-separated max_new_tokens values",
    )
    parser.add_argument("--num_samples", type=int, default=4, help="MTBench samples per run")
    parser.add_argument(
        "--sample_offset",
        type=int,
        default=0,
        help="Start offset in the MTBench prompt list for held-out evaluation",
    )
    parser.add_argument("--mtbench_repeats", type=int, default=1, help="Repeat the official 80 MTBench prompts this many times")
    parser.add_argument("--mtbench_path", default=None, help="Path to official MTBench question.jsonl")
    parser.add_argument(
        "--full_mtbench",
        action="store_true",
        help="Run all MTBench prompts exposed by run_tandem.py instead of sampling.",
    )
    parser.add_argument(
        "--greedy_decode",
        action="store_true",
        help="Use deterministic greedy decoding for latency experiments.",
    )
    parser.add_argument(
        "--ignore_eos",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Generate exactly max_new_tokens for fixed-length comparisons.",
    )
    parser.add_argument(
        "--stream_output",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Stream decoded text during timing; disabled by default for benchmarks.",
    )
    parser.add_argument("--repeats", type=int, default=1, help="Repeats per mode/token pair")
    parser.add_argument(
        "--cache_size",
        type=parse_expert_cache_size,
        default="auto",
        help="Expert cache size per layer; auto requests all model experts",
    )
    parser.add_argument(
        "--layer_cache_sizes",
        default=None,
        help="Comma-separated per-layer expert cache sizes; overrides cache_size",
    )
    parser.add_argument(
        "--gpu_expert_slots",
        type=parse_gpu_expert_slots,
        default="auto",
        help="Total GPU expert slots G_max; auto probes actual CUDA free memory",
    )
    parser.add_argument("--prefetch_size", type=int, default=0, help="Expert prefetch size")
    parser.add_argument("--gpu_memory_gb", type=float, default=24.0, help="GPU memory size")
    parser.add_argument("--memory_ratio", type=float, default=1.0, help="GPU memory ratio")
    parser.add_argument(
        "--gpu_memory_reserve_gb",
        type=float,
        default=0.75,
        help="Minimum GPU memory reserve used by automatic capacity",
    )
    parser.add_argument(
        "--gpu_memory_reserve_ratio",
        type=float,
        default=0.05,
        help="Minimum total-memory reserve ratio used by automatic capacity",
    )
    parser.add_argument("--transfer_chunks", type=int, default=3, help="CPU-GPU transfer chunks")
    parser.add_argument(
        "--tandem_decision_interval",
        type=int,
        default=12,
        help="MoE calls between full CPU-path scheduler decisions",
    )
    parser.add_argument(
        "--tandem_dynamic_start_tokens",
        type=int,
        default=16,
        help="Decode tokens kept on the initial placement before dynamic scheduling",
    )
    parser.add_argument(
        "--tandem_short_request_static_tokens",
        type=int,
        default=0,
        help="Auto-mode request budget kept entirely on stable residency (0 enables dynamic prefetch by default)",
    )
    parser.add_argument(
        "--enable_cpu_tandem_runtime",
        action="store_true",
        help="Enable optional CPU-path scheduler statistics in TandemMoE modes",
    )
    parser.add_argument(
        "--gpu_full_hit_only",
        action="store_true",
        help="Use GPU experts only when all selected decode experts are resident",
    )
    parser.add_argument(
        "--drop_cpu_top2",
        action="store_true",
        help="Skip a CPU-resident top-2 expert when the top-1 expert is resident on GPU",
    )
    parser.add_argument(
        "--resident_only_fallback",
        action="store_true",
        help="When exactly one top-2 expert is GPU-resident, execute only that expert",
    )
    parser.add_argument(
        "--static_tandem_placement",
        action="store_true",
        help="Use immutable offline placement and skip dynamic scheduler/cache bookkeeping",
    )
    parser.add_argument(
        "--decode_loop_fastpath",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use the single-GPU decode loop with one scalar sync and a preallocated history buffer",
    )
    parser.add_argument(
        "--eager_tandem_materialize",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Materialize initially GPU-assigned experts at startup instead of on demand",
    )
    parser.add_argument(
        "--prefill_heat_init",
        action="store_true",
        help="Use prefill router heat to choose initially resident GPU experts",
    )
    parser.add_argument(
        "--decode_heat_path",
        default=None,
        help="JSON decode route heat used to choose initially resident GPU experts",
    )
    parser.add_argument(
        "--save_decode_heat_path",
        default=None,
        help="Write measured decode route heat to JSON",
    )
    parser.add_argument(
        "--marlin_packed_store",
        default=None,
        help="Directory containing offline packed Marlin experts",
    )
    parser.add_argument(
        "--tandem_materialize_hit_threshold",
        type=int,
        default=999,
        help="Candidate hits before materializing a GPU expert on demand",
    )
    parser.add_argument(
        "--tandem_host_candidates_per_layer",
        type=int,
        default=1,
        help="CPU candidates per layer materialized into host memory at dynamic startup",
    )
    parser.add_argument(
        "--tandem_prefetch_materialize",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Allow predicted experts to be materialized before H2D prefetch",
    )
    parser.add_argument(
        "--tandem_prefetch_replace",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Allow prediction prefetches to evict cold resident experts",
    )
    parser.add_argument(
        "--tandem_prefetch_reuse_horizon",
        type=int,
        default=32,
        help="Estimated reuse window required to amortize a prefetched expert",
    )
    parser.add_argument(
        "--tandem_stable_heat_coverage",
        type=float,
        default=1.0,
        help="Offline route-heat coverage protected from dynamic replacement",
    )
    parser.add_argument(
        "--tandem_min_elastic_slots",
        type=int,
        default=1,
        help="Minimum replaceable resident slots per layer in dynamic mode",
    )
    parser.add_argument(
        "--tandem_replacement_margin",
        type=float,
        default=1.0,
        help="Required candidate benefit relative to resident opportunity cost",
    )
    parser.add_argument(
        "--tandem_replacement_warmup_margin",
        type=float,
        default=1.5,
        help="Stricter resident opportunity-cost margin at decode startup",
    )
    parser.add_argument(
        "--tandem_replacement_warmup_tokens",
        type=int,
        default=16,
        help="Decode tokens that retain the startup replacement margin",
    )
    parser.add_argument(
        "--tandem_replacement_margin_decay_tokens",
        type=int,
        default=32,
        help="Tokens used to decay the startup margin to the steady-state margin",
    )
    parser.add_argument(
        "--tandem_replacement_cooldown",
        type=int,
        default=8,
        help="Decode tokens between replacements in the same layer",
    )
    parser.add_argument(
        "--tandem_min_net_benefit_ms",
        type=float,
        default=0.0,
        help="Additional minimum net benefit required for resident replacement",
    )
    parser.add_argument(
        "--tandem_pinned_staging_slots",
        type=int,
        default=2,
        help="Reusable pinned host expert buffers for dynamic H2D prefetch",
    )
    parser.add_argument(
        "--tandem_prediction_policy",
        choices=["deadline", "legacy", "none"],
        default="deadline",
        help="Cross-layer prediction prefetch policy for TandemMoE scheduling",
    )
    parser.add_argument(
        "--tandem_lookahead_layers",
        type=int,
        default=3,
        help="Cross-layer prediction lookahead window",
    )
    parser.add_argument(
        "--tandem_prefetch_priority_threshold",
        type=float,
        default=0.0,
        help="Minimum TandemMoE priority score for prefetch",
    )
    parser.add_argument(
        "--tandem_prefetch_confidence_threshold",
        type=float,
        default=-1.0,
        help="Minimum predicted expert probability for prefetch; negative selects parameter-free 1/top_k",
    )
    parser.add_argument(
        "--optimize_config_path",
        default=None,
        help="Optional optimize rule path passed to all modes",
    )
    parser.add_argument("--out_dir", default="benchmark_results", help="Output directory")
    parser.add_argument(
        "--continue_on_error",
        action="store_true",
        help="Keep running other cases when a benchmark command fails",
    )
    parser.add_argument(
        "--allow_dataset_network",
        action="store_true",
        help="Allow Hugging Face datasets to check the network instead of using the local cache only",
    )
    args = parser.parse_args()
    if args.device_profile:
        profile = load_device_profile(args.device_profile)
        applied = apply_device_profile(args, profile)
        args.cache_size = parse_expert_cache_size(args.cache_size)
        args.gpu_expert_slots = parse_gpu_expert_slots(args.gpu_expert_slots)
        args.cpu_infer_threads = parse_cpu_infer_threads(args.cpu_infer_threads)
        print(
            f"Loaded TandemMoE device profile: {args.device_profile}; "
            f"applied={','.join(sorted(applied)) or 'none'}",
            flush=True,
        )
    if not args.model_path or not args.gguf_path:
        parser.error("--model_path and --gguf_path are required (or pass --device_profile)")
    args.cpu_infer_threads_requested = args.cpu_infer_threads
    args.cpu_infer_threads = resolve_cpu_infer_threads(args.cpu_infer_threads)
    print(
        f"Resolved CPUInfer threads: {args.cpu_infer_threads} "
        f"(requested={args.cpu_infer_threads_requested})",
        flush=True,
    )
    if "tandem_static" in args.modes and not args.decode_heat_path and not args.prefill_heat_init:
        parser.error(
            "tandem_static requires --decode_heat_path or --prefill_heat_init"
        )
    if "tandem_dynamic" in args.modes and not args.performance_model_path:
        print(
            "warning: tandem_dynamic is using the built-in fallback performance model; "
            "publication runs should pass a device-profiled --performance_model_path",
            file=sys.stderr,
        )

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "benchmark_compare.csv"
    summary_path = out_dir / "benchmark_summary.csv"
    overall_path = out_dir / "benchmark_overall.csv"
    config_path = out_dir / "benchmark_config.json"
    with config_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "created_at": dt.datetime.now().isoformat(timespec="seconds"),
                "argv": sys.argv,
                "args": vars(args),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "python": sys.executable,
            },
            handle,
            indent=2,
            sort_keys=True,
        )

    rows = []
    for max_new_tokens in args.tokens:
        for repeat in range(1, args.repeats + 1):
            modes = list(args.modes)
            if repeat % 2 == 0:
                modes.reverse()
            for mode in modes:
                print(
                    f"Running mode={mode} max_new_tokens={max_new_tokens} repeat={repeat}",
                    flush=True,
                )
                row = run_once(args, mode, max_new_tokens, repeat, out_dir)
                rows.append(row)
                write_csv(csv_path, rows)
                write_summary(summary_path, rows, overall_path)
                print(
                    f"  returncode={row['returncode']} wall={row['wall_time_s']:.3f}s "
                    f"decode_rate={row['decode_eval_rate_tps']} log={row['log_path']}",
                    flush=True,
                )
                if row["returncode"] != 0 and not args.continue_on_error:
                    print(f"Benchmark failed. Partial CSV: {csv_path}")
                    return int(row["returncode"])

    print(f"Benchmark complete. Raw CSV: {csv_path}")
    print(f"Benchmark summary: {summary_path}")
    print(f"Benchmark overall: {overall_path}")
    print(f"Benchmark config: {config_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
