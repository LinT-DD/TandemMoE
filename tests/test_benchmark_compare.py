import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from benchmark_compare import build_command


def make_args(tmp_path):
    return argparse.Namespace(
        model_path="/model",
        gguf_path="/model.gguf",
        cache_size="auto",
        prefetch_size=0,
        cpu_infer_threads=20,
        decode_main_cpu="auto",
        layer_cache_sizes="2,2",
        gpu_expert_slots=None,
        optimize_config_path=None,
        full_mtbench=False,
        num_samples=1,
        sample_offset=0,
        mtbench_repeats=1,
        mtbench_path=None,
        greedy_decode=True,
        ignore_eos=True,
        stream_output=False,
        gpu_memory_gb=24.0,
        memory_ratio=0.8,
        gpu_memory_reserve_gb=0.75,
        gpu_memory_reserve_ratio=0.05,
        device_profile=None,
        tandem_materialize_hit_threshold=999,
        tandem_host_candidates_per_layer=1,
        tandem_prefetch_reuse_horizon=32,
        tandem_stable_heat_coverage=1.0,
        tandem_min_elastic_slots=1,
        tandem_replacement_margin=1.0,
        tandem_replacement_warmup_margin=1.5,
        tandem_replacement_warmup_tokens=128,
        tandem_replacement_margin_decay_tokens=128,
        tandem_dynamic_start_tokens=128,
        tandem_short_request_static_tokens=512,
        tandem_replacement_cooldown=8,
        tandem_min_net_benefit_ms=0.0,
        tandem_pinned_staging_slots=2,
        tandem_prefetch_priority_threshold=0.0,
        tandem_prefetch_confidence_threshold=-1.0,
        tandem_cpu_gpu_ratio_threshold=3.0,
        transfer_chunks=1,
        tandem_decision_interval=12,
        tandem_prediction_policy="deadline",
        tandem_lookahead_layers=2,
        performance_model_path=str(tmp_path / "perf.json"),
        enable_cpu_tandem_runtime=False,
        eager_tandem_materialize=None,
        tandem_prefetch_materialize=True,
        tandem_prefetch_replace=True,
        prefill_heat_init=False,
        decode_heat_path=str(tmp_path / "heat.json"),
        save_decode_heat_path=None,
        marlin_packed_store=str(tmp_path / "packed"),
        gpu_full_hit_only=False,
        drop_cpu_top2=False,
        resident_only_fallback=False,
        static_tandem_placement=False,
        decode_loop_fastpath=True,
    )


def test_auto_command_leaves_policy_details_to_runtime(tmp_path):
    command = build_command(make_args(tmp_path), "tandem_auto", 128)

    assert command[command.index("--decode_main_cpu") + 1] == "auto"
    assert command[command.index("--tandem_execution_mode") + 1] == "auto"
    assert "--tandem_prediction_policy" not in command
    assert command[command.index("--tandem_decision_interval") + 1] == "12"
    assert command[command.index("--tandem_dynamic_start_tokens") + 1] == "128"
    assert command[command.index("--tandem_short_request_static_tokens") + 1] == "512"
    assert "--tandem_prefetch_materialize" not in command
    assert "--no-tandem_prefetch_materialize" not in command


def test_dynamic_command_enables_deadline_prefetch(tmp_path):
    command = build_command(make_args(tmp_path), "tandem_dynamic", 128)

    assert command[command.index("--tandem_execution_mode") + 1] == "gpu"
    assert command[command.index("--tandem_prediction_policy") + 1] == "deadline"
    assert "--tandem_prefetch_materialize" in command
    assert "--tandem_prefetch_replace" in command


def test_cpu_and_static_commands_disable_dynamic_prefetch(tmp_path):
    args = make_args(tmp_path)
    cpu_command = build_command(args, "tandem_cpu", 128)
    static_command = build_command(args, "tandem_static", 128)

    assert cpu_command[cpu_command.index("--tandem_execution_mode") + 1] == "cpu"
    assert static_command[static_command.index("--tandem_execution_mode") + 1] == "gpu"
    assert "--tandem_prediction_policy" not in cpu_command
    assert "--tandem_prediction_policy" not in static_command


def test_baseline_receives_the_same_main_thread_affinity(tmp_path):
    command = build_command(make_args(tmp_path), "baseline", 128)

    assert command[command.index("--cache_size") + 1] == "auto"
    assert command[command.index("--decode_main_cpu") + 1] == "auto"
    assert "--decode_loop_fastpath" in command
    assert "--disable_tandem_scheduler" in command


def test_total_expert_slot_budget_is_forwarded(tmp_path):
    args = make_args(tmp_path)
    args.layer_cache_sizes = None
    args.gpu_expert_slots = 12

    command = build_command(args, "tandem_auto", 128)

    assert command[command.index("--gpu_expert_slots") + 1] == "12"
