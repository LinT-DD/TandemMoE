"""
TandemMoE entry point: MTBench inference with deadline-aware MoE prefetching.
"""
import os
import sys
import argparse
import json
import importlib.util

project_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_dir)

from tandem_policy import (
    load_decode_heat_metadata,
    parse_cpu_infer_threads,
    parse_expert_cache_size,
    resolve_cpu_infer_threads,
    resolve_layer_cache_sizes,
    select_tandem_policy,
    write_decode_heat_metadata,
)
from tandem_affinity import bind_decode_main_thread, parse_decode_main_cpu
from tandem_device_profile import (
    apply_device_profile,
    collect_hardware_fingerprint,
    compare_hardware_fingerprints,
    load_device_profile,
    parse_gpu_expert_slots,
)


def _select_attn_implementation(architecture: str) -> str:
    if "Llama" in architecture:
        return "eager"
    if importlib.util.find_spec("flash_attn") is not None:
        return "flash_attention_2"
    return "sdpa"

ktransformer_rules_dir = (
    os.path.dirname(os.path.abspath(__file__)) + "/ktransformers/optimize/optimize_rules/"
)
default_optimize_rules = {
    "DeepseekV2ForCausalLM": ktransformer_rules_dir + "DeepSeek-V2-Chat.yaml",
    "DeepseekV3ForCausalLM": ktransformer_rules_dir + "DeepSeek-V3-Chat.yaml",
    "Qwen2MoeForCausalLM": ktransformer_rules_dir + "Qwen2-57B-A14B-Instruct.yaml",
    "LlamaForCausalLM": ktransformer_rules_dir + "Internlm2_5-7b-Chat-1m.yaml",
    "MixtralForCausalLM": ktransformer_rules_dir + "Mixtral.yaml",
}

gpu_tandem_optimize_rules = {
    "DeepseekV2ForCausalLM": ktransformer_rules_dir + "DeepSeek-V2-Chat-gpu.yaml",
    "DeepseekV3ForCausalLM": ktransformer_rules_dir + "DeepSeek-V3-Chat-gpu.yaml",
    "Qwen2MoeForCausalLM": ktransformer_rules_dir + "Qwen2-57B-A14B-Instruct-gpu.yaml",
    "MixtralForCausalLM": ktransformer_rules_dir + "Mixtral-gpu.yaml",
}

BUILTIN_FALLBACK_PROMPTS = [
    "Explain how virtual memory paging works and why TLB misses affect latency.",
    "Write a Python function to merge k sorted linked lists and analyze its time complexity.",
    "Compare synchronous and asynchronous I/O in Linux high-concurrency network servers.",
    "Design a fault-tolerant key-value store for edge devices with intermittent connectivity.",
    "Derive the time complexity of quicksort in the average and worst cases.",
    "Summarize the trade-offs between microservices and monolithic architectures.",
    "Write a thread-safe ring buffer in C++17 using atomic operations.",
    "Explain how PCIe DMA transfers overlap with GPU kernel execution.",
    "Given a weighted directed graph, explain when Dijkstra's algorithm fails and what to use instead.",
    "Draft a concise postmortem template for diagnosing tail-latency spikes in production.",
    "Explain the difference between SIMD vectorization and multithreading on modern CPUs.",
    "Implement binary search on a rotated sorted array in Python and prove correctness.",
    "Compare write-through and write-back CPU cache policies under memory-bandwidth contention.",
    "Explain how quantization from FP16 to INT4 reduces memory footprint and bandwidth pressure.",
    "Design an LRU cache with O(1) get and put operations and explain the data structures used.",
    "Analyze the pros and cons of static partitioning versus dynamic work stealing.",
]


def _parse_index_spec(spec: str | None):
    if not spec:
        return None
    values = set()
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "-" in item:
            start_s, end_s = item.split("-", 1)
            start = int(start_s)
            end = int(end_s)
            if end < start:
                raise ValueError(f"Invalid descending range: {item}")
            values.update(range(start, end + 1))
        else:
            values.add(int(item))
    return sorted(values)


def _cuda_marlin_supported(torch_module) -> bool:
    try:
        if not torch_module.cuda.is_available():
            return False
        major, _ = torch_module.cuda.get_device_capability(torch_module.cuda.current_device())
        return int(major) >= 8
    except Exception:
        return False


def _select_auto_tandem_mode(args, *, cuda_marlin_available: bool = False):
    decision = select_tandem_policy(
        performance_model_path=args.performance_model_path,
        decode_heat_path=args.decode_heat_path,
        prefill_heat_init=args.prefill_heat_init,
        lookahead_layers=args.tandem_lookahead_layers or 3,
        cpu_gpu_ratio_threshold=args.tandem_cpu_gpu_ratio_threshold,
        request_tokens=args.max_new_tokens,
        short_request_static_tokens=args.tandem_short_request_static_tokens,
        all_experts_resident=bool(
            getattr(args, "tandem_all_experts_resident", False)
        ),
        transfer_chunks=args.transfer_chunks if args.transfer_chunks is not None else 3,
        cuda_marlin_available=cuda_marlin_available,
    )
    args.tandem_auto_estimated_deadline_ms = decision.estimated_deadline_ms
    args.tandem_auto_feasible_transfer_ratio = decision.feasible_transfer_ratio
    args.tandem_auto_median_cpu_gpu_ratio = decision.median_cpu_gpu_ratio
    return decision.mode, decision.reason


def _export_decode_heat(output_path, cache, cpu_expert_cls):
    gpu_route_hits = (
        getattr(cache, "marlin_route_hits", None)
        if cache is not None
        else None
    )
    if gpu_route_hits and any(int(count) > 0 for count in gpu_route_hits.values()):
        cache.export_marlin_route_heat(output_path)
        return
    cpu_expert_cls.export_route_heat(output_path)


def _load_official_mtbench_questions(path: str | None = None):
    if path is None:
        path = os.path.join(project_dir, "experiment", "data", "mtbench_question.jsonl")
    prompts = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                item = json.loads(line)
                turns = item.get("turns", [])
                if turns:
                    prompts.append(turns[0])
        if prompts:
            print(f"Loaded official MTBench prompts: {len(prompts)}")
            return prompts

    print(
        "Official question.jsonl was not found; attempting to recover prompts "
        "from the cached MTBench dataset"
    )
    try:
        from datasets import load_dataset

        try:
            dataset = load_dataset("lmsys/mt_bench_human_judgments", split="human")
        except Exception:
            dataset = load_dataset("lmsys/mt_bench_human_judgments")
            dataset = dataset["human"] if "human" in dataset else dataset[list(dataset.keys())[0]]

        seen = set()
        for item in dataset:
            qid = item.get("question_id") or item.get("question", "")
            conv = item.get("conversation_a") or []
            prompt = ""
            if conv and isinstance(conv[0], dict):
                prompt = conv[0].get("content", "")
            if not prompt:
                prompt = item.get("question", "") or item.get("prompt", "")
            key = qid if qid else prompt
            if prompt and key not in seen:
                seen.add(key)
                prompts.append(prompt)
    except Exception as exc:
        print(
            f"Cached MTBench dataset unavailable ({exc}); "
            f"falling back to {len(BUILTIN_FALLBACK_PROMPTS)} built-in offline prompts"
        )
        prompts = list(BUILTIN_FALLBACK_PROMPTS)

    if not prompts:
        prompts = list(BUILTIN_FALLBACK_PROMPTS)
    print(f"Loaded evaluation prompts: {len(prompts)}")
    return prompts


def load_mtbench_dataset(
    num_samples: int = None,
    mtbench_path: str | None = None,
    mtbench_repeats: int = 1,
    sample_offset: int = 0,
):
    """
    Load official MTBench prompts.

    Args:
        num_samples: Maximum number of prompts, or all prompts when unset.
        
    Returns:
        List of prompts
    """
    print("Loading the official MTBench dataset...")
    base_prompts = _load_official_mtbench_questions(mtbench_path)
    samples = base_prompts * max(1, int(mtbench_repeats))
    sample_offset = max(0, int(sample_offset))
    if sample_offset:
        samples = samples[sample_offset:]
    if num_samples is not None:
        samples = samples[:num_samples]
    print(f"Selected {len(samples)} prompts")
    return samples


def main():
    parser = argparse.ArgumentParser(description='TandemMoE inference runner')
    parser.add_argument(
        '--device_profile',
        type=str,
        default=None,
        help='Device-specific JSON generated by tandem_calibrate.py; explicit CLI options override it',
    )
    parser.add_argument(
        '--allow_device_profile_mismatch',
        action='store_true',
        help='Allow a device profile whose hardware fingerprint does not match',
    )
    parser.add_argument('--model_path', type=str, default=None,
                       help='Hugging Face model path')
    parser.add_argument('--gguf_path', type=str, default=None,
                       help='GGUF file path')
    parser.add_argument('--optimize_config_path', type=str, default=None,
                       help='Optimization rule path')
    parser.add_argument(
        '--cache_size',
        type=parse_expert_cache_size,
        default='auto',
        help='Expert cache size per layer; auto requests all model experts',
    )
    parser.add_argument('--layer_cache_sizes', type=str, default=None,
                       help='Comma-separated per-layer cache sizes; overrides cache_size')
    parser.add_argument(
        '--gpu_expert_slots',
        type=parse_gpu_expert_slots,
        default='auto',
        help='Total GPU expert slots G_max; auto probes free memory before cache allocation',
    )
    parser.add_argument('--prefetch_size', type=int, default=0,
                       help='Legacy expert prefetch size')
    parser.add_argument('--performance_model_path', type=str, default=None,
                       help='Expert performance model path')
    parser.add_argument(
        '--cpu_infer_threads',
        type=parse_cpu_infer_threads,
        default='auto',
        help="CPUInfer thread count; auto selects physical cores from one socket",
    )
    parser.add_argument(
        '--decode_main_cpu',
        type=parse_decode_main_cpu,
        default='auto',
        help="Decode CUDA submission CPU: auto selects a GPU-local physical core, none disables binding",
    )
    parser.add_argument(
        '--tandem_mode',
        type=str,
        choices=['auto', 'cpu', 'dynamic', 'static'],
        default='auto',
        help='Runtime policy; auto selects from the device profile and forced modes support ablations',
    )
    parser.add_argument(
        '--tandem_cpu_gpu_ratio_threshold',
        type=float,
        default=3.0,
        help='Median CPU/GPU execution ratio below which auto selects the CPU path',
    )
    parser.add_argument('--use_tandem_scheduler', action='store_true', default=True,
                       help='Enable the TandemMoE scheduler')
    parser.add_argument('--disable_tandem_scheduler', action='store_true',
                       help='Disable the TandemMoE scheduler and use the static cache baseline path')
    parser.add_argument('--tandem_execution_mode', type=str, default='auto',
                       choices=['auto', 'cpu', 'gpu'],
                       help='Execution backend: auto, CPU experts, or hybrid CPU/GPU experts')
    parser.add_argument('--gpu_memory_gb', type=float, default=24.0,
                       help='Legacy GPU memory budget in GiB; automatic capacity uses live CUDA memory')
    parser.add_argument('--memory_ratio', type=float, default=1.0,
                       help='Maximum GPU memory fraction available to expert weights')
    parser.add_argument('--gpu_memory_reserve_gb', type=float, default=0.75,
                       help='Minimum GPU memory reserve in GiB for automatic capacity')
    parser.add_argument('--gpu_memory_reserve_ratio', type=float, default=0.05,
                       help='Minimum GPU memory reserve ratio for automatic capacity')
    parser.add_argument('--save_capacity_report', type=str, default=None,
                       help='Write the resolved GPU memory and expert-slot capacity report')
    parser.add_argument('--transfer_chunks', type=int, default=None,
                       help='Chunks per projection transfer; gate, up, and down remain separate stages')
    parser.add_argument('--tandem_min_transfer_chunk_bytes', type=int, default=1 << 20,
                       help='Minimum useful transfer chunk size in bytes')
    parser.add_argument('--tandem_pinned_staging_slots', type=int, default=2,
                       help='Reusable pinned host staging slots for dynamic prefetch')
    parser.add_argument('--enable_cpu_tandem_runtime', action='store_true',
                       help='Enable the lightweight TandemMoE planner on the CPU expert path')
    parser.add_argument('--tandem_decision_interval', type=int, default=None,
                       help='MoE calls between full dynamic scheduling decisions')
    parser.add_argument('--tandem_dynamic_start_tokens', type=int, default=16,
                       help='Decode tokens that retain the initial placement before adaptation')
    parser.add_argument('--tandem_short_request_static_tokens', type=int, default=0,
                       help='Largest auto-mode request kept on stable residency (0 enables dynamic prefetch by default)')
    parser.add_argument(
        '--eager_tandem_materialize',
        action=argparse.BooleanOptionalAction,
        default=None,
        help='Materialize initially resident GPU experts at startup',
    )
    parser.add_argument('--prefill_heat_init', action='store_true',
                       help='Initialize GPU residency from prefill route heat')
    parser.add_argument('--decode_heat_path', type=str, default=None,
                       help='Initialize GPU residency from an offline decode heat JSON file')
    parser.add_argument('--save_decode_heat_path', type=str, default=None,
                       help='Write observed decode route heat to JSON')
    parser.add_argument('--marlin_packed_store', type=str, default=None,
                       help='Directory containing offline packed Marlin experts')
    parser.add_argument('--build_marlin_packed_store', action='store_true',
                       help='Build the Marlin packed expert store and exit')
    parser.add_argument('--packed_store_layers', type=str, default=None,
                       help='Layers to build, for example 0-3,8; defaults to all layers')
    parser.add_argument('--packed_store_experts', type=str, default=None,
                       help='Experts to build, for example 0,2-4; defaults to all experts')
    parser.add_argument('--packed_store_allocated_only', action='store_true',
                       help='Build only experts assigned to the initial GPU placement')
    parser.add_argument('--tandem_materialize_hit_threshold', type=int, default=999,
                       help='Route hits required before on-demand GPU materialization')
    parser.add_argument('--tandem_host_candidates_per_layer', type=int, default=1,
                       help='Host-materialized CPU candidates per layer at dynamic startup')
    parser.add_argument(
        '--tandem_prefetch_materialize',
        action=argparse.BooleanOptionalAction,
        default=None,
        help='Allow predicted experts to be materialized before prefetch',
    )
    parser.add_argument(
        '--tandem_prefetch_replace',
        action=argparse.BooleanOptionalAction,
        default=None,
        help='Allow deadline prefetch to replace a lower-value resident expert',
    )
    parser.add_argument('--tandem_prefetch_reuse_horizon', type=int, default=32,
                       help='Reuse horizon used to estimate prefetch benefit')
    parser.add_argument('--tandem_stable_heat_coverage', type=float, default=1.0,
                       help='Offline route-heat coverage protected from replacement')
    parser.add_argument('--tandem_min_elastic_slots', type=int, default=1,
                       help='Minimum replaceable resident slots per dynamic layer')
    parser.add_argument('--tandem_replacement_margin', type=float, default=1.0,
                       help='Required candidate benefit relative to resident opportunity cost')
    parser.add_argument('--tandem_replacement_warmup_margin', type=float, default=1.5,
                       help='Stricter replacement margin at decode startup')
    parser.add_argument('--tandem_replacement_warmup_tokens', type=int, default=16,
                       help='Decode tokens that retain the warmup replacement margin')
    parser.add_argument('--tandem_replacement_margin_decay_tokens', type=int, default=32,
                       help='Tokens over which the replacement margin decays to steady state')
    parser.add_argument('--tandem_replacement_cooldown', type=int, default=8,
                       help='Minimum decode-token interval between replacements in one layer')
    parser.add_argument('--tandem_min_net_benefit_ms', type=float, default=0.0,
                       help='Additional minimum net benefit required for replacement')
    parser.add_argument('--tandem_prediction_policy', type=str, default=None,
                       choices=['deadline', 'legacy', 'none'],
                       help='Cross-layer prediction policy; tandem_mode supplies the default')
    parser.add_argument('--tandem_lookahead_layers', type=int, default=None,
                       help='Cross-layer prediction lookahead')
    parser.add_argument('--tandem_prefetch_priority_threshold', type=float, default=0.0,
                       help='Minimum predicted-prefetch priority')
    parser.add_argument('--tandem_prefetch_confidence_threshold', type=float, default=-1.0,
                       help='Prediction confidence threshold; negative selects parameter-free 1/top_k')
    parser.add_argument('--save_runtime_performance_path', type=str, default=None,
                       help='Write observed CPUInfer and Marlin decode performance to JSON')
    parser.add_argument('--gpu_full_hit_only', action='store_true',
                       help='Use GPU experts only when every selected expert is resident')
    parser.add_argument('--drop_cpu_top2', action='store_true',
                       help='Approximate mode: drop a CPU top-2 expert when top-1 is GPU-resident')
    parser.add_argument('--resident_only_fallback', action='store_true',
                       help='Approximate mode: execute only the single resident top-2 expert')
    parser.add_argument('--static_tandem_placement', action='store_true',
                       help='Compatibility alias for --tandem_mode static')
    parser.add_argument(
        '--decode_loop_fastpath',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='Use the single-GPU decode loop with preallocated token history (enabled by default)',
    )
    parser.add_argument('--greedy_decode', action='store_true',
                       help='Use deterministic greedy decoding')
    parser.add_argument('--ignore_eos', action='store_true',
                       help='Ignore EOS and generate exactly max_new_tokens')
    parser.add_argument(
        '--stream_output',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='Stream decoded text token by token',
    )
    parser.add_argument(
        '--prompt',
        action='append',
        default=None,
        help='Custom input prompt(s) for direct inference; may be passed multiple times',
    )
    parser.add_argument('--mtbench_path', type=str, default=None,
                       help='Path to the official MTBench question.jsonl')
    parser.add_argument('--mtbench_repeats', type=int, default=1,
                       help='Number of times to repeat the official MTBench prompt set')
    parser.add_argument('--num_samples', type=int, default=None,
                       help='Number of MTBench prompts; defaults to all prompts')
    parser.add_argument('--sample_offset', type=int, default=0,
                       help='Prompt offset used to separate profiling and evaluation splits')
    parser.add_argument('--max_new_tokens', type=int, default=1000,
                       help='Maximum number of generated tokens')
    
    args = parser.parse_args()

    # Keep --help and argument validation usable on hosts without CUDA. The
    # KTransformers operator imports probe the active GPU architecture.
    import torch
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig
    from ktransformers.config import Config
    from ktransformers.operators.experts import KExpertsCPU, KExpertsCache
    from ktransformers.models.modeling_deepseek import DeepseekV2ForCausalLM
    from ktransformers.models.modeling_deepseek_v3 import DeepseekV3ForCausalLM
    from ktransformers.models.modeling_llama import LlamaForCausalLM
    from ktransformers.models.modeling_mixtral import MixtralForCausalLM
    from ktransformers.models.modeling_qwen2_moe import Qwen2MoeForCausalLM
    from ktransformers.optimize.optimize import optimize_and_load_gguf
    from ktransformers.util.utils import prefill_and_generate

    custom_models = {
        "DeepseekV2ForCausalLM": DeepseekV2ForCausalLM,
        "DeepseekV3ForCausalLM": DeepseekV3ForCausalLM,
        "Qwen2MoeForCausalLM": Qwen2MoeForCausalLM,
        "LlamaForCausalLM": LlamaForCausalLM,
        "MixtralForCausalLM": MixtralForCausalLM,
    }
    device_profile = None
    if args.device_profile:
        device_profile = load_device_profile(args.device_profile)
        applied = apply_device_profile(args, device_profile)
        args.cache_size = parse_expert_cache_size(args.cache_size)
        args.gpu_expert_slots = parse_gpu_expert_slots(args.gpu_expert_slots)
        args.cpu_infer_threads = parse_cpu_infer_threads(args.cpu_infer_threads)
        args.decode_main_cpu = parse_decode_main_cpu(args.decode_main_cpu)
        print(
            "Loaded TandemMoE device profile: "
            f"{args.device_profile}; applied={','.join(sorted(applied)) or 'none'}"
        )
        mismatches = compare_hardware_fingerprints(
            device_profile.get("hardware") or {},
            collect_hardware_fingerprint(torch),
        )
        if mismatches:
            details = "; ".join(mismatches)
            if not args.allow_device_profile_mismatch:
                parser.error(
                    "device profile hardware mismatch: "
                    f"{details}; pass --allow_device_profile_mismatch to override"
                )
            print(f"Warning: continuing with a mismatched device profile: {details}")
        profile_model = device_profile.get("model") or {}
        profile_total_experts = int(profile_model.get("total_experts") or 0)
        args.tandem_all_experts_resident = bool(
            profile_total_experts
            and isinstance(args.gpu_expert_slots, int)
            and args.gpu_expert_slots >= profile_total_experts
        )
    args.cpu_infer_threads_requested = args.cpu_infer_threads
    args.cpu_infer_threads = resolve_cpu_infer_threads(args.cpu_infer_threads)
    if args.cpu_infer_threads is not None:
        Config().cpu_infer = int(args.cpu_infer_threads)
        print(
            f"CPUInfer threads: {Config().cpu_infer} "
            f"(requested={args.cpu_infer_threads_requested})"
        )
    heat_metadata = load_decode_heat_metadata(args.decode_heat_path)
    heat_threads = heat_metadata.get("cpu_infer_threads")
    if heat_threads is not None and int(heat_threads) != args.cpu_infer_threads:
        print(
            f"Note: --decode_heat_path was profiled with cpu_infer_threads={heat_threads}; "
            f"continuing with current cpu_infer_threads={args.cpu_infer_threads}"
        )
    marlin_gpu_ok = _cuda_marlin_supported(torch)
    if args.disable_tandem_scheduler:
        args.use_tandem_scheduler = False
    if args.static_tandem_placement:
        if args.tandem_mode in ('auto', 'dynamic'):
            if args.tandem_mode == 'dynamic':
                parser.error("--static_tandem_placement conflicts with --tandem_mode dynamic")
            print("Compatibility option --static_tandem_placement overrides --tandem_mode auto")
        args.tandem_mode = 'static'
    if isinstance(args.gpu_expert_slots, int) and int(args.gpu_expert_slots) == 0:
        if args.use_tandem_scheduler and args.tandem_mode in ('auto', 'dynamic', 'static'):
            print("GPU expert slot budget is 0; switching TandemMoE runtime mode to 'cpu'")
            args.tandem_mode = 'cpu'
    if not marlin_gpu_ok and not args.build_marlin_packed_store:
        if args.use_tandem_scheduler and args.tandem_mode in ('auto', 'dynamic', 'static'):
            print(
                "Active GPU either is unavailable or has compute capability < 8.0 "
                "(Marlin INT4 kernels require SM >= 8.0); falling back cleanly to 'cpu' MoE mode"
            )
            args.tandem_mode = 'cpu'
    if args.use_tandem_scheduler:
        args.tandem_requested_mode = args.tandem_mode
        if args.tandem_mode == 'auto':
            args.tandem_mode, args.tandem_auto_reason = _select_auto_tandem_mode(
                args,
                cuda_marlin_available=marlin_gpu_ok,
            )
            print(
                f"TandemMoE auto policy: {args.tandem_mode}; "
                f"reason: {args.tandem_auto_reason}"
            )
        if args.tandem_mode == 'dynamic':
            args.tandem_execution_mode = 'gpu'
            if args.tandem_prediction_policy is None:
                args.tandem_prediction_policy = 'deadline'
            if args.tandem_prediction_policy != 'deadline':
                parser.error("--tandem_mode dynamic requires --tandem_prediction_policy deadline")
            if args.transfer_chunks is None:
                args.transfer_chunks = 3
            if args.tandem_decision_interval is None:
                args.tandem_decision_interval = 12
            if args.tandem_lookahead_layers is None:
                args.tandem_lookahead_layers = 3
            if args.tandem_prefetch_materialize is None:
                args.tandem_prefetch_materialize = True
            if args.tandem_prefetch_replace is None:
                args.tandem_prefetch_replace = True
            if not args.decode_heat_path and not args.prefill_heat_init:
                args.prefill_heat_init = True
            if args.eager_tandem_materialize is None:
                args.eager_tandem_materialize = bool(args.decode_heat_path)
            args.static_tandem_placement = False
        elif args.tandem_mode == 'static':
            args.tandem_execution_mode = 'gpu'
            if args.tandem_prediction_policy not in (None, 'none'):
                parser.error("--tandem_mode static requires --tandem_prediction_policy none")
            if not args.decode_heat_path and not args.prefill_heat_init:
                parser.error(
                    "--tandem_mode static requires --decode_heat_path or --prefill_heat_init"
                )
            args.tandem_prediction_policy = 'none'
            args.transfer_chunks = 1 if args.transfer_chunks is None else args.transfer_chunks
            args.tandem_decision_interval = (
                32 if args.tandem_decision_interval is None else args.tandem_decision_interval
            )
            args.tandem_lookahead_layers = (
                0 if args.tandem_lookahead_layers is None else args.tandem_lookahead_layers
            )
            args.tandem_prefetch_materialize = False
            args.tandem_prefetch_replace = False
            if args.eager_tandem_materialize is None:
                args.eager_tandem_materialize = True
            args.static_tandem_placement = True
        else:
            args.tandem_execution_mode = 'cpu'
            if args.tandem_prediction_policy not in (None, 'none'):
                parser.error("--tandem_mode cpu requires --tandem_prediction_policy none")
            args.tandem_prediction_policy = 'none'
            args.transfer_chunks = 1 if args.transfer_chunks is None else args.transfer_chunks
            args.tandem_decision_interval = (
                32 if args.tandem_decision_interval is None else args.tandem_decision_interval
            )
            args.tandem_lookahead_layers = (
                0 if args.tandem_lookahead_layers is None else args.tandem_lookahead_layers
            )
            args.tandem_prefetch_materialize = False
            args.tandem_prefetch_replace = False
            args.eager_tandem_materialize = False
            args.static_tandem_placement = False
        print(f"TandemMoE runtime mode: {args.tandem_mode}")
    else:
        args.tandem_requested_mode = 'baseline'
        args.tandem_mode = 'baseline'
        args.tandem_prediction_policy = 'none'
        args.transfer_chunks = 1 if args.transfer_chunks is None else args.transfer_chunks
        args.tandem_decision_interval = (
            32 if args.tandem_decision_interval is None else args.tandem_decision_interval
        )
        args.tandem_lookahead_layers = (
            0 if args.tandem_lookahead_layers is None else args.tandem_lookahead_layers
        )
        args.tandem_prefetch_materialize = False
        args.tandem_prefetch_replace = False
        args.eager_tandem_materialize = False
    if args.build_marlin_packed_store:
        if not args.marlin_packed_store:
            parser.error("--build_marlin_packed_store requires --marlin_packed_store")
        args.use_tandem_scheduler = True
        args.disable_tandem_scheduler = False
        args.tandem_execution_mode = "gpu"
    
    torch.set_grad_enabled(False)
    
    # Load the tokenizer and model configuration.
    if args.model_path is None:
        args.model_path = input("Model path: ").strip()
    
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    
    # Retry with the slow tokenizer when the default tokenizer lacks a template.
    if tokenizer.chat_template is None:
        print("Warning: tokenizer has no chat template; retrying with use_fast=False")
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                args.model_path,
                trust_remote_code=True,
                use_fast=False
            )
            if tokenizer.chat_template is None:
                print("Warning: chat template is still unavailable; prompts will be encoded directly")
        except Exception as e:
            print(f"Failed to reload the tokenizer with a chat template: {e}")
    
    config = AutoConfig.from_pretrained(args.model_path, trust_remote_code=True)
    torch.set_default_dtype(config.torch_dtype)
    
    # Construct the model on the meta device before loading GGUF weights.
    with torch.device("meta"):
        if config.architectures[0] in custom_models:
            print(f"Using custom model implementation: {config.architectures[0]}")
            config._attn_implementation = _select_attn_implementation(config.architectures[0])

            model = custom_models[config.architectures[0]](config)
        else:
            from transformers import AutoModelForCausalLM
            model = AutoModelForCausalLM.from_config(
                config,
                trust_remote_code=True,
                attn_implementation=_select_attn_implementation(config.architectures[0]),
            )
    
    # Resolve the optimization rule.
    if args.optimize_config_path is None:
        if args.use_tandem_scheduler and args.tandem_execution_mode == 'gpu' and config.architectures[0] in gpu_tandem_optimize_rules:
            print(f"Using TandemMoE hybrid GPU rule: {config.architectures[0]}")
            args.optimize_config_path = gpu_tandem_optimize_rules[config.architectures[0]]
        elif config.architectures[0] in default_optimize_rules:
            print(f"Using default optimization rule: {config.architectures[0]}")
            args.optimize_config_path = default_optimize_rules[config.architectures[0]]
        else:
            args.optimize_config_path = input("Optimization rule path: ").strip()
    
    # Resolve the GGUF path.
    if args.gguf_path is None:
        args.gguf_path = input("GGUF path: ").strip()
    
    # Resolve expert cache capacity.
    num_experts = (
        getattr(config, "n_routed_experts", None)
        or getattr(config, "num_local_experts", None)
        or getattr(config, "num_experts", None)
    )
    if num_experts is None:
        raise ValueError("Model configuration does not define the number of experts")
    route_heat = None
    if args.gpu_expert_slots is not None and args.decode_heat_path:
        try:
            with open(args.decode_heat_path, encoding="utf-8") as handle:
                loaded_heat = json.load(handle)
            if isinstance(loaded_heat, dict):
                route_heat = loaded_heat
        except (OSError, ValueError) as exc:
            raise ValueError(
                f"Unable to read decode heat required by gpu_expert_slots: {exc}"
            ) from exc
    configured_total_slots = (
        int(args.gpu_expert_slots)
        if isinstance(args.gpu_expert_slots, int)
        else None
    )
    first_moe_layer = int(getattr(config, "first_k_dense_replace", 0) or 0)
    load_size = resolve_layer_cache_sizes(
        args.cache_size,
        args.layer_cache_sizes,
        num_layers=config.num_hidden_layers,
        num_experts=num_experts,
        total_slots=configured_total_slots,
        route_heat=route_heat,
        allow_zero_slots=configured_total_slots is not None,
        first_moe_layer=first_moe_layer,
    )
    if args.layer_cache_sizes:
        print(f"Expert cache: explicit per-layer capacity, total_slots={sum(load_size)}")
    elif isinstance(args.gpu_expert_slots, int):
        print(
            f"Expert cache: heat-optimized G_max={configured_total_slots}, "
            f"per_layer={','.join(map(str, load_size))}"
        )
    elif args.gpu_expert_slots == 'auto':
        print(
            f"Expert cache: automatic capacity probe, requested_total={sum(load_size)}, "
            "final G_max will be resolved immediately before CUDA cache allocation"
        )
    else:
        print(
            f"Expert cache: cache_size={args.cache_size}, "
            f"resolved_per_layer={load_size[0]}, total_slots={sum(load_size)}"
        )
    config.load_size = load_size
    config.prefetch_size = args.prefetch_size
    
    # Report the selected scheduler inputs.
    if isinstance(args.gpu_expert_slots, int) and int(args.gpu_expert_slots) == 0:
        if args.use_tandem_scheduler and args.tandem_mode in ('auto', 'dynamic', 'static'):
            print("GPU expert slot budget is 0; switching TandemMoE runtime mode to 'cpu'")
            args.tandem_mode = 'cpu'
    if args.use_tandem_scheduler:
        print("Using the TandemMoE scheduler")
        if args.performance_model_path:
            print(f"Performance model: {args.performance_model_path}")
    
    # Pass runtime policy settings through the model configuration.
    if isinstance(args.gpu_expert_slots, int) and int(args.gpu_expert_slots) == 0:
        if args.use_tandem_scheduler and args.tandem_mode in ('auto', 'dynamic', 'static'):
            print("GPU expert slot budget is 0; switching TandemMoE runtime mode to 'cpu'")
            args.tandem_mode = 'cpu'
    if args.use_tandem_scheduler:
        config.performance_model_path = args.performance_model_path
        config.use_tandem_scheduler = True
        config.tandem_requested_mode = args.tandem_requested_mode
        config.tandem_selected_mode = args.tandem_mode
        config.tandem_auto_reason = getattr(args, "tandem_auto_reason", None)
        config.tandem_auto_estimated_deadline_ms = getattr(
            args,
            "tandem_auto_estimated_deadline_ms",
            None,
        )
        config.tandem_auto_feasible_transfer_ratio = getattr(
            args,
            "tandem_auto_feasible_transfer_ratio",
            None,
        )
        config.tandem_auto_median_cpu_gpu_ratio = getattr(
            args,
            "tandem_auto_median_cpu_gpu_ratio",
            None,
        )
        config.gpu_memory_gb = args.gpu_memory_gb
        config.memory_ratio = args.memory_ratio
        config.tandem_auto_gpu_capacity = args.gpu_expert_slots == 'auto'
        config.tandem_gpu_capacity_requested_slots = sum(load_size)
        config.tandem_gpu_memory_reserve_gb = max(
            0.0,
            float(args.gpu_memory_reserve_gb),
        )
        config.tandem_gpu_memory_reserve_ratio = max(
            0.0,
            float(args.gpu_memory_reserve_ratio),
        )
        config.tandem_save_capacity_report = args.save_capacity_report
        config.tandem_route_heat = route_heat or {}
        config.tandem_layer_cache_explicit = bool(args.layer_cache_sizes)
        config.tandem_runtime_performance_path = args.save_runtime_performance_path
        config.tandem_execution_mode = args.tandem_execution_mode
        config.transfer_chunks = args.transfer_chunks
        config.tandem_cpu_runtime = args.enable_cpu_tandem_runtime
        config.tandem_decision_interval = args.tandem_decision_interval
        effective_dynamic_start = max(
            0,
            args.tandem_dynamic_start_tokens,
        )
        if (
            args.tandem_requested_mode == "auto"
            and args.max_new_tokens <= args.tandem_short_request_static_tokens
        ):
            effective_dynamic_start = max(
                effective_dynamic_start,
                args.max_new_tokens,
            )
        config.tandem_dynamic_start_tokens = effective_dynamic_start
        config.tandem_short_request_static_tokens = max(
            0,
            args.tandem_short_request_static_tokens,
        )
        config.eager_tandem_materialize = args.eager_tandem_materialize
        config.tandem_prefill_heat_init = args.prefill_heat_init
        config.tandem_prefill_heat_history = {}
        config.tandem_decode_heat_path = args.decode_heat_path
        config.tandem_save_decode_heat_path = args.save_decode_heat_path
        config.tandem_materialize_hit_threshold = args.tandem_materialize_hit_threshold
        config.tandem_host_candidates_per_layer = args.tandem_host_candidates_per_layer
        config.tandem_prefetch_materialize = args.tandem_prefetch_materialize
        config.tandem_prefetch_replace = args.tandem_prefetch_replace
        config.tandem_prefetch_reuse_horizon = args.tandem_prefetch_reuse_horizon
        config.tandem_stable_heat_coverage = args.tandem_stable_heat_coverage
        config.tandem_min_elastic_slots = args.tandem_min_elastic_slots
        config.tandem_replacement_margin = args.tandem_replacement_margin
        config.tandem_replacement_warmup_margin = args.tandem_replacement_warmup_margin
        config.tandem_replacement_warmup_tokens = args.tandem_replacement_warmup_tokens
        config.tandem_replacement_margin_decay_tokens = (
            args.tandem_replacement_margin_decay_tokens
        )
        config.tandem_replacement_cooldown = args.tandem_replacement_cooldown
        config.tandem_min_net_benefit_ms = args.tandem_min_net_benefit_ms
        config.tandem_prediction_policy = args.tandem_prediction_policy
        config.tandem_lookahead_layers = args.tandem_lookahead_layers
        config.tandem_prefetch_priority_threshold = args.tandem_prefetch_priority_threshold
        config.tandem_prefetch_confidence_threshold = args.tandem_prefetch_confidence_threshold
        config.tandem_min_transfer_chunk_bytes = args.tandem_min_transfer_chunk_bytes
        config.tandem_pinned_staging_slots = args.tandem_pinned_staging_slots
        config.tandem_gpu_full_hit_only = args.gpu_full_hit_only
        config.tandem_drop_cpu_top2 = args.drop_cpu_top2
        config.tandem_resident_only_fallback = args.resident_only_fallback
        config.tandem_static_placement = args.static_tandem_placement
        config.marlin_packed_store_path = args.marlin_packed_store
        config.build_marlin_packed_store = args.build_marlin_packed_store
    else:
        config.use_tandem_scheduler = False
        config.tandem_cpu_runtime = False
        config.tandem_execution_mode = 'none'
        config.transfer_chunks = 1
        config.tandem_runtime_performance_path = args.save_runtime_performance_path
        config.tandem_prefill_heat_init = args.prefill_heat_init
        config.tandem_save_decode_heat_path = args.save_decode_heat_path
        config.tandem_gpu_full_hit_only = args.gpu_full_hit_only
        config.tandem_drop_cpu_top2 = False
        config.tandem_resident_only_fallback = False
        config.tandem_static_placement = False
        config.tandem_prefetch_replace = False
        config.marlin_packed_store_path = args.marlin_packed_store
        config.build_marlin_packed_store = args.build_marlin_packed_store
    
    # Inject optimized operators and load GGUF weights.
    optimize_and_load_gguf(
        model,
        args.optimize_config_path,
        args.gguf_path,
        config,
    )
    # Pre-register all MoE router gates across model layers so cross-layer
    # lookahead works immediately from the first decode step on any MoE model.
    if getattr(config, "use_tandem_scheduler", False) and hasattr(model, "model") and hasattr(model.model, "layers"):
        registry = getattr(config, "tandem_gate_registry", None)
        if registry is None:
            registry = {}
            setattr(config, "tandem_gate_registry", registry)
        for l_idx, layer_mod in enumerate(model.model.layers):
            moe_mod = (
                getattr(layer_mod, "block_sparse_moe", None)
                or getattr(layer_mod, "mlp", None)
            )
            gate_mod = getattr(moe_mod, "gate", None) if moe_mod is not None else None
            if gate_mod is not None and (hasattr(moe_mod, "experts") or hasattr(moe_mod, "moe_kexperts")):
                registry[int(l_idx)] = gate_mod
                setattr(moe_mod, "_tandem_layer_idx", int(l_idx))
    if args.static_tandem_placement and args.eager_tandem_materialize:
        torch.cuda.synchronize()
        print("Static expert placement materialization complete")
    if args.build_marlin_packed_store:
        cache = KExpertsCache._instance
        if cache is None:
            raise RuntimeError("KExpertsCache was not initialized for packed store build")
        cache.build_marlin_packed_store(
            layers=_parse_index_spec(args.packed_store_layers),
            experts=_parse_index_spec(args.packed_store_experts),
            allocated_only=args.packed_store_allocated_only,
        )
        return

    # Resolve generation settings.
    try:
        model.generation_config = GenerationConfig.from_pretrained(args.model_path)
    except Exception as e:
        print(f"Unable to load generation_config.json; using defaults: {e}")
        model.generation_config = GenerationConfig(
            temperature=0.6,
            top_p=0.95,
            do_sample=True
        )
    
    if model.generation_config.pad_token_id is None:
        model.generation_config.pad_token_id = model.generation_config.eos_token_id
    if args.greedy_decode:
        model.generation_config.do_sample = False
    
    model.eval()
    
    # Load evaluation prompts.
    if args.prompt:
        prompts = list(args.prompt)
        print(f"\nUsing {len(prompts)} custom CLI prompt(s)")
    else:
        print("\nLoading evaluation prompts...")
        prompts = load_mtbench_dataset(
            args.num_samples,
            args.mtbench_path,
            args.mtbench_repeats,
            args.sample_offset,
        )
        print(f"Loaded {len(prompts)} prompts")
    
    # Run inference.
    print("\nStarting inference...")
    results = []
    decode_main_affinity_applied = False

    def configure_decode_main_thread():
        nonlocal decode_main_affinity_applied
        if decode_main_affinity_applied:
            return
        decode_main_affinity_applied = True
        try:
            affinity = bind_decode_main_thread(args.decode_main_cpu, torch)
        except Exception as exc:
            if args.decode_main_cpu == "auto":
                print(f"Automatic decode-thread affinity failed; keeping the current affinity: {exc}")
                return
            raise
        if affinity is None:
            print("Decode thread affinity: disabled")
        elif affinity.mode == "auto":
            print(
                f"Decode thread affinity: CPU {affinity.cpu}, "
                f"NUMA node {affinity.numa_node}, GPU PCI {affinity.pci_address}"
            )
        else:
            print(f"Decode thread affinity: CPU {affinity.cpu} (explicit)")

    for i, prompt in enumerate(prompts):
        print(f"\nPrompt {i+1}/{len(prompts)}: {prompt[:50]}...")
        
        messages = [{"role": "user", "content": prompt}]
        
        # Use the model's chat template when available.
        if tokenizer.chat_template is not None:
            try:
                input_tensor = tokenizer.apply_chat_template(
                    messages, add_generation_prompt=True, return_tensors="pt"
                )
            except Exception as e:
                print(f"Chat template failed; encoding the prompt directly: {e}")
                input_tensor = tokenizer.encode(prompt, return_tensors="pt")
        else:
            print("Encoding the prompt directly because no chat template is available")
            input_tensor = tokenizer.encode(prompt, return_tensors="pt")
        
        # Generate the response.
        generated = prefill_and_generate(
            model, 
            tokenizer, 
            input_tensor.cuda(),
            args.max_new_tokens,
            use_cuda_graph=False,
            decode_loop_fastpath=args.decode_loop_fastpath,
            ignore_eos=args.ignore_eos,
            stream_output=args.stream_output,
            after_first_decode=configure_decode_main_thread,
        )
        
        # Decode and retain the response.
        response = tokenizer.decode(generated[0], skip_special_tokens=True)
        results.append({
            "prompt": prompt,
            "response": response
        })
        
        print(f"Generation complete, length: {len(generated[0])} tokens")
    
    # Save responses.
    output_file = "mtbench_results.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"\nInference complete. Results saved to: {output_file}")

    if args.save_decode_heat_path:
        _export_decode_heat(
            args.save_decode_heat_path,
            KExpertsCache._instance,
            KExpertsCPU,
        )
        if os.path.exists(args.save_decode_heat_path):
            metadata_path = write_decode_heat_metadata(
                args.save_decode_heat_path,
                {
                    "format_version": 1,
                    "cpu_infer_threads": args.cpu_infer_threads,
                    "max_new_tokens": args.max_new_tokens,
                    "num_samples": args.num_samples,
                    "sample_offset": args.sample_offset,
                    "greedy_decode": bool(args.greedy_decode),
                    "ignore_eos": bool(args.ignore_eos),
                    "routing_semantics": "exact_topk",
                },
            )
            print(f"Decode heat metadata exported: {metadata_path}")
    if args.save_runtime_performance_path:
        cache = KExpertsCache._instance
        if cache is not None and cache.performance_model is not None:
            cache.performance_model.save_runtime_measurements(
                args.save_runtime_performance_path
            )
        elif KExpertsCPU.TANDEM_RUNTIME is not None:
            KExpertsCPU.TANDEM_RUNTIME.performance_model.save_runtime_measurements(
                args.save_runtime_performance_path
            )


if __name__ == '__main__':
    main()

