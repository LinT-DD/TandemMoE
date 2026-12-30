import json
import math
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from tandem_policy import (
    decode_heat_metadata_path,
    load_decode_heat_metadata,
    parse_cpu_infer_threads,
    parse_expert_cache_size,
    recommend_cpu_infer_threads,
    resolve_cpu_infer_threads,
    resolve_layer_cache_sizes,
    select_tandem_policy,
    write_decode_heat_metadata,
)


def write_profile(path, *, cpu, gpu, transfer, rows=4):
    path.write_text(
        json.dumps(
            {
                str(index): {
                    "cpu_exec": cpu,
                    "gpu_exec": gpu,
                    "cpu_to_gpu": transfer,
                }
                for index in range(rows)
            }
        ),
        encoding="utf-8",
    )


def test_auto_selects_dynamic_when_transfer_meets_deadline(tmp_path):
    profile = tmp_path / "perf.json"
    write_profile(profile, cpu=4.0, gpu=1.0, transfer=5.0)

    decision = select_tandem_policy(
        performance_model_path=str(profile),
        decode_heat_path=None,
        prefill_heat_init=False,
        lookahead_layers=3,
    )

    assert decision.mode == "dynamic"
    assert decision.feasible_transfer_ratio == 1.0


def test_auto_selects_static_for_short_request_with_heat(tmp_path):
    profile = tmp_path / "perf.json"
    heat = tmp_path / "heat.json"
    write_profile(profile, cpu=4.0, gpu=1.0, transfer=5.0)
    heat.write_text('{"0": {"0": 10, "1": 2}}', encoding="utf-8")

    decision = select_tandem_policy(
        performance_model_path=str(profile),
        decode_heat_path=str(heat),
        prefill_heat_init=False,
        lookahead_layers=3,
        request_tokens=256,
        short_request_static_tokens=256,
    )

    assert decision.mode == "static"
    assert "request budget 256 <= 256" in decision.reason
    assert decision.feasible_transfer_ratio == 1.0


def test_auto_selects_static_when_calibrated_capacity_holds_every_expert(tmp_path):
    profile = tmp_path / "perf.json"
    heat = tmp_path / "heat.json"
    write_profile(profile, cpu=4.0, gpu=1.0, transfer=5.0)
    heat.write_text('{"0": {"0": 10, "1": 2}}', encoding="utf-8")

    decision = select_tandem_policy(
        performance_model_path=str(profile),
        decode_heat_path=str(heat),
        prefill_heat_init=False,
        lookahead_layers=3,
        request_tokens=2048,
        short_request_static_tokens=256,
        all_experts_resident=True,
    )

    assert decision.mode == "static"
    assert "holds every model expert" in decision.reason


def test_auto_keeps_dynamic_for_short_request_without_heat(tmp_path):
    profile = tmp_path / "perf.json"
    write_profile(profile, cpu=4.0, gpu=1.0, transfer=5.0)

    decision = select_tandem_policy(
        performance_model_path=str(profile),
        decode_heat_path=None,
        prefill_heat_init=False,
        lookahead_layers=3,
        request_tokens=256,
        short_request_static_tokens=256,
    )

    assert decision.mode == "dynamic"


def test_auto_selects_cpu_for_compact_experts_when_transfer_is_infeasible(tmp_path):
    profile = tmp_path / "perf.json"
    write_profile(profile, cpu=0.28, gpu=0.1, transfer=7.3)

    decision = select_tandem_policy(
        performance_model_path=str(profile),
        decode_heat_path=None,
        prefill_heat_init=False,
        lookahead_layers=3,
        cpu_gpu_ratio_threshold=3.0,
    )

    assert decision.mode == "cpu"
    assert math.isclose(decision.median_cpu_gpu_ratio, 2.8)


def test_auto_selects_static_for_large_experts_with_heat(tmp_path):
    profile = tmp_path / "perf.json"
    heat = tmp_path / "heat.json"
    write_profile(profile, cpu=9.0, gpu=0.8, transfer=120.0)
    heat.write_text('{"0": {"0": 10, "1": 2}}', encoding="utf-8")

    decision = select_tandem_policy(
        performance_model_path=str(profile),
        decode_heat_path=str(heat),
        prefill_heat_init=False,
        lookahead_layers=3,
    )

    assert decision.mode == "static"
    assert decision.feasible_transfer_ratio == 0.0


def test_auto_does_not_treat_empty_heat_as_a_static_placement_signal(tmp_path):
    profile = tmp_path / "perf.json"
    heat = tmp_path / "heat.json"
    write_profile(profile, cpu=9.0, gpu=0.8, transfer=120.0)
    heat.write_text("{}", encoding="utf-8")

    decision = select_tandem_policy(
        performance_model_path=str(profile),
        decode_heat_path=str(heat),
        prefill_heat_init=False,
        lookahead_layers=3,
    )

    assert decision.mode == "cpu"


def test_auto_selects_cpu_without_profile():
    decision = select_tandem_policy(
        performance_model_path=None,
        decode_heat_path=None,
        prefill_heat_init=False,
    )

    assert decision.mode == "cpu"


def test_cpu_thread_parser_accepts_auto_and_rejects_too_few_threads():
    assert parse_cpu_infer_threads("auto") == "auto"
    assert parse_cpu_infer_threads("20") == 20
    try:
        parse_cpu_infer_threads("1")
    except ValueError:
        pass
    else:
        raise AssertionError("one CPUInfer thread should be rejected")


def test_expert_cache_auto_resolves_to_all_model_experts():
    assert parse_expert_cache_size("auto") == "auto"
    assert resolve_layer_cache_sizes(
        "auto",
        None,
        num_layers=3,
        num_experts=8,
    ) == [8, 8, 8]


def test_uniform_expert_cache_is_clamped_and_layer_override_is_validated():
    assert resolve_layer_cache_sizes(
        16,
        None,
        num_layers=2,
        num_experts=8,
    ) == [8, 8]
    assert resolve_layer_cache_sizes(
        4,
        "2,3",
        num_layers=2,
        num_experts=8,
    ) == [2, 3]
    try:
        resolve_layer_cache_sizes(
            4,
            "2,9",
            num_layers=2,
            num_experts=8,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("per-layer cache sizes above expert count must fail")


def test_total_slot_budget_uses_route_heat_marginal_coverage():
    capacities = resolve_layer_cache_sizes(
        "auto",
        None,
        num_layers=2,
        num_experts=4,
        total_slots=6,
        route_heat={
            "0": {"0": 100, "1": 90, "2": 80, "3": 70},
            "1": {"0": 100, "1": 20, "2": 10, "3": 1},
        },
    )

    assert capacities == [4, 2]


def test_total_slot_budget_without_heat_is_balanced():
    assert resolve_layer_cache_sizes(
        "auto",
        None,
        num_layers=3,
        num_experts=4,
        total_slots=8,
    ) == [3, 3, 2]


def test_cpu_thread_recommendation_uses_one_socket_physical_cores(tmp_path):
    for cpu_idx, package_id, core_id in [
        (0, 0, 0),
        (1, 0, 1),
        (2, 1, 0),
        (3, 1, 1),
    ]:
        topology = tmp_path / f"cpu{cpu_idx}" / "topology"
        topology.mkdir(parents=True)
        (topology / "physical_package_id").write_text(
            str(package_id),
            encoding="ascii",
        )
        (topology / "core_id").write_text(str(core_id), encoding="ascii")

    assert recommend_cpu_infer_threads(topology_root=tmp_path) == 2
    assert isinstance(resolve_cpu_infer_threads("auto"), int)


def test_decode_heat_metadata_round_trip(tmp_path):
    heat_path = tmp_path / "heat.json"
    heat_path.write_text('{"0": {"0": 1}}', encoding="utf-8")

    metadata_path = write_decode_heat_metadata(
        str(heat_path),
        {"cpu_infer_threads": 20},
    )

    assert metadata_path == decode_heat_metadata_path(str(heat_path))
    assert load_decode_heat_metadata(str(heat_path))["cpu_infer_threads"] == 20


def test_partial_layer_slot_budget_assigns_hottest_layers_on_edge_gpu():
    capacities = resolve_layer_cache_sizes(
        "auto",
        None,
        num_layers=4,
        num_experts=8,
        total_slots=2,
        route_heat={
            "0": {"0": 10},
            "1": {"0": 95},
            "2": {"0": 20},
            "3": {"0": 80},
        },
        allow_zero_slots=True,
    )

    assert capacities == [0, 1, 0, 1]
    assert resolve_layer_cache_sizes(
        "auto",
        None,
        num_layers=4,
        num_experts=8,
        total_slots=0,
        allow_zero_slots=True,
    ) == [0, 0, 0, 0]


def test_cgroup_cpu_quota_caps_recommended_threads(tmp_path):
    topo = tmp_path / "cpu_topo"
    for cpu_idx in range(16):
        topology = topo / f"cpu{cpu_idx}" / "topology"
        topology.mkdir(parents=True)
        (topology / "physical_package_id").write_text("0", encoding="ascii")
        (topology / "core_id").write_text(str(cpu_idx), encoding="ascii")

    cg_v2 = tmp_path / "cg_v2"
    cg_v2.mkdir(parents=True)
    (cg_v2 / "cpu.max").write_text("600000 100000\n", encoding="ascii")
    assert recommend_cpu_infer_threads(topology_root=topo, cgroup_root=cg_v2) == 6

    cg_v1 = tmp_path / "cg_v1"
    cg_v1.mkdir(parents=True)
    (cg_v1 / "cpu.cfs_quota_us").write_text("400000\n", encoding="ascii")
    (cg_v1 / "cpu.cfs_period_us").write_text("100000\n", encoding="ascii")
    assert recommend_cpu_infer_threads(topology_root=topo, cgroup_root=cg_v1) == 4


def test_chunked_transfer_admits_dynamic_policy_for_coarse_experts(tmp_path):
    profile = tmp_path / "perf_coarse.json"
    write_profile(profile, cpu=3.0, gpu=0.2, transfer=14.0)

    unchunked = select_tandem_policy(
        performance_model_path=str(profile),
        decode_heat_path=None,
        prefill_heat_init=True,
        lookahead_layers=3,
        transfer_chunks=1,
    )
    assert unchunked.mode == "static"

    chunked = select_tandem_policy(
        performance_model_path=str(profile),
        decode_heat_path=None,
        prefill_heat_init=True,
        lookahead_layers=3,
        transfer_chunks=3,
    )
    assert chunked.mode == "dynamic"
    assert chunked.feasible_transfer_ratio == 1.0


def test_zero_profile_selects_dynamic_when_cuda_marlin_available():
    decision = select_tandem_policy(
        performance_model_path=None,
        decode_heat_path=None,
        prefill_heat_init=False,
        cuda_marlin_available=True,
    )
    assert decision.mode == "dynamic"


def test_hybrid_dense_prefix_layers_receive_zero_gpu_expert_slots():
    # DeepSeek-V2/V3 style: layer 0 is dense (first_moe_layer=1)
    capacities = resolve_layer_cache_sizes(
        "auto",
        None,
        num_layers=4,
        num_experts=8,
        total_slots=9,
        first_moe_layer=1,
    )
    assert capacities == [0, 3, 3, 3]
    assert resolve_layer_cache_sizes(
        "auto",
        None,
        num_layers=4,
        num_experts=8,
        first_moe_layer=2,
    ) == [0, 0, 8, 8]
