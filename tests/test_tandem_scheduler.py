from pathlib import Path
import sys

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ktransformers.operators.tandem_scheduler import TandemScheduler


class FakePerformanceModel:
    expert_size_bytes = 1

    def __init__(self, cpu_time=2.0, gpu_time=1.0, transfer_time=5.0):
        self.cpu_time = cpu_time
        self.gpu_time = gpu_time
        self.transfer_time = transfer_time

    def get_cpu_exec_time(self, expert_uid, token_count):
        return self.cpu_time * token_count

    def get_gpu_exec_time(self, expert_uid, token_count):
        return self.gpu_time * token_count

    def get_transfer_time(self, expert_uid):
        return self.transfer_time


def make_scheduler(
    model,
    *,
    max_gpu_experts=2,
    reuse_horizon=16,
    expert_size_bytes=None,
    num_gpu_devices=1,
    prefetch_replace=False,
):
    return TandemScheduler(
        performance_model=model,
        num_layers=3,
        num_experts_per_layer=4,
        gpu_memory_gb=1.0,
        memory_ratio=1.0,
        max_gpu_experts_per_layer=max_gpu_experts,
        expert_size_bytes=expert_size_bytes,
        num_gpu_devices=num_gpu_devices,
        prefetch_replace=prefetch_replace,
        prefetch_confidence_threshold=0.0,
        prefetch_reuse_horizon=reuse_horizon,
        top_k=1,
    )


def test_deadline_excludes_target_layer_execution_time():
    scheduler = make_scheduler(
        FakePerformanceModel(cpu_time=10.0, gpu_time=1.0, transfer_time=5.0),
        reuse_horizon=32,
    )
    selected = scheduler.build_deadline_prefetches(
        layer_idx=0,
        multi_layer_predictions={1: {0: {"count": 1, "prob": 1.0}}},
        multi_layer_expected_times={1: 100.0},
        remaining_time=1.0,
    )

    assert selected == []


def test_replacement_margin_decays_after_static_warmup():
    scheduler = TandemScheduler(
        performance_model=FakePerformanceModel(),
        num_layers=3,
        num_experts_per_layer=4,
        replacement_margin=1.0,
        replacement_warmup_margin=1.5,
        replacement_warmup_tokens=128,
        replacement_margin_decay_tokens=128,
    )

    scheduler.decode_step = 128
    assert scheduler._effective_replacement_margin() == 1.5
    scheduler.decode_step = 192
    assert scheduler._effective_replacement_margin() == 1.25
    scheduler.decode_step = 256
    assert scheduler._effective_replacement_margin() == 1.0


def test_begin_request_resets_only_request_local_dynamic_state():
    scheduler = make_scheduler(FakePerformanceModel())
    scheduler.decode_step = 37
    scheduler.deferred_prefetches[(2, 2)] = {
        "prob": 0.4,
        "token_count": 1.0,
        "first_seen_layer": 1.0,
        "last_seen_layer": 2.0,
    }
    scheduler.last_replacement_step[2] = 31
    scheduler.layer_heat[2][2] = 3.5
    scheduler.layer_allocations[2]["gpu"].add(2)

    scheduler.begin_request()

    assert scheduler.decode_step == 0
    assert scheduler.deferred_prefetches == {}
    assert scheduler.last_replacement_step == {}
    assert scheduler.layer_heat[2][2] == 3.5
    assert 2 in scheduler.layer_allocations[2]["gpu"]


def test_infeasible_target_skips_future_router_execution():
    scheduler = make_scheduler(
        FakePerformanceModel(cpu_time=10.0, gpu_time=1.0, transfer_time=100.0),
        reuse_horizon=16,
    )

    class CountingGate(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def forward(self, hidden_states):
            self.calls += 1
            return torch.zeros(
                *hidden_states.shape[:-1],
                scheduler.num_experts_per_layer,
            )

    gate = CountingGate()
    predictions = scheduler.predict_multi_layer_experts(
        current_layer_idx=0,
        hidden_states=torch.zeros(1, 1, 4),
        layers={1: gate},
        max_prefetch_layers=1,
        remaining_time=5.0,
    )

    assert predictions == {}
    assert gate.calls == 0


def test_reuse_aware_utility_rejects_cold_and_accepts_hot_experts():
    scheduler = make_scheduler(
        FakePerformanceModel(cpu_time=2.0, gpu_time=1.0, transfer_time=10.0),
        reuse_horizon=16,
    )
    predictions = {
        1: {
            0: {"count": 1, "prob": 1.0},
            1: {"count": 1, "prob": 1.0},
            2: {"count": 1, "prob": 1.0},
            3: {"count": 1, "prob": 1.0},
        }
    }

    cold = scheduler.build_deadline_prefetches(
        layer_idx=0,
        multi_layer_predictions=predictions,
        multi_layer_expected_times={1: 1.0},
        remaining_time=20.0,
    )
    assert cold == []

    scheduler.layer_heat[1] = {0: 100}
    hot = scheduler.build_deadline_prefetches(
        layer_idx=0,
        multi_layer_predictions=predictions,
        multi_layer_expected_times={1: 1.0},
        remaining_time=20.0,
    )
    assert [item[0] for item in hot] == [0]


def test_prefetch_selection_respects_remaining_gpu_capacity():
    scheduler = make_scheduler(
        FakePerformanceModel(cpu_time=10.0, gpu_time=1.0, transfer_time=1.0),
        max_gpu_experts=1,
        reuse_horizon=16,
    )
    scheduler.layer_allocations[1]["cpu"].discard(3)
    scheduler.layer_allocations[1]["gpu"].add(3)

    selected = scheduler.build_deadline_prefetches(
        layer_idx=0,
        multi_layer_predictions={
            1: {
                0: {"count": 1, "prob": 1.0},
                1: {"count": 1, "prob": 1.0},
            }
        },
        multi_layer_expected_times={1: 1.0},
        remaining_time=20.0,
    )

    assert selected == []


def test_prefetch_replacement_selects_cold_resident_victim():
    scheduler = make_scheduler(
        FakePerformanceModel(cpu_time=10.0, gpu_time=1.0, transfer_time=1.0),
        max_gpu_experts=1,
        reuse_horizon=16,
        prefetch_replace=True,
    )
    scheduler.layer_allocations[1]["cpu"].discard(3)
    scheduler.layer_allocations[1]["gpu"].add(3)
    scheduler.layer_heat[1] = {3: 1}
    scheduler.decode_step = 256

    selected = scheduler.build_deadline_prefetches(
        layer_idx=0,
        multi_layer_predictions={
            1: {
                0: {"count": 2, "prob": 1.0},
            }
        },
        multi_layer_expected_times={1: 1.0},
        remaining_time=20.0,
    )

    assert len(selected) == 1
    assert selected[0][:4] == (0, "gpu", 1, selected[0][3])
    assert selected[0][4] == 3


def test_initial_heat_populates_runtime_value_model_and_protects_hot_residents():
    scheduler = make_scheduler(
        FakePerformanceModel(cpu_time=10.0, gpu_time=1.0, transfer_time=1.0),
        max_gpu_experts=3,
        prefetch_replace=True,
    )
    heat = {
        0: {0: 100, 1: 30, 2: 10, 3: 1},
        1: {0: 90, 1: 20, 2: 5, 3: 1},
        2: {0: 80, 1: 20, 2: 8, 3: 1},
    }

    scheduler.initial_allocation(heat)

    assert abs(sum(scheduler.layer_heat[0].values()) - 16.0) < 1e-6
    assert scheduler.layer_heat[0][0] > scheduler.layer_heat[0][1]
    assert scheduler.protected_gpu_experts[0]
    assert scheduler.protected_gpu_experts[0] <= scheduler.layer_allocations[0]["gpu"]
    assert (
        len(scheduler.layer_allocations[0]["gpu"])
        - len(scheduler.protected_gpu_experts[0])
        == 0
    )


def test_full_gpu_layer_has_no_useless_elastic_slot():
    scheduler = make_scheduler(
        FakePerformanceModel(cpu_time=10.0, gpu_time=1.0, transfer_time=1.0),
        max_gpu_experts=4,
        prefetch_replace=True,
    )
    scheduler.initial_allocation(
        {
            0: {0: 4, 1: 3, 2: 2, 3: 1},
            1: {0: 4, 1: 3, 2: 2, 3: 1},
            2: {0: 4, 1: 3, 2: 2, 3: 1},
        }
    )

    assert scheduler.layer_allocations[1]["cpu"] == set()
    assert scheduler.protected_gpu_experts[1] == {
        0,
        1,
        2,
        3,
    }


def test_runtime_heat_adapts_away_from_offline_prior():
    scheduler = make_scheduler(
        FakePerformanceModel(cpu_time=10.0, gpu_time=1.0, transfer_time=1.0),
        max_gpu_experts=2,
        reuse_horizon=4,
        prefetch_replace=True,
    )
    scheduler.initial_allocation(
        {
            0: {0: 100, 1: 1},
            1: {0: 100, 1: 1},
            2: {0: 100, 1: 1},
        }
    )

    for _ in range(12):
        scheduler.update_layer_heat(0, {1: 1})

    assert scheduler.layer_heat[0][1] > scheduler.layer_heat[0][0]


def test_prefetch_replacement_never_evicts_stable_protected_resident():
    scheduler = make_scheduler(
        FakePerformanceModel(cpu_time=10.0, gpu_time=1.0, transfer_time=1.0),
        max_gpu_experts=2,
        reuse_horizon=16,
        prefetch_replace=True,
    )
    scheduler.layer_allocations[1]["cpu"] = {0, 1}
    scheduler.layer_allocations[1]["gpu"] = {2, 3}
    scheduler.layer_heat[1] = {2: 1, 3: 100}
    scheduler.protected_gpu_experts[1] = {3}

    selected = scheduler.build_deadline_prefetches(
        layer_idx=0,
        multi_layer_predictions={
            1: {
                0: {"count": 2, "prob": 1.0},
            }
        },
        multi_layer_expected_times={1: 1.0},
        remaining_time=20.0,
    )

    assert len(selected) == 1
    assert selected[0][4] == 2


def test_prefetch_keeps_static_residency_when_replacement_has_no_net_benefit():
    scheduler = make_scheduler(
        FakePerformanceModel(cpu_time=10.0, gpu_time=1.0, transfer_time=1.0),
        max_gpu_experts=1,
        reuse_horizon=16,
        prefetch_replace=True,
    )
    scheduler.layer_allocations[1]["cpu"].discard(3)
    scheduler.layer_allocations[1]["gpu"].add(3)
    scheduler.layer_heat[1] = {3: 100}

    selected = scheduler.build_deadline_prefetches(
        layer_idx=0,
        multi_layer_predictions={
            1: {
                0: {"count": 1, "prob": 1.0},
            }
        },
        multi_layer_expected_times={1: 1.0},
        remaining_time=20.0,
    )

    assert selected == []


def test_low_confidence_candidate_is_deferred_and_promoted_when_reconfirmed():
    scheduler = TandemScheduler(
        performance_model=FakePerformanceModel(
            cpu_time=10.0,
            gpu_time=1.0,
            transfer_time=1.0,
        ),
        num_layers=3,
        num_experts_per_layer=4,
        gpu_memory_gb=1.0,
        memory_ratio=1.0,
        max_gpu_experts_per_layer=1,
        prefetch_confidence_threshold=0.6,
        prefetch_reuse_horizon=16,
        top_k=2,
    )

    deferred = scheduler.build_deadline_prefetches(
        layer_idx=0,
        multi_layer_predictions={2: {1: {"count": 1, "prob": 0.4}}},
        multi_layer_expected_times={1: 5.0, 2: 5.0},
        remaining_time=5.0,
    )
    assert deferred == []
    assert (2, 1) in scheduler.deferred_prefetches

    promoted = scheduler.build_deadline_prefetches(
        layer_idx=1,
        multi_layer_predictions={1: {1: {"count": 1, "prob": 0.8}}},
        multi_layer_expected_times={1: 5.0},
        remaining_time=5.0,
    )
    assert len(promoted) == 1
    assert promoted[0][0] == 1
    assert (2, 1) not in scheduler.deferred_prefetches


def test_cold_start_keeps_gpu_capacity_for_prediction_backed_prefetches():
    scheduler = make_scheduler(FakePerformanceModel())
    scheduler.initial_allocation()

    assert scheduler.layer_allocations[0]["gpu"] == set()
    assert scheduler._gpu_slots_available(0) == scheduler.max_gpu_experts


def test_runtime_packed_size_controls_gpu_capacity():
    scheduler = make_scheduler(
        FakePerformanceModel(),
        max_gpu_experts=4,
        expert_size_bytes=128 * 1024 * 1024,
    )

    assert scheduler.expert_size_bytes == 128 * 1024 * 1024
    assert scheduler.max_gpu_experts_total == 8
    assert scheduler.max_gpu_experts == 2


def test_multi_gpu_capacity_counts_each_device_budget():
    scheduler = make_scheduler(
        FakePerformanceModel(),
        max_gpu_experts=4,
        expert_size_bytes=128 * 1024 * 1024,
        num_gpu_devices=2,
    )

    assert scheduler.max_gpu_experts_total == 16
    assert scheduler.max_gpu_experts == 4


def test_layer_specific_capacities_are_filled_independently():
    scheduler = TandemScheduler(
        performance_model=FakePerformanceModel(cpu_time=10.0, gpu_time=1.0),
        num_layers=3,
        num_experts_per_layer=4,
        gpu_memory_gb=1.0,
        memory_ratio=1.0,
        max_gpu_experts_per_layer=4,
        layer_gpu_capacities=[2, 4, 1],
        top_k=1,
    )
    scheduler.initial_allocation(
        {
            0: {0: 10, 1: 8, 2: 2, 3: 1},
            1: {0: 4, 1: 3, 2: 2, 3: 1},
            2: {0: 9, 1: 1, 2: 1, 3: 1},
        }
    )

    assert [
        len(scheduler.layer_allocations[layer_idx]["gpu"])
        for layer_idx in range(3)
    ] == [2, 4, 1]
    assert [scheduler._gpu_slots_available(layer_idx) for layer_idx in range(3)] == [0, 0, 0]


def test_first_chunk_deadline_admits_pipelined_large_expert():
    # Full transfer is 12ms > 5ms deadline, but with transfer_chunks=3,
    # first chunk takes 4ms <= 5ms deadline and should be admitted.
    scheduler = TandemScheduler(
        performance_model=FakePerformanceModel(
            cpu_time=10.0,
            gpu_time=1.0,
            transfer_time=12.0,
        ),
        num_layers=3,
        num_experts_per_layer=4,
        gpu_memory_gb=1.0,
        memory_ratio=1.0,
        max_gpu_experts_per_layer=2,
        expert_size_bytes=90 * (1 << 20),
        transfer_chunks=3,
        prefetch_confidence_threshold=0.5,
        prefetch_reuse_horizon=16,
        top_k=2,
    )
    scheduler.layer_heat[1] = {0: 100}

    selected = scheduler.build_deadline_prefetches(
        layer_idx=0,
        multi_layer_predictions={1: {0: {"count": 1, "prob": 0.8}}},
        multi_layer_expected_times={1: 5.0},
        remaining_time=5.0,
    )
    tel = scheduler.get_telemetry()
    assert len(selected) == 1
    assert tel["full_deadline_met"] == 0
    assert tel["first_chunk_deadline_met"] == 1


def test_deferred_multi_step_fusion_and_no_defer_ablation():
    model = FakePerformanceModel(cpu_time=10.0, gpu_time=1.0, transfer_time=1.0)
    # With deferred enabled: two borderline sightings (0.50 -> 0.56 vs 0.60 threshold) fuse & promote
    sched_defer = TandemScheduler(
        performance_model=model,
        num_layers=4,
        num_experts_per_layer=4,
        max_gpu_experts_per_layer=2,
        prefetch_confidence_threshold=0.60,
        enable_deferred_prefetch=True,
        top_k=2,
    )
    s1 = sched_defer.build_deadline_prefetches(
        layer_idx=0,
        multi_layer_predictions={2: {1: {"count": 1, "prob": 0.50}}},
        multi_layer_expected_times={1: 5.0, 2: 5.0},
        remaining_time=5.0,
    )
    assert s1 == []
    s2 = sched_defer.build_deadline_prefetches(
        layer_idx=1,
        multi_layer_predictions={1: {1: {"count": 1, "prob": 0.56}}},
        multi_layer_expected_times={1: 5.0},
        remaining_time=5.0,
    )
    assert len(s2) == 1
    assert sched_defer.get_telemetry()["deferred_promoted"] == 1

    # With deferred disabled: once rejected at layer 0, dropped for this decode step
    sched_nodefer = TandemScheduler(
        performance_model=model,
        num_layers=4,
        num_experts_per_layer=4,
        max_gpu_experts_per_layer=2,
        prefetch_confidence_threshold=0.60,
        enable_deferred_prefetch=False,
        top_k=2,
    )
    n1 = sched_nodefer.build_deadline_prefetches(
        layer_idx=0,
        multi_layer_predictions={2: {1: {"count": 1, "prob": 0.50}}},
        multi_layer_expected_times={1: 5.0, 2: 5.0},
        remaining_time=5.0,
    )
    assert n1 == []
    n2 = sched_nodefer.build_deadline_prefetches(
        layer_idx=1,
        multi_layer_predictions={1: {1: {"count": 1, "prob": 0.80}}},
        multi_layer_expected_times={1: 5.0},
        remaining_time=5.0,
    )
    assert n2 == []


def test_margin_gate_filters_by_boundary_probability_gap():
    scheduler = TandemScheduler(
        performance_model=FakePerformanceModel(cpu_time=10.0, gpu_time=1.0, transfer_time=1.0),
        num_layers=3,
        num_experts_per_layer=4,
        max_gpu_experts_per_layer=2,
        prefetch_gate_mode="margin",
        prefetch_margin_threshold=0.15,
        top_k=2,
    )

    class FixedLogitGate(torch.nn.Module):
        def forward(self, hidden_states):
            # Softmax([3.0, 1.4, 1.35, -2.0]) -> p0~0.79, p1~0.105, p2~0.100 (p0 margin ~0.69, p1 margin ~0.005)
            logits = torch.tensor([[3.0, 1.4, 1.35, -2.0]], dtype=torch.float32)
            return logits.expand(hidden_states.reshape(-1, hidden_states.shape[-1]).shape[0], -1)

    demand = scheduler.predict_next_layer_demand(1, torch.zeros(1, 1, 4), FixedLogitGate(), top_k=2)
    assert demand[0]["margin"] > 0.5
    assert demand[1]["margin"] < 0.05
    selected = scheduler.build_deadline_prefetches(
        layer_idx=0,
        multi_layer_predictions={1: demand},
        multi_layer_expected_times={1: 5.0},
        remaining_time=5.0,
    )
    assert [item[0] for item in selected] == [0]
