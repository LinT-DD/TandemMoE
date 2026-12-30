"""
TandemMoE scheduler: performance-model-guided CPU/GPU load balancing.
"""
import time
import torch
from typing import Dict, List, Set, Tuple, Optional
from collections import defaultdict
import heapq
import numpy as np


class TandemScheduler:
    """Performance-model-guided CPU/GPU expert scheduler."""
    
    def __init__(self, performance_model, num_layers: int, num_experts_per_layer: int,
                 gpu_memory_gb: float = 24.0, memory_ratio: float = 0.3,
                 beta: float = 0.2, t_cpu_to_gpu_ratio: float = 32.0,
                 t_cpu_to_gpu_base: float = 32.0,
                 max_gpu_experts_per_layer: Optional[int] = None,
                 expert_size_bytes: Optional[int] = None,
                  num_gpu_devices: int = 1,
                  prediction_policy: str = "deadline",
                  prefetch_priority_threshold: float = 0.0,
                  prefetch_confidence_threshold: float = -1.0,
                  prefetch_gate_mode: str = "confidence",
                  prefetch_margin_threshold: float = 0.08,
                  enable_deadline_check: bool = True,
                  enable_deferred_prefetch: bool = True,
                  eager_unthrottled_replace: bool = False,
                  chunk_setup_ms: float = 0.0,
                  transfer_chunks: int = 1,
                  min_transfer_chunk_bytes: int = 1 << 20,
                  prefetch_reuse_horizon: int = 32,
                  prefetch_replace: bool = False,
                  stable_heat_coverage: float = 1.0,
                  min_elastic_slots: int = 1,
                  replacement_margin: float = 1.0,
                  replacement_warmup_margin: float = 1.5,
                  replacement_warmup_tokens: int = 128,
                  replacement_margin_decay_tokens: int = 128,
                  replacement_cooldown: int = 8,
                  min_net_benefit_ms: float = 0.0,
                  layer_gpu_capacities: Optional[List[int]] = None,
                  top_k: int = 2,
                  first_moe_layer: int = 0):
        """
        Args:
            performance_model: Expert performance model.
            num_layers: Number of model layers.
            num_experts_per_layer: Number of routed experts per layer.
            gpu_memory_gb: Available GPU memory in GiB.
            memory_ratio: Fraction of GPU memory available to expert weights.
            beta: Expert super-hot threshold as a workload share.
            t_cpu_to_gpu_ratio: Transfer-to-GPU-execution time ratio.
            t_cpu_to_gpu_base: Baseline CPU-to-GPU transfer time in milliseconds.
        """
        self.performance_model = performance_model
        self.num_layers = num_layers
        self.num_experts_per_layer = num_experts_per_layer
        self.beta = beta
        self.t_cpu_to_gpu_ratio = t_cpu_to_gpu_ratio
        self.t_cpu_to_gpu_base = t_cpu_to_gpu_base
        self.prediction_policy = prediction_policy
        self.prefetch_priority_threshold = prefetch_priority_threshold
        self.prefetch_confidence_threshold = prefetch_confidence_threshold
        self.prefetch_gate_mode = str(prefetch_gate_mode or "confidence").lower()
        self.prefetch_margin_threshold = float(prefetch_margin_threshold)
        self.enable_deadline_check = bool(enable_deadline_check)
        self.enable_deferred_prefetch = bool(enable_deferred_prefetch)
        self.eager_unthrottled_replace = bool(eager_unthrottled_replace)
        self.chunk_setup_ms = max(0.0, float(chunk_setup_ms))
        self.transfer_chunks = max(1, int(transfer_chunks))
        self.min_transfer_chunk_bytes = max(1, int(min_transfer_chunk_bytes))
        self.prefetch_reuse_horizon = max(1, int(prefetch_reuse_horizon))
        self.heat_decay = 0.5 ** (1.0 / self.prefetch_reuse_horizon)
        self.prefetch_replace = bool(prefetch_replace)
        self.stable_heat_coverage = min(1.0, max(0.0, float(stable_heat_coverage)))
        self.min_elastic_slots = max(0, int(min_elastic_slots))
        self.replacement_margin = max(1.0, float(replacement_margin))
        self.replacement_warmup_margin = max(
            self.replacement_margin,
            float(replacement_warmup_margin),
        )
        self.replacement_warmup_tokens = max(
            0,
            int(replacement_warmup_tokens),
        )
        self.replacement_margin_decay_tokens = max(
            0,
            int(replacement_margin_decay_tokens),
        )
        self.replacement_cooldown = max(0, int(replacement_cooldown))
        self.min_net_benefit_ms = max(0.0, float(min_net_benefit_ms))
        self.top_k = max(1, int(top_k))
        self.first_moe_layer = max(0, int(first_moe_layer))
        # A current-layer migration cannot hide its H2D transfer. Keep it disabled
        # until a residency-aware migration path is implemented.
        self.enable_runtime_migrations = False
        
        # The cache is partitioned by layer, so capacity is tracked per layer.
        if expert_size_bytes is None:
            expert_size_bytes = performance_model.expert_size_bytes
        expert_size_bytes = max(1, int(expert_size_bytes))
        self.expert_size_bytes = expert_size_bytes
        self.num_gpu_devices = max(1, int(num_gpu_devices))
        gpu_memory_bytes = (
            gpu_memory_gb
            * 1024
            * 1024
            * 1024
            * memory_ratio
            * self.num_gpu_devices
        )
        self.max_gpu_experts_total = max(1, int(gpu_memory_bytes / expert_size_bytes))
        fair_per_layer_limit = max(1, self.max_gpu_experts_total // max(1, num_layers))
        if max_gpu_experts_per_layer is None:
            max_gpu_experts_per_layer = fair_per_layer_limit
        else:
            max_gpu_experts_per_layer = min(max_gpu_experts_per_layer, fair_per_layer_limit)
        self.max_gpu_experts = min(num_experts_per_layer, max(1, int(max_gpu_experts_per_layer)))
        if layer_gpu_capacities is None:
            self.layer_gpu_capacities = [self.max_gpu_experts] * num_layers
        else:
            if len(layer_gpu_capacities) != num_layers:
                raise ValueError(
                    f"layer_gpu_capacities must contain {num_layers} entries"
                )
            self.layer_gpu_capacities = [
                min(num_experts_per_layer, max(0, int(capacity)))
                for capacity in layer_gpu_capacities
            ]
            self.max_gpu_experts = max(self.layer_gpu_capacities, default=0)
        
        # Per-layer expert placement: {layer_idx: {"cpu": set(), "gpu": set()}}.
        self.layer_allocations: Dict[int, Dict[str, Set[int]]] = {
            i: {'cpu': set(), 'gpu': set()} for i in range(num_layers)
        }
        
        # Per-layer route heat: {layer_idx: {expert_idx: token_count}}.
        self.layer_heat: Dict[int, Dict[int, float]] = {
            i: {} for i in range(num_layers)
        }
        
        # Per-layer experts ordered from hottest to coldest.
        self.layer_sorted_experts: Dict[int, Dict[str, List[int]]] = {
            i: {'cpu': [], 'gpu': []} for i in range(num_layers)
        }
        
        # All experts start on the CPU until placement is initialized.
        for layer_idx in range(num_layers):
            self.layer_allocations[layer_idx]['cpu'] = set(range(num_experts_per_layer))
        
        self.deferred_prefetches: Dict[Tuple[int, int], Dict[str, float]] = {}
        self.dropped_without_defer: Set[Tuple[int, int, int]] = set()
        self.protected_gpu_experts: Dict[int, Set[int]] = {
            i: set() for i in range(num_layers)
        }
        self.decode_step = 0
        self.last_replacement_step: Dict[int, int] = {}
        self.telemetry: Dict[str, float] = {}
        self.reset_telemetry()
        self.layer_expected_windows = []
        self.layer_upper_windows = []
        for layer_idx in range(self.num_layers):
            windows = []
            for expert_idx in range(self.num_experts_per_layer):
                expert_uid = layer_idx * self.num_experts_per_layer + expert_idx
                windows.append(
                    max(
                        self.performance_model.get_cpu_exec_time(expert_uid, 1),
                        self.performance_model.get_gpu_exec_time(expert_uid, 1),
                    )
                )
            ordered = sorted(windows)
            self.layer_expected_windows.append(
                ordered[len(ordered) // 2] if ordered else 0.0
            )
            self.layer_upper_windows.append(max(windows, default=0.0))

    def reset_telemetry(self) -> None:
        self.telemetry = {
            "predicted_candidates": 0,
            "gate_admitted": 0,
            "gate_filtered": 0,
            "deferred_enqueued": 0,
            "deferred_promoted": 0,
            "dropped_no_defer": 0,
            "utility_positive": 0,
            "deadline_checked": 0,
            "full_deadline_met": 0,
            "first_chunk_deadline_met": 0,
            "deadline_admitted": 0,
            "deadline_rejected": 0,
            "prefetches_selected": 0,
            "prefetches_committed": 0,
            "replacements_committed": 0,
            "router_predict_calls": 0,
            "scheduler_time_ms": 0.0,
        }

    def get_telemetry(self) -> Dict[str, float]:
        return dict(self.telemetry)

    def _effective_transfer_chunks(self) -> int:
        """Bound chunk granularity so tiny chunks do not dominate scheduling cost."""
        if self.transfer_chunks <= 1:
            return 1
        if getattr(self, "allow_fine_chunks", False):
            return int(self.transfer_chunks)
        expert_size = max(
            int(getattr(self, "expert_size_bytes", 0) or 0),
            int(getattr(self.performance_model, "expert_size_bytes", 0) or 0),
        )
        if expert_size <= 1:
            return min(self.transfer_chunks, 3)
        # Each gate/up/down projection forms a pipelineable stage; cap by minimum
        # useful chunk bytes across the expert.
        size_limited = max(1, expert_size // self.min_transfer_chunk_bytes)
        return max(1, min(self.transfer_chunks, size_limited, 3))

    def _gpu_slots_available(self, layer_idx: int) -> int:
        return max(
            0,
            self.layer_gpu_capacities[layer_idx]
            - len(self.layer_allocations[layer_idx]["gpu"]),
        )

    def _expected_prefetch_reuse(
        self,
        layer_idx: int,
        expert_idx: int,
        predicted_count: int,
        predicted_total: int,
    ) -> float:
        """Estimate future reuse from observed target-layer routing heat."""
        heat = self.layer_heat[layer_idx]
        historical_total = sum(heat.values())
        expert_demand = heat.get(expert_idx, 0) + max(0, predicted_count)
        total_demand = historical_total + max(1, predicted_total)
        route_share = expert_demand / max(1, total_demand)
        return max(1.0, self.prefetch_reuse_horizon * self.top_k * route_share)

    def _resident_execution_value(self, layer_idx: int, expert_idx: int) -> float:
        """Estimate CPU time saved by keeping a resident expert on the GPU."""
        heat = self.layer_heat[layer_idx]
        historical_total = sum(heat.values())
        route_share = heat.get(expert_idx, 0) / max(1, historical_total)
        expected_reuse = max(1.0, self.prefetch_reuse_horizon * self.top_k * route_share)
        expert_uid = layer_idx * self.num_experts_per_layer + expert_idx
        cpu_time = self.performance_model.get_cpu_exec_time(expert_uid, 1)
        gpu_time = self.performance_model.get_gpu_exec_time(expert_uid, 1)
        return expected_reuse * max(0.0, cpu_time - gpu_time)

    def _effective_replacement_margin(self) -> float:
        if self.decode_step <= self.replacement_warmup_tokens:
            return self.replacement_warmup_margin
        if self.replacement_margin_decay_tokens <= 0:
            return self.replacement_margin
        decay_step = self.decode_step - self.replacement_warmup_tokens
        progress = min(
            1.0,
            decay_step / self.replacement_margin_decay_tokens,
        )
        return (
            self.replacement_warmup_margin
            + progress
            * (self.replacement_margin - self.replacement_warmup_margin)
        )

    def _can_any_transfer_meet_upper_deadline(
        self,
        current_layer_idx: int,
        target_layer_idx: int,
        remaining_time: float,
    ) -> bool:
        """Skip router prediction when even the fastest H2D copy cannot arrive."""
        cpu_experts = self.layer_allocations[target_layer_idx]["cpu"]
        if not cpu_experts:
            return False
        if not self.enable_deadline_check:
            return True
        effective_chunks = max(1, self._effective_transfer_chunks())
        minimum_transfer = min(
            self.performance_model.get_transfer_time(
                target_layer_idx * self.num_experts_per_layer + expert_idx
            )
            / effective_chunks
            + (self.chunk_setup_ms if effective_chunks > 1 else 0.0)
            for expert_idx in cpu_experts
        )
        upper_deadline = remaining_time + sum(
            self.layer_upper_windows[layer_idx]
            for layer_idx in range(current_layer_idx + 1, target_layer_idx)
        )
        return minimum_transfer <= upper_deadline

    def _refresh_stable_protection(
        self,
        layer_idx: int,
        heat: Dict[int, int],
        gpu_experts: List[int],
    ) -> None:
        """Protect the heat-dominant resident set and leave bounded elastic slots."""
        protected = self.protected_gpu_experts[layer_idx]
        protected.clear()
        if not self.prefetch_replace or not heat or not gpu_experts:
            return

        can_receive_prefetch = (
            layer_idx > 0
            and bool(self.layer_allocations[layer_idx]["cpu"])
        )
        elastic_slots = min(
            self.min_elastic_slots if can_receive_prefetch else 0,
            len(gpu_experts),
        )
        max_protected = max(0, len(gpu_experts) - elastic_slots)
        if max_protected <= 0 or self.stable_heat_coverage <= 0:
            return

        total_heat = sum(max(0, int(count)) for count in heat.values())
        target_heat = total_heat * self.stable_heat_coverage
        covered_heat = 0
        for expert_idx in sorted(
            gpu_experts,
            key=lambda item: heat.get(item, 0),
            reverse=True,
        ):
            if len(protected) >= max_protected:
                break
            protected.add(int(expert_idx))
            covered_heat += max(0, int(heat.get(expert_idx, 0)))
            if covered_heat >= target_heat:
                break

    def commit_prefetches(self, prefetches: List[Tuple[int, str, int, float]]) -> None:
        """Publish only cache-accepted prefetches as GPU allocations."""
        for prefetch_item in prefetches:
            expert_idx, target_device, target_layer_idx = prefetch_item[:3]
            if target_device != "gpu" or target_layer_idx >= self.num_layers:
                continue
            gpu_experts = self.layer_allocations[target_layer_idx]["gpu"]
            victim_idx = prefetch_item[4] if len(prefetch_item) >= 5 else None
            if victim_idx is not None and int(victim_idx) != int(expert_idx):
                victim_idx = int(victim_idx)
                gpu_experts.discard(victim_idx)
                self.layer_allocations[target_layer_idx]["cpu"].add(victim_idx)
                if victim_idx in self.layer_sorted_experts[target_layer_idx]["gpu"]:
                    self.layer_sorted_experts[target_layer_idx]["gpu"].remove(victim_idx)
                if victim_idx not in self.layer_sorted_experts[target_layer_idx]["cpu"]:
                    self.layer_sorted_experts[target_layer_idx]["cpu"].append(victim_idx)
                self.last_replacement_step[target_layer_idx] = self.decode_step
            if (
                expert_idx not in gpu_experts
                and len(gpu_experts) >= self.layer_gpu_capacities[target_layer_idx]
            ):
                continue
            self.telemetry["prefetches_committed"] += 1
            if victim_idx is not None and int(victim_idx) != int(expert_idx):
                self.telemetry["replacements_committed"] += 1
            self.layer_allocations[target_layer_idx]["cpu"].discard(expert_idx)
            gpu_experts.add(expert_idx)
            if expert_idx in self.layer_sorted_experts[target_layer_idx]["cpu"]:
                self.layer_sorted_experts[target_layer_idx]["cpu"].remove(expert_idx)
            if expert_idx not in self.layer_sorted_experts[target_layer_idx]["gpu"]:
                self.layer_sorted_experts[target_layer_idx]["gpu"].append(expert_idx)
                self.layer_sorted_experts[target_layer_idx]["gpu"].sort(
                    key=lambda item: self.layer_heat[target_layer_idx].get(item, 0),
                    reverse=True,
                )
            self.layer_sorted_experts[target_layer_idx]["cpu"].sort(
                key=lambda item: self.layer_heat[target_layer_idx].get(item, 0),
                reverse=True,
            )
    
    def initial_allocation(self, layer_heat_history: Optional[Dict[int, Dict[int, int]]] = None):
        """
        Build the initial CPU/GPU placement from route heat.

        Args:
            layer_heat_history: Historical route counts by layer and expert.
        """
        if layer_heat_history is None:
            layer_heat_history = {}

        # A uniform cold-start allocation pins arbitrary experts (usually expert
        # zero) into every per-layer cache. That leaves no capacity for the first
        # prediction-backed prefetches, while providing no routing signal. Keep
        # cold caches on CPU until decode/prefill heat is available.
        if not layer_heat_history:
            for layer_idx in range(self.num_layers):
                experts = list(range(self.num_experts_per_layer))
                self.layer_allocations[layer_idx]["cpu"] = set(experts)
                self.layer_allocations[layer_idx]["gpu"] = set()
                self.layer_sorted_experts[layer_idx]["cpu"] = experts
                self.layer_sorted_experts[layer_idx]["gpu"] = []
                self.layer_heat[layer_idx] = {}
                self.protected_gpu_experts[layer_idx].clear()
            print("Initial placement has no route heat; GPU slots remain available for prefetch")
            return

        # Allocate each layer independently within its capacity.
        total_gpu_experts = 0

        for layer_idx in range(self.num_layers):
            # Read historical heat for this layer.
            heat = layer_heat_history.get(layer_idx, {})
            if not heat:
                # Use a uniform prior when only some layers have profile data.
                heat = {i: 1 for i in range(self.num_experts_per_layer)}
            heat_total = sum(max(0, int(count)) for count in heat.values())
            prior_scale = self.prefetch_reuse_horizon / max(1, heat_total)
            self.layer_heat[layer_idx] = {
                int(expert_idx): max(0, int(token_count)) * prior_scale
                for expert_idx, token_count in heat.items()
            }
            
            # Compute the total routed workload.
            total_workload = sum(heat.values())
            if total_workload == 0:
                total_workload = self.num_experts_per_layer
            
            # Identify expert super-hot (ESH) entries.
            esh = set()
            for expert_idx, token_count in heat.items():
                if token_count / total_workload >= self.beta:
                    esh.add(expert_idx)
            
            # Balance estimated CPU and GPU execution time.
            experts = list(range(self.num_experts_per_layer))
            
            # Process experts from hottest to coldest.
            experts_sorted = sorted(experts, key=lambda x: heat.get(x, 0), reverse=True)
            
            # Estimate each expert's execution time on both devices.
            cpu_times = {}
            gpu_times = {}
            for expert_idx in experts_sorted:
                expert_uid = layer_idx * self.num_experts_per_layer + expert_idx
                token_count = heat.get(expert_idx, 1)
                cpu_times[expert_idx] = self.performance_model.get_cpu_exec_time(expert_uid, token_count)
                gpu_times[expert_idx] = self.performance_model.get_gpu_exec_time(expert_uid, token_count)
            
            # Place ESH experts first, then greedily balance remaining work.
            cpu_experts = []
            gpu_experts = []
            cpu_total_time = 0.0
            gpu_total_time = 0.0
            layer_capacity = self.layer_gpu_capacities[layer_idx]

            esh_sorted = sorted(esh, key=lambda x: heat.get(x, 0), reverse=True)
            for expert_idx in esh_sorted:
                if len(gpu_experts) < layer_capacity:
                    gpu_experts.append(expert_idx)
                    gpu_total_time += gpu_times[expert_idx]
                else:
                    cpu_experts.append(expert_idx)
                    cpu_total_time += cpu_times[expert_idx]

            # Place the remaining experts.
            non_esh = [e for e in experts_sorted if e not in esh]
            for expert_idx in non_esh:
                expert_uid = layer_idx * self.num_experts_per_layer + expert_idx
                cpu_time = cpu_times[expert_idx]
                gpu_time = gpu_times[expert_idx]
                
                # Prefer GPU placement when it has capacity and lower cost.
                if len(gpu_experts) < layer_capacity and gpu_time < cpu_time:
                    if cpu_total_time > gpu_total_time + gpu_time:
                        gpu_experts.append(expert_idx)
                        gpu_total_time += gpu_time
                    elif cpu_total_time + cpu_time <= gpu_total_time:
                        cpu_experts.append(expert_idx)
                        cpu_total_time += cpu_time
                    else:
                        # Choose the placement with the lower projected total.
                        if (cpu_total_time + cpu_time) < (gpu_total_time + gpu_time):
                            cpu_experts.append(expert_idx)
                            cpu_total_time += cpu_time
                        else:
                            if len(gpu_experts) < layer_capacity:
                                gpu_experts.append(expert_idx)
                                gpu_total_time += gpu_time
                            else:
                                cpu_experts.append(expert_idx)
                                cpu_total_time += cpu_time
                else:
                    cpu_experts.append(expert_idx)
                    cpu_total_time += cpu_time
            
            if len(gpu_experts) < layer_capacity:
                remaining = sorted(
                    cpu_experts,
                    key=lambda expert_idx: (
                        cpu_times[expert_idx] - gpu_times[expert_idx],
                        heat.get(expert_idx, 0),
                    ),
                    reverse=True,
                )
                for expert_idx in remaining:
                    if len(gpu_experts) >= layer_capacity:
                        break
                    if gpu_times[expert_idx] >= cpu_times[expert_idx]:
                        continue
                    cpu_experts.remove(expert_idx)
                    cpu_total_time -= cpu_times[expert_idx]
                    gpu_experts.append(expert_idx)
                    gpu_total_time += gpu_times[expert_idx]

            # Publish the placement.
            self.layer_allocations[layer_idx]['cpu'] = set(cpu_experts)
            self.layer_allocations[layer_idx]['gpu'] = set(gpu_experts)
            total_gpu_experts += len(gpu_experts)
            
            # Store hot-to-cold order for replacement decisions.
            self.layer_sorted_experts[layer_idx]['cpu'] = sorted(
                cpu_experts, key=lambda x: heat.get(x, 0), reverse=True
            )
            self.layer_sorted_experts[layer_idx]['gpu'] = sorted(
                gpu_experts, key=lambda x: heat.get(x, 0), reverse=True
            )
            self._refresh_stable_protection(layer_idx, heat, gpu_experts)
        
        print(
            f"Initial placement complete: gpu_experts={total_gpu_experts}, "
            f"layer_slots={sum(self.layer_gpu_capacities)}, "
            f"per_layer_range={min(self.layer_gpu_capacities)}-{max(self.layer_gpu_capacities)}, "
            f"protected={sum(len(items) for items in self.protected_gpu_experts.values())}, "
            f"elastic={total_gpu_experts - sum(len(items) for items in self.protected_gpu_experts.values())}, "
            f"global_limit={self.max_gpu_experts_total}"
        )
    
    def update_heat(self, layer_idx: int, expert_idx: int, token_count: int):
        """Update decayed route heat for one layer."""
        if expert_idx not in self.layer_heat[layer_idx]:
            self.layer_heat[layer_idx][expert_idx] = 0
        self.layer_heat[layer_idx][expert_idx] += token_count

    def update_layer_heat(
        self,
        layer_idx: int,
        token_counts: Dict[int, int],
    ) -> None:
        """Apply one decay step, then add all routes observed for this layer."""
        heat = self.layer_heat[layer_idx]
        for known_expert in list(heat):
            decayed = heat[known_expert] * self.heat_decay
            if decayed < 1e-6:
                heat.pop(known_expert, None)
            else:
                heat[known_expert] = decayed
        for expert_idx, token_count in token_counts.items():
            if token_count > 0:
                self.update_heat(layer_idx, expert_idx, token_count)

    def observe_routes(
        self,
        layer_idx: int,
        token_counts: Dict[int, int],
    ) -> None:
        """Advance decode time and update route heat without running prediction."""
        if layer_idx == self.first_moe_layer:
            self.decode_step += 1
        self.update_layer_heat(layer_idx, token_counts)

    def begin_request(self) -> None:
        """Reset request-local policy state while preserving learned heat/layout."""
        self.decode_step = 0
        self.deferred_prefetches.clear()
        self.dropped_without_defer.clear()
        self.last_replacement_step.clear()
    
    def get_allocation(self, layer_idx: int, expert_idx: int) -> str:
        """Return the current device placement for an expert."""
        if expert_idx in self.layer_allocations[layer_idx]['gpu']:
            return 'gpu'
        return 'cpu'
    
    def predict_next_layer_experts(self, next_layer_idx: int, hidden_states: torch.Tensor,
                                    next_layer_gate: Optional[torch.nn.Module] = None,
                                    top_k: Optional[int] = None) -> Dict[int, int]:
        """
        Predict expert demand for a future layer.
        """
        prediction = self.predict_next_layer_demand(
            next_layer_idx, hidden_states, next_layer_gate, top_k
        )
        return {idx: data["count"] for idx, data in prediction.items()}

    def predict_next_layer_demand(self, next_layer_idx: int, hidden_states: torch.Tensor,
                                  next_layer_gate: Optional[torch.nn.Module] = None,
                                  top_k: Optional[int] = None) -> Dict[int, Dict[str, float]]:
        """Predict future expert demand with probability for TandemMoE-style prefetching."""
        if top_k is None:
            top_k = self.top_k
        if next_layer_idx >= self.num_layers or next_layer_gate is None:
            return {}

        hidden_states_for_gate = hidden_states
        if hidden_states.dim() == 2:
            hidden_states_flat = hidden_states
            hidden_states_for_gate = hidden_states.unsqueeze(0)
        else:
            hidden_states_flat = hidden_states.reshape(-1, hidden_states.shape[-1])

        with torch.no_grad():
            self.telemetry["router_predict_calls"] += 1
            routing_probs = None
            try:
                router_out = next_layer_gate(hidden_states_for_gate)
            except Exception:
                router_out = next_layer_gate(hidden_states_flat)
            if isinstance(router_out, tuple):
                first = router_out[0]
                if torch.is_tensor(first) and first.dtype in (torch.int32, torch.int64, torch.long):
                    selected_experts = first
                    routing_weights = router_out[1] if len(router_out) > 1 else torch.ones_like(first, dtype=torch.float)
                else:
                    router_logits = first
                    routing_probs = torch.nn.functional.softmax(router_logits, dim=-1, dtype=torch.float)
                    routing_weights, selected_experts = torch.topk(routing_probs, top_k, dim=-1)
            else:
                routing_probs = torch.nn.functional.softmax(router_out, dim=-1, dtype=torch.float)
                routing_weights, selected_experts = torch.topk(routing_probs, top_k, dim=-1)

            if routing_weights.dtype != torch.float:
                routing_weights = routing_weights.float()
            raw_weights = routing_weights.clone()
            denom = routing_weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            routing_weights = routing_weights / denom

            margins_cpu = None
            if self.prefetch_gate_mode == "margin":
                if routing_probs is None and hasattr(next_layer_gate, "weight") and next_layer_gate.weight is not None:
                    w_gate = next_layer_gate.weight
                    full_logits = torch.nn.functional.linear(
                        hidden_states_flat.to(device=w_gate.device, dtype=torch.float32),
                        w_gate.to(dtype=torch.float32),
                    )
                    routing_probs = torch.nn.functional.softmax(full_logits, dim=-1, dtype=torch.float32)
                if routing_probs is not None and routing_probs.shape[-1] > top_k:
                    top_k_plus_1 = torch.topk(routing_probs, top_k + 1, dim=-1).values
                    k_plus_1 = top_k_plus_1[..., -1:]
                    gathered = torch.gather(routing_probs, -1, selected_experts.reshape(-1, top_k).long())
                    margin_tensor = (gathered - k_plus_1).clamp_min(0.0)
                    margins_cpu = margin_tensor.reshape(-1).detach().cpu().tolist()
                else:
                    min_w = raw_weights.min(dim=-1, keepdim=True).values
                    margin_tensor = (raw_weights - min_w).clamp_min(0.0)
                    margins_cpu = margin_tensor.reshape(-1).detach().cpu().tolist()

            demand = {}
            selected_cpu = selected_experts.reshape(-1).detach().cpu().tolist()
            weights_cpu = routing_weights.reshape(-1).detach().cpu().tolist()
            for flat_idx, (expert_idx, prob) in enumerate(zip(selected_cpu, weights_cpu)):
                expert_idx = int(expert_idx)
                if expert_idx < 0 or expert_idx >= self.num_experts_per_layer:
                    continue
                item = demand.setdefault(
                    expert_idx,
                    {"count": 0, "prob_sum": 0.0, "prob": 0.0, "margin_sum": 0.0, "margin": 0.0},
                )
                item["count"] += 1
                item["prob_sum"] += float(prob)
                if margins_cpu is not None:
                    item["margin_sum"] += float(margins_cpu[flat_idx])
            for item in demand.values():
                cnt = max(1, item["count"])
                item["prob"] = item["prob_sum"] / cnt
                item["margin"] = item["margin_sum"] / cnt
            return demand

    def build_deadline_prefetches(self, layer_idx: int,
                                  multi_layer_predictions: Dict[int, Dict[int, Dict[str, float]]],
                                  multi_layer_expected_times: Dict[int, float],
                                  remaining_time: float) -> List[Tuple[int, str, int, float]]:
        """Build priority/deadline filtered prefetches from TandemMoE prediction."""
        expired = [
            key
            for key in self.deferred_prefetches
            if key[0] <= layer_idx
        ]
        for key in expired:
            self.deferred_prefetches.pop(key, None)
        if self.dropped_without_defer:
            self.dropped_without_defer = {
                item
                for item in self.dropped_without_defer
                if item[0] == self.decode_step and item[1] > layer_idx
            }
        candidates_by_layer = defaultdict(list)
        effective_chunks = self._effective_transfer_chunks()
        max_offset = max(multi_layer_predictions, default=0)
        prefix_expected = {0: 0.0}
        running_expected = 0.0
        for offset in range(1, max_offset + 1):
            prefix_expected[offset] = running_expected
            running_expected += multi_layer_expected_times.get(offset, 0.0)

        for offset, predicted in multi_layer_predictions.items():
            target_layer_idx = layer_idx + offset
            if target_layer_idx >= self.num_layers:
                continue

            # The transfer must complete before the target layer starts. Counting
            # the target layer itself makes late transfers appear feasible.
            deadline = remaining_time + prefix_expected.get(offset, 0.0)
            available_slots = self._gpu_slots_available(target_layer_idx)
            predicted_total = sum(
                max(0, int(item.get("count", 0))) for item in predicted.values()
            )

            for expert_idx, pred in predicted.items():
                if self.get_allocation(target_layer_idx, expert_idx) == 'gpu':
                    continue
                if available_slots <= 0 and not self.prefetch_replace:
                    continue
                self.telemetry["predicted_candidates"] += 1
                prob = float(pred.get("prob", 0.0))
                margin_score = float(pred.get("margin", 0.0))
                token_count = int(pred.get("count", 0))
                deferred_key = (target_layer_idx, int(expert_idx))
                drop_key = (self.decode_step, target_layer_idx, int(expert_idx))
                if not self.enable_deferred_prefetch and drop_key in self.dropped_without_defer:
                    self.telemetry["dropped_no_defer"] += 1
                    continue

                confidence_threshold = self.prefetch_confidence_threshold
                if confidence_threshold < 0:
                    confidence_threshold = min(
                        1.0,
                        1.0 / self.top_k,
                    )

                previous = (
                    self.deferred_prefetches.get(deferred_key)
                    if self.enable_deferred_prefetch
                    else None
                )
                effective_prob = prob
                was_deferred_before = previous is not None
                if (
                    was_deferred_before
                    and previous.get("last_seen_layer", float(layer_idx)) < float(layer_idx)
                    and prob >= 0.70 * confidence_threshold
                ):
                    sightings = int(previous.get("sightings", 1)) + 1
                    fused = (
                        0.75 * prob
                        + 0.25 * float(previous.get("prob", prob))
                        + 0.06 * min(2, sightings - 1)
                    )
                    effective_prob = min(1.0, max(prob, fused))

                if self.prefetch_gate_mode == "eager":
                    gate_pass = token_count > 0
                    ranking_conf = 1.0
                elif self.prefetch_gate_mode == "margin":
                    gate_pass = (margin_score >= self.prefetch_margin_threshold) and (token_count > 0)
                    ranking_conf = max(1e-3, margin_score)
                else:
                    gate_pass = (effective_prob >= confidence_threshold) and (token_count > 0)
                    ranking_conf = effective_prob

                if not gate_pass:
                    self.telemetry["gate_filtered"] += 1
                    if self.enable_deferred_prefetch:
                        self.telemetry["deferred_enqueued"] += 1
                        self.deferred_prefetches[deferred_key] = {
                            "prob": prob,
                            "token_count": float(token_count),
                            "first_seen_layer": (
                                previous["first_seen_layer"]
                                if previous is not None
                                else float(layer_idx)
                            ),
                            "last_seen_layer": float(layer_idx),
                            "sightings": (
                                int(previous.get("sightings", 1)) + 1
                                if previous is not None
                                else 1
                            ),
                        }
                    else:
                        self.dropped_without_defer.add(drop_key)
                    continue

                self.telemetry["gate_admitted"] += 1
                self.deferred_prefetches.pop(deferred_key, None)
                expert_uid = target_layer_idx * self.num_experts_per_layer + expert_idx
                cpu_time = self.performance_model.get_cpu_exec_time(expert_uid, token_count)
                gpu_time = self.performance_model.get_gpu_exec_time(expert_uid, token_count)
                transfer_time = self.performance_model.get_transfer_time(expert_uid)
                if self.eager_unthrottled_replace:
                    benefit = max(0.01, cpu_time - gpu_time)
                else:
                    expected_reuse = self._expected_prefetch_reuse(
                        target_layer_idx, expert_idx, token_count, predicted_total
                    )
                    benefit = expected_reuse * (cpu_time - gpu_time) - transfer_time
                if benefit <= 0 or transfer_time <= 0:
                    continue
                self.telemetry["utility_positive"] += 1
                priority = (
                    (benefit / max(transfer_time, 1e-6))
                    if (self.eager_unthrottled_replace or not self.enable_deadline_check)
                    else (ranking_conf * benefit / transfer_time) / (offset + 1)
                )
                if not self.eager_unthrottled_replace and not self.enable_deadline_check:
                    priority = ranking_conf * benefit / max(transfer_time, 1e-6)
                if priority <= self.prefetch_priority_threshold:
                    continue

                self.telemetry["deadline_checked"] += 1
                full_feasible = transfer_time <= deadline
                first_chunk_time = (
                    transfer_time / max(1, effective_chunks)
                    + (self.chunk_setup_ms if effective_chunks > 1 else 0.0)
                )
                chunk_feasible = first_chunk_time <= deadline
                if full_feasible:
                    self.telemetry["full_deadline_met"] += 1
                if chunk_feasible:
                    self.telemetry["first_chunk_deadline_met"] += 1

                deferred_tail_feasible = True
                if was_deferred_before and self.enable_deadline_check and not full_feasible and offset < 2:
                    exposed_tail_stall = max(0.0, transfer_time - deadline - gpu_time)
                    deferred_tail_feasible = exposed_tail_stall < max(0.0, cpu_time - gpu_time)

                is_deadline_admitted = (
                    True
                    if not self.enable_deadline_check
                    else (
                        (chunk_feasible and deferred_tail_feasible)
                        if effective_chunks > 1
                        else full_feasible
                    )
                )
                if is_deadline_admitted:
                    if was_deferred_before:
                        self.telemetry["deferred_promoted"] += 1
                    candidates_by_layer[target_layer_idx].append(
                        {
                            "priority": priority,
                            "benefit": benefit,
                            "prob": prob,
                            "token_count": float(token_count),
                            "deadline": deadline,
                            "transfer_time": transfer_time,
                            "first_chunk_time": first_chunk_time,
                            "expert_idx": int(expert_idx),
                            "target_device": "gpu",
                            "target_layer_idx": target_layer_idx,
                        }
                    )
                else:
                    self.telemetry["deadline_rejected"] += 1
                    if not self.enable_deferred_prefetch:
                        self.dropped_without_defer.add(drop_key)
                    else:
                        self.telemetry["deferred_enqueued"] += 1
                        self.deferred_prefetches[deferred_key] = {
                            "prob": prob,
                            "token_count": float(token_count),
                            "first_seen_layer": (
                                previous["first_seen_layer"]
                                if previous is not None
                                else float(layer_idx)
                            ),
                            "last_seen_layer": float(layer_idx),
                            "sightings": (
                                int(previous.get("sightings", 1)) + 1
                                if previous is not None
                                else 1
                            ),
                        }

        candidates = []
        for target_layer_idx, layer_candidates in candidates_by_layer.items():
            available_slots = self._gpu_slots_available(target_layer_idx)
            layer_candidates.sort(
                key=lambda item: item["priority"],
                reverse=True,
            )
            replacement_slots = 0
            cooldown_active = (
                self.replacement_cooldown > 0
                and target_layer_idx in self.last_replacement_step
                and self.decode_step - self.last_replacement_step[target_layer_idx]
                < self.replacement_cooldown
            )
            protected_residents = self.protected_gpu_experts[target_layer_idx]
            if self.prefetch_replace and not cooldown_active:
                replacement_slots = sum(
                    1
                    for expert_idx in self.layer_allocations[target_layer_idx]["gpu"]
                    if int(expert_idx) not in protected_residents
                )
            layer_budget = available_slots + replacement_slots
            if len(layer_candidates) > layer_budget:
                layer_candidates = heapq.nlargest(
                    layer_budget,
                    layer_candidates,
                    key=lambda item: item["priority"],
                )

            protected_gpu = {
                int(expert_idx)
                for expert_idx in multi_layer_predictions.get(
                    target_layer_idx - layer_idx, {}
                )
                if self.get_allocation(target_layer_idx, int(expert_idx)) == "gpu"
            }
            victims = sorted(
                (
                    int(expert_idx)
                    for expert_idx in self.layer_allocations[target_layer_idx]["gpu"]
                    if int(expert_idx) not in protected_gpu
                    and int(expert_idx) not in protected_residents
                ),
                key=lambda expert_idx: self.layer_heat[target_layer_idx].get(
                    expert_idx, 0
                ),
            )
            for candidate_idx, candidate in enumerate(layer_candidates):
                if candidate_idx < available_slots:
                    candidates.append({**candidate, "victim_idx": None})
                    continue
                victim_offset = candidate_idx - available_slots
                if victim_offset >= len(victims):
                    continue
                victim_idx = victims[victim_offset]
                if self.eager_unthrottled_replace:
                    candidates.append(
                        {
                            **candidate,
                            "victim_idx": victim_idx,
                        }
                    )
                    continue
                victim_value = self._resident_execution_value(
                    target_layer_idx,
                    victim_idx,
                )
                required_benefit = (
                    victim_value * self._effective_replacement_margin()
                    + self.min_net_benefit_ms
                )
                if candidate["benefit"] <= required_benefit:
                    continue
                net_benefit = candidate["benefit"] - victim_value
                candidates.append(
                    {
                        **candidate,
                        "priority": candidate["priority"]
                        * net_benefit
                        / max(candidate["benefit"], 1e-9),
                        "victim_idx": victim_idx,
                    }
                )

        total_available_slots = sum(
            self._gpu_slots_available(target_layer_idx)
            + (
                len(self.layer_allocations[target_layer_idx]["gpu"])
                - len(self.protected_gpu_experts[target_layer_idx])
                if self.prefetch_replace
                else 0
            )
            for target_layer_idx in candidates_by_layer
        )
        prefetch_cap = (
            max(4, self.top_k * 2)
            if (self.eager_unthrottled_replace or not self.enable_deadline_check)
            else max(1, effective_chunks * 2)
        )
        prefetch_budget = min(total_available_slots, prefetch_cap)
        candidates.sort(key=lambda item: item["priority"], reverse=True)

        selected = []
        queued_pcie_ms = 0.0
        for candidate in candidates:
            if len(selected) >= prefetch_budget:
                break
            if self.enable_deadline_check:
                req_ms = (
                    candidate["first_chunk_time"]
                    if effective_chunks > 1
                    else candidate["transfer_time"]
                )
                if queued_pcie_ms + req_ms > candidate["deadline"]:
                    self.telemetry["deadline_rejected"] += 1
                    t_layer = candidate["target_layer_idx"]
                    e_idx = candidate["expert_idx"]
                    if self.enable_deferred_prefetch:
                        d_key = (t_layer, e_idx)
                        prev = self.deferred_prefetches.get(d_key)
                        self.telemetry["deferred_enqueued"] += 1
                        self.deferred_prefetches[d_key] = {
                            "prob": candidate["prob"],
                            "token_count": candidate["token_count"],
                            "first_seen_layer": prev["first_seen_layer"] if prev else float(layer_idx),
                            "last_seen_layer": float(layer_idx),
                            "sightings": int(prev.get("sightings", 1)) + 1 if prev else 1,
                        }
                    else:
                        self.dropped_without_defer.add((self.decode_step, t_layer, e_idx))
                    continue
                queued_pcie_ms += candidate["transfer_time"]

            self.telemetry["deadline_admitted"] += 1
            selected.append(
                (
                    candidate["expert_idx"],
                    candidate["target_device"],
                    candidate["target_layer_idx"],
                    candidate["priority"],
                    candidate["victim_idx"],
                )
            )
        self.telemetry["prefetches_selected"] += len(selected)
        return selected
    
    def calculate_layer_remaining_time(self, layer_idx: int, current_token_counts: Dict[int, int],
                                       executed_experts: Set[int]) -> float:
        """
        Estimate the remaining execution time for the current layer.

        Args:
            layer_idx: Current layer index.
            current_token_counts: Active token counts by expert.
            executed_experts: Experts already executed in this layer.

        Returns:
            Remaining time in milliseconds.
        """
        remaining_time = 0.0
        
        # CPU experts are batched, while Marlin GPU experts are launched serially.
        # CPU experts execute as a batch.
        cpu_remaining = 0.0
        gpu_remaining = 0.0
        for expert_idx, token_count in current_token_counts.items():
            if expert_idx in executed_experts or token_count <= 0:
                continue
            expert_uid = layer_idx * self.num_experts_per_layer + expert_idx
            if self.get_allocation(layer_idx, expert_idx) == 'gpu':
                expert_time = self.performance_model.get_gpu_exec_time(expert_uid, token_count)
                gpu_remaining += expert_time
            else:
                expert_time = self.performance_model.get_cpu_exec_time(expert_uid, token_count)
                cpu_remaining = max(cpu_remaining, expert_time)
        
        # CPU and GPU overlap, so the critical path is their maximum.
        remaining_time = max(cpu_remaining, gpu_remaining)
        
        return remaining_time
    
    def calculate_next_layer_expected_time(self, next_layer_idx: int,
                                          predicted_token_counts: Dict[int, int]) -> float:
        """
        Estimate execution time for a predicted future layer.

        Args:
            next_layer_idx: Target layer index.
            predicted_token_counts: Predicted token counts by expert.

        Returns:
            Expected time in milliseconds.
        """
        if next_layer_idx >= self.num_layers:
            return 0.0
        
        cpu_experts = self.layer_allocations[next_layer_idx]['cpu']
        gpu_experts = self.layer_allocations[next_layer_idx]['gpu']
        
        # CPU experts are batched, while Marlin GPU experts are launched serially.
        cpu_expected = 0.0
        gpu_expected = 0.0
        
        for expert_idx, token_count in predicted_token_counts.items():
            expert_uid = next_layer_idx * self.num_experts_per_layer + expert_idx
            
            if expert_idx in cpu_experts:
                expert_time = self.performance_model.get_cpu_exec_time(expert_uid, token_count)
                cpu_expected = max(cpu_expected, expert_time)
            elif expert_idx in gpu_experts:
                expert_time = self.performance_model.get_gpu_exec_time(expert_uid, token_count)
                gpu_expected += expert_time
            else:
                # Treat an unassigned expert as CPU-resident.
                expert_time = self.performance_model.get_cpu_exec_time(expert_uid, token_count)
                cpu_expected = max(cpu_expected, expert_time)
        
        # CPU and GPU overlap, so the critical path is their maximum.
        expected_time = max(cpu_expected, gpu_expected)
        
        return expected_time
    
    def dynamic_rebalance(self, layer_idx: int, current_token_counts: Dict[int, int],
                         next_layer_idx: Optional[int] = None,
                         hidden_states: Optional[torch.Tensor] = None,
                         next_layer_gate: Optional[torch.nn.Module] = None,
                         executed_experts: Optional[Set[int]] = None,
                         enable_prefetch: bool = True,
                         layers: Optional[List] = None,
                         max_prefetch_layers: int = 3) -> Tuple[List[Tuple[int, str]], List[Tuple[int, str]]]:
        """
        Update route heat and build migrations and cross-layer prefetches.

        Args:
            layer_idx: Current layer index.
            current_token_counts: Active token counts by expert.
            next_layer_idx: Optional target layer for one-layer prediction.
            hidden_states: Current hidden states used for prediction.
            next_layer_gate: Optional target router.
            executed_experts: Experts already executed in the current layer.
            enable_prefetch: Whether cross-layer prefetching is enabled.

        Returns:
            A pair containing current-layer migrations and future prefetches.
        """
        t_sched_start = time.perf_counter()
        # Update route heat and the decode step.
        self.observe_routes(layer_idx, current_token_counts)
        
        if executed_experts is None:
            executed_experts = set()
        
        # Estimate active CPU and GPU work.
        # CPU experts are batched, while Marlin GPU experts are launched serially.
        cpu_experts = self.layer_allocations[layer_idx]['cpu']
        gpu_experts = self.layer_allocations[layer_idx]['gpu']
        active_cpu_experts = []
        active_gpu_experts = []

        t_cpu_exec = 0.0
        t_gpu_exec = 0.0

        # Iterate only over experts activated by the current routes.
        for expert_idx, token_count in current_token_counts.items():
            if token_count <= 0:
                continue
            expert_uid = layer_idx * self.num_experts_per_layer + expert_idx
            if expert_idx in gpu_experts:
                active_gpu_experts.append(expert_idx)
                expert_time = self.performance_model.get_gpu_exec_time(expert_uid, token_count)
                t_gpu_exec += expert_time
            else:
                active_cpu_experts.append(expert_idx)
                expert_time = self.performance_model.get_cpu_exec_time(expert_uid, token_count)
                t_cpu_exec = max(t_cpu_exec, expert_time)
        
        migrations = []
        prefetches = []
        
        # Estimate the remaining current-layer window.
        remaining_time = self.calculate_layer_remaining_time(layer_idx, current_token_counts, executed_experts)
        
        # Predict demand for future layers when prefetching is enabled.
        multi_layer_predictions = {}
        multi_layer_expected_times = {}
        total_future_time = 0.0
        
        if enable_prefetch and self.prediction_policy != "none" and hidden_states is not None:
            if layers is not None and max_prefetch_layers > 0:
                # Predict L+1, L+2, and later layers.
                multi_layer_predictions = self.predict_multi_layer_experts(
                    layer_idx,
                    hidden_states,
                    layers,
                    max_prefetch_layers,
                    remaining_time=remaining_time,
                )
                multi_layer_expected_times = self.calculate_multi_layer_expected_time(
                    layer_idx, multi_layer_predictions
                )
                for offset in range(1, max_prefetch_layers + 1):
                    target_layer_idx = layer_idx + offset
                    if target_layer_idx >= self.num_layers:
                        break
                    multi_layer_expected_times.setdefault(
                        offset,
                        self.layer_expected_windows[target_layer_idx],
                    )
                # Sum future execution windows.
                total_future_time = sum(multi_layer_expected_times.values())
            elif next_layer_idx is not None and next_layer_gate is not None:
                # Compatibility path for one-layer prediction.
                next_layer_predicted_demand = self.predict_next_layer_demand(
                    next_layer_idx, hidden_states, next_layer_gate
                )
                if next_layer_predicted_demand:
                    multi_layer_predictions[1] = next_layer_predicted_demand
                    next_layer_predicted_counts = {
                        idx: int(data["count"]) for idx, data in next_layer_predicted_demand.items()
                    }
                    next_layer_expected_time = self.calculate_next_layer_expected_time(
                        next_layer_idx, next_layer_predicted_counts
                    )
                    multi_layer_expected_times[1] = next_layer_expected_time
                    total_future_time = next_layer_expected_time
        
        # Optional current-layer CPU-to-GPU migration path.
        if self.enable_runtime_migrations and t_cpu_exec > t_gpu_exec:
            delta = t_cpu_exec - t_gpu_exec
            
            # Consider only active CPU experts, coldest first.
            cpu_sorted = sorted(active_cpu_experts, key=lambda x: current_token_counts.get(x, 0))
            
            total_migrate_time = 0.0
            num_migrations = 0
            
            for expert_idx in cpu_sorted:
                expert_uid = layer_idx * self.num_experts_per_layer + expert_idx
                token_count = current_token_counts[expert_idx]
                
                # Estimate the time saved by moving this expert.
                cpu_time = self.performance_model.get_cpu_exec_time(expert_uid, token_count)
                gpu_time = self.performance_model.get_gpu_exec_time(expert_uid, token_count)
                transfer_time = self.performance_model.get_transfer_time(expert_uid)
                
                # Net savings include transfer cost.
                saved_time = cpu_time - gpu_time - transfer_time
                
                # Migrate only when projected savings are positive.
                if (
                    saved_time > 0
                    and len(gpu_experts) + num_migrations
                    < self.layer_gpu_capacities[layer_idx]
                ):
                    # The transfer must fit inside the remaining and future window.
                    available_time = remaining_time + total_future_time
                    
                    if available_time > transfer_time:
                        migrations.append((expert_idx, 'gpu'))
                        total_migrate_time += saved_time
                        num_migrations += 1
                        
                        # Stop after covering most of the estimated imbalance.
                        if total_migrate_time >= delta * 0.8:
                            break

        # Optional current-layer GPU-to-CPU migration path.
        elif self.enable_runtime_migrations and t_gpu_exec > t_cpu_exec:
            delta = t_gpu_exec - t_cpu_exec
            
            # Consider only active GPU experts, coldest first.
            gpu_sorted = sorted(active_gpu_experts, key=lambda x: current_token_counts.get(x, 0))
            
            total_migrate_time = 0.0
            num_migrations = 0
            
            for expert_idx in gpu_sorted:
                expert_uid = layer_idx * self.num_experts_per_layer + expert_idx
                token_count = current_token_counts[expert_idx]
                
                # Estimate the time saved by moving this expert.
                cpu_time = self.performance_model.get_cpu_exec_time(expert_uid, token_count)
                gpu_time = self.performance_model.get_gpu_exec_time(expert_uid, token_count)
                
                # GPU-to-CPU savings do not include an H2D transfer.
                saved_time = gpu_time - cpu_time
                
                # Migrate only when projected savings are positive.
                if saved_time > 0:
                    migrations.append((expert_idx, 'cpu'))
                    total_migrate_time += saved_time
                    num_migrations += 1
                    
                    # Stop after covering most of the estimated imbalance.
                    if total_migrate_time >= delta * 0.8:
                        break
        
        # Build cross-layer prefetches.
        if enable_prefetch and self.prediction_policy != "none" and multi_layer_predictions:
            if self.prediction_policy == "deadline":
                prefetches.extend(self.build_deadline_prefetches(
                    layer_idx,
                    multi_layer_predictions,
                    multi_layer_expected_times,
                    remaining_time,
                ))
            else:
                # Legacy policy: prefetch predicted CPU experts when the transfer can be hidden.
                sorted_offsets = sorted(multi_layer_predictions.keys(), reverse=True)
                for offset in sorted_offsets:
                    predicted_demand = multi_layer_predictions[offset]
                    predicted_counts = {
                        idx: int(data["count"]) if isinstance(data, dict) else int(data)
                        for idx, data in predicted_demand.items()
                    }
                    target_layer_idx = layer_idx + offset
                    if target_layer_idx >= self.num_layers:
                        continue
                    target_gpu_experts = self.layer_allocations[target_layer_idx]['gpu']
                    expected_time = multi_layer_expected_times.get(offset, 0.0)
                    intermediate_time = 0.0
                    for inter_offset in range(1, offset):
                        intermediate_time += multi_layer_expected_times.get(inter_offset, 0.0)
                    for expert_idx, token_count in predicted_counts.items():
                        if self.get_allocation(target_layer_idx, expert_idx) != 'cpu':
                            continue
                        expert_uid = target_layer_idx * self.num_experts_per_layer + expert_idx
                        cpu_time = self.performance_model.get_cpu_exec_time(expert_uid, token_count)
                        gpu_time = self.performance_model.get_gpu_exec_time(expert_uid, token_count)
                        transfer_time = self.performance_model.get_transfer_time(expert_uid)
                        benefit = cpu_time - gpu_time
                        if transfer_time <= 0:
                            continue
                        priority = benefit / transfer_time
                        if priority <= self.prefetch_priority_threshold:
                            continue
                        if (
                            benefit > 0
                            and len(target_gpu_experts)
                            < self.layer_gpu_capacities[target_layer_idx]
                        ):
                            available_time = remaining_time + intermediate_time + expected_time
                            if available_time > transfer_time:
                                prefetches.append((expert_idx, 'gpu', target_layer_idx))
        
        # Publish accepted current-layer migrations.
        for expert_idx, target_device in migrations:
            if target_device == 'gpu':
                self.layer_allocations[layer_idx]['cpu'].discard(expert_idx)
                self.layer_allocations[layer_idx]['gpu'].add(expert_idx)
                # Update placement ordering.
                if expert_idx in self.layer_sorted_experts[layer_idx]['cpu']:
                    self.layer_sorted_experts[layer_idx]['cpu'].remove(expert_idx)
                if expert_idx not in self.layer_sorted_experts[layer_idx]['gpu']:
                    self.layer_sorted_experts[layer_idx]['gpu'].append(expert_idx)
                    # Keep experts ordered by route heat.
                    heat = self.layer_heat[layer_idx].get(expert_idx, 0)
                    self.layer_sorted_experts[layer_idx]['gpu'].sort(
                        key=lambda x: self.layer_heat[layer_idx].get(x, 0), reverse=True
                    )
            else:  # target_device == 'cpu'
                self.layer_allocations[layer_idx]['gpu'].discard(expert_idx)
                self.layer_allocations[layer_idx]['cpu'].add(expert_idx)
                # Update placement ordering.
                if expert_idx in self.layer_sorted_experts[layer_idx]['gpu']:
                    self.layer_sorted_experts[layer_idx]['gpu'].remove(expert_idx)
                if expert_idx not in self.layer_sorted_experts[layer_idx]['cpu']:
                    self.layer_sorted_experts[layer_idx]['cpu'].append(expert_idx)
                    # Keep experts ordered by route heat.
                    self.layer_sorted_experts[layer_idx]['cpu'].sort(
                        key=lambda x: self.layer_heat[layer_idx].get(x, 0), reverse=True
                    )
        
        self.telemetry["scheduler_time_ms"] += (time.perf_counter() - t_sched_start) * 1000.0
        return migrations, prefetches
    
    def predict_multi_layer_experts(
        self,
        current_layer_idx: int,
        hidden_states: torch.Tensor,
        layers: List,
        max_prefetch_layers: int = 3,
        remaining_time: float = 0.0,
    ) -> Dict[int, Dict[int, int]]:
        """
        Predict expert demand for multiple future layers.

        Args:
            current_layer_idx: Current layer index.
            hidden_states: Current hidden states.
            layers: Future layer or router registry.
            max_prefetch_layers: Maximum prediction lookahead.

        Returns:
            Predicted demand keyed by layer offset and expert index.
        """
        predictions = {}
        
        if not layers:
            return predictions
        
        current_hidden = hidden_states
        
        # Predict each reachable layer up to the configured lookahead.
        if isinstance(layers, dict):
            max_available_offset = self.num_layers - current_layer_idx
        else:
            if current_layer_idx >= len(layers):
                return predictions
            max_available_offset = len(layers) - current_layer_idx

        target_offsets = []
        target_gates = []
        all_have_standard_weight = True
        for offset in range(1, min(max_prefetch_layers + 1, max_available_offset)):
            next_layer_idx = current_layer_idx + offset
            if next_layer_idx >= self.num_layers:
                break
            if not self._can_any_transfer_meet_upper_deadline(
                current_layer_idx,
                next_layer_idx,
                remaining_time,
            ):
                continue
            next_layer = layers.get(next_layer_idx) if isinstance(layers, dict) else layers[next_layer_idx]
            if next_layer is None:
                break
            gate = None
            if isinstance(next_layer, torch.nn.Module) and not hasattr(next_layer, 'mlp') and not hasattr(next_layer, 'block_sparse_moe'):
                gate = next_layer
            else:
                moe_block = getattr(next_layer, 'block_sparse_moe', None) or getattr(next_layer, 'mlp', None)
                if moe_block is not None:
                    gate = getattr(moe_block, 'gate', None) or getattr(moe_block, 'router', None)
            if gate is None:
                break
            w = getattr(gate, 'weight', None)
            has_bias = getattr(gate, 'bias', None) is not None
            if w is None and hasattr(gate, 'generate_linear'):
                gen_lin = gate.generate_linear
                w = getattr(gen_lin, 'weight', None)
                has_bias = bool(getattr(gen_lin, 'has_bias', False))
            if not (
                isinstance(w, torch.Tensor)
                and w.ndim == 2
                and w.shape[0] == self.num_experts_per_layer
                and not has_bias
            ):
                all_have_standard_weight = False
            target_offsets.append(offset)
            target_gates.append(gate)

        if not target_offsets:
            return predictions

        # Fast fused GPU batched router lookahead: 1 GEMV/BMM + 1 GPU->CPU sync for all H layers!
        if all_have_standard_weight:
            try:
                with torch.no_grad():
                    self.telemetry["router_predict_calls"] += len(target_offsets)
                    h_flat = current_hidden.reshape(-1, current_hidden.shape[-1])
                    cache_attr = getattr(self, "_stacked_gate_cache", None)
                    if cache_attr is None:
                        cache_attr = {}
                        self._stacked_gate_cache = cache_attr
                    def _gate_w(g_mod):
                        wt = getattr(g_mod, "weight", None)
                        if wt is None and hasattr(g_mod, "generate_linear"):
                            wt = getattr(g_mod.generate_linear, "weight", None)
                        return wt

                    w0 = _gate_w(target_gates[0])
                    key = (current_layer_idx, tuple(target_offsets), w0.data_ptr())
                    stacked_w = cache_attr.get(key)
                    if stacked_w is None or stacked_w.shape[0] != len(target_gates):
                        w_device = w0.device
                        stacked_w = torch.stack(
                            [_gate_w(g).detach().to(device=w_device, dtype=torch.float32) for g in target_gates],
                            dim=0,
                        )
                        cache_attr[key] = stacked_w
                    h_f32 = h_flat.to(device=stacked_w.device, dtype=torch.float32)
                    # logits: [H, T, N]
                    logits = torch.einsum("td,hnd->htn", h_f32, stacked_w)
                    probs = torch.nn.functional.softmax(logits, dim=-1)
                    k_fetch = min(self.num_experts_per_layer, self.top_k + 1)
                    top_vals, top_idxs = torch.topk(probs, k_fetch, dim=-1)
                    sel_k = top_vals[..., :self.top_k]
                    idx_k = top_idxs[..., :self.top_k]
                    norm_k = sel_k / sel_k.sum(dim=-1, keepdim=True).clamp_min(1e-6)
                    if k_fetch > self.top_k:
                        k_plus_1 = top_vals[..., self.top_k : self.top_k + 1]
                    else:
                        k_plus_1 = sel_k.min(dim=-1, keepdim=True).values
                    margins_k = (sel_k - k_plus_1).clamp_min(0.0)

                    # ONE single GPU->CPU synchronization for all H layers combined
                    combined_cpu = torch.cat(
                        [idx_k.to(torch.float32), norm_k, margins_k],
                        dim=-1,
                    ).cpu().tolist()
                    k = self.top_k

                    for h_i, offset in enumerate(target_offsets):
                        demand = {}
                        for row in combined_cpu[h_i]:
                            for j in range(k):
                                e_id = int(row[j])
                                if 0 <= e_id < self.num_experts_per_layer:
                                    item = demand.setdefault(
                                        e_id,
                                        {"count": 0, "prob_sum": 0.0, "prob": 0.0, "margin_sum": 0.0, "margin": 0.0},
                                    )
                                    item["count"] += 1
                                    item["prob_sum"] += float(row[k + j])
                                    item["margin_sum"] += float(row[2 * k + j])
                        for item in demand.values():
                            c = max(1, item["count"])
                            item["prob"] = item["prob_sum"] / c
                            item["margin"] = item["margin_sum"] / c
                        if demand:
                            predictions[offset] = demand
                    return predictions
            except Exception:
                predictions.clear()

        for offset, gate in zip(target_offsets, target_gates):
            next_layer_idx = current_layer_idx + offset
            try:
                predicted = self.predict_next_layer_demand(
                    next_layer_idx, current_hidden, gate, top_k=self.top_k
                )
                if predicted:
                    predictions[offset] = predicted
            except Exception:
                break

        return predictions
    
    def calculate_multi_layer_expected_time(self, current_layer_idx: int,
                                            multi_layer_predictions: Dict[int, Dict[int, int]]) -> Dict[int, float]:
        """
        Estimate execution time for each predicted future layer.

        Args:
            current_layer_idx: Current layer index.
            multi_layer_predictions: Predicted demand by future layer offset.

        Returns:
            Expected time keyed by future layer offset.
        """
        expected_times = {}
        
        for offset, predicted_counts in multi_layer_predictions.items():
            next_layer_idx = current_layer_idx + offset
            if next_layer_idx < self.num_layers:
                counts = {
                    idx: int(data["count"]) if isinstance(data, dict) else int(data)
                    for idx, data in predicted_counts.items()
                }
                expected_times[offset] = self.calculate_next_layer_expected_time(next_layer_idx, counts)
        
        return expected_times

