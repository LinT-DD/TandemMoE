#!/usr/bin/env python
# coding=utf-8
'''
Description  :  
Author       : Azure-Tang, Boxin Zhang, chenht2022
Date         : 2024-07-25 11:25:24
Version      : 0.1.0
LastEditors  : Azure 
LastEditTime : 2024-08-29 09:41:10
Copyright (c) 2024 by KVCache.AI, All Rights Reserved. 
'''

import json
from typing import Any, Union, Optional, List, Dict
import numpy as np
import numpy.typing as npt
from torch import Tensor, nn
import torch.nn.functional as F
import torch
import sys, os
from ktransformers.operators.base_operator import BaseInjectedModule
from tqdm import tqdm

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "ktransformers_ext", "build"))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "ktransformers_ext", "build", "Release"))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "ktransformers_ext", "build", "Debug"))
import cpuinfer_ext
from cpuinfer_ext.moe import MOEConfig, MOE
import ctypes
from collections import defaultdict
from ktransformers.util.custom_gguf import GGUFLoader
from ktransformers.util.utils import InferenceState
from ktransformers.config import Config
from transformers.activations import ACT2FN
from transformers.configuration_utils import PretrainedConfig
from abc import ABC, abstractmethod
from ktransformers.operators.linear import KLinearMarlin, KLinearTorch, KTransformersLinear
import time
from ktransformers.operators.cpuinfer import CPUInfer
from ktransformers.operators.performance_model import ExpertPerformanceModel
from ktransformers.operators.tandem_scheduler import TandemScheduler
from ktransformers.operators.marlin_packed_store import MarlinPackedExpertStore
from tandem_device_profile import packed_store_summary, resolve_safe_gpu_slots


# class Base(BaseInjectedModule, ABC):
class KExpertsBase(ABC):
    def __init__(self, key: str, gguf_loader: GGUFLoader, config: PretrainedConfig, orig_module: nn.Module, device: str = "cuda", **kwargs):
        # super().__init__(key, gguf_loader, config, orig_module, device, **kwargs)
        self.key = key
        self.gguf_loader = gguf_loader
        self.config = config
        self.device = device
    
    @abstractmethod
    def forward(self, input_tensor, expert_ids, weights, shared_experts=None):
        pass

    @abstractmethod
    def load(self, w: dict | nn.Parameter | tuple | None = None, device: str = "cpu", warmup: bool = False):
        pass
    
    @abstractmethod
    def unload():
        pass

    def load_weights(self, override_key: str | None = None, device: str = "cpu"):
        res = {}
        if override_key is not None:
            keys = override_key
        else:
            keys = [self.key]

        gate = None
        up = None
        down = None
        gate_type = None
        up_type = None
        down_type = None

        for key in keys:
            if key + ".ffn_gate_exps.weight" in self.gguf_loader.tensor_info:
                targets = [".ffn_gate_exps.weight", ".ffn_up_exps.weight", ".ffn_down_exps.weight" ]
                tensors = self.load_multi(key, targets, device=device)
                gate = tensors[".ffn_gate_exps.weight"]
                up = tensors[".ffn_up_exps.weight"]
                down = tensors[".ffn_down_exps.weight"]
                gate_type = self.gguf_loader.tensor_info[key + ".ffn_gate_exps.weight"]["ggml_type"]
                up_type = self.gguf_loader.tensor_info[key + ".ffn_up_exps.weight"]["ggml_type"]
                down_type = self.gguf_loader.tensor_info[key + ".ffn_down_exps.weight"]["ggml_type"]
            elif key + ".ffn_down.0.weight" in self.gguf_loader.tensor_info:
                num_experts = (
                    getattr(self, "n_routed_experts", None)
                    or getattr(self, "expert_num", None)
                    or getattr(self.config, "n_routed_experts", None)
                    or getattr(self.config, "num_local_experts", None)
                    or getattr(self.config, "num_experts", None)
                )
                if not num_experts:
                    num_experts = 0
                    while f"{key}.ffn_down.{num_experts}.weight" in self.gguf_loader.tensor_info:
                        num_experts += 1
                gate = []
                up = []
                down = []
                for i in range(int(num_experts)):
                    gatei, upi, downi = f".ffn_gate.{i}.weight", f".ffn_up.{i}.weight", f".ffn_down.{i}.weight"
                    targets = [gatei, upi, downi]
                    tensors = self.load_multi(key, targets, device=device)
                    gate_it, up_it, down_it = tensors[gatei], tensors[upi], tensors[downi]
                    gate.append(gate_it)
                    up.append(up_it)
                    down.append(down_it)
                gate = torch.stack(gate)
                up = torch.stack(up)
                down = torch.stack(down)
                gate_type = self.gguf_loader.tensor_info[key + ".ffn_gate.0.weight"]["ggml_type"]
                up_type = self.gguf_loader.tensor_info[key + ".ffn_up.0.weight"]["ggml_type"]
                down_type = self.gguf_loader.tensor_info[key + ".ffn_down.0.weight"]["ggml_type"]
            else:
                raise ValueError(f"Experts {key} not found in gguf_loader")
            res = {key:{"gate": gate, "up": up, "down": down, "gate_type": gate_type, "up_type": up_type, "down_type": down_type}}
        return res
    
    def load_multi(self, key: str, keys: list[str], device: str = "cpu"):
        tensors = {}
        for k in keys:
            tensors[k] = self.gguf_loader.load_gguf_tensor(key + k, device=device)
        return tensors


def _extract_layer_idx(key: str) -> int:
    for part in key.split("."):
        if part.isdigit():
            return int(part)
    return 0


def _record_tandem_prefill_heat(moe_block, selected_experts: torch.Tensor, sequence_length: int) -> None:
    config = getattr(moe_block, "config", None)
    if (
        sequence_length <= 1
        or config is None
        or not getattr(config, "use_tandem_scheduler", False)
        or not getattr(config, "tandem_prefill_heat_init", False)
    ):
        return
    layer_idx = getattr(moe_block, "_tandem_layer_idx", None)
    if layer_idx is None:
        layer_idx = _extract_layer_idx(moe_block.key)
        moe_block._tandem_layer_idx = layer_idx
    num_experts = (
        getattr(moe_block, "num_experts", None)
        or getattr(config, "n_routed_experts", None)
        or getattr(config, "num_local_experts", None)
        or getattr(config, "num_experts", None)
    )
    if not num_experts:
        return
    heat_history = getattr(config, "tandem_prefill_heat_history", None)
    if heat_history is None:
        heat_history = {}
        setattr(config, "tandem_prefill_heat_history", heat_history)
    counts = torch.bincount(
        selected_experts.reshape(-1).detach().to("cpu", dtype=torch.long),
        minlength=int(num_experts),
    )
    existing = heat_history.get(layer_idx)
    heat_history[layer_idx] = counts if existing is None else existing + counts


def _register_and_set_tandem_prefetch_context(moe_block, hidden_states) -> None:
    config = getattr(moe_block, "config", None)
    if config is None or not getattr(config, "use_tandem_scheduler", False):
        return
    layer_idx = getattr(moe_block, "_tandem_layer_idx", None)
    if layer_idx is None:
        layer_idx = _extract_layer_idx(moe_block.key)
        moe_block._tandem_layer_idx = layer_idx
    registry = getattr(config, "tandem_gate_registry", None)
    if registry is None:
        registry = {}
        setattr(config, "tandem_gate_registry", registry)
    if layer_idx not in registry and getattr(moe_block, "gate", None) is not None:
        registry[layer_idx] = moe_block.gate

    if getattr(config, "tandem_execution_mode", "auto") != "gpu":
        return
    if getattr(config, "tandem_static_placement", False):
        return
    if getattr(config, "tandem_prediction_policy", "deadline") == "none":
        return
    if hidden_states.dim() >= 2 and hidden_states.shape[1] != 1:
        return
    generate_experts = getattr(getattr(moe_block, "experts", None), "generate_experts", None)
    cache = getattr(generate_experts, "cache", None)
    if cache is None or getattr(cache, "tandem_scheduler", None) is None:
        return
    next_call = cache.tandem_layer_calls[layer_idx] + 1
    decision_interval = max(1, int(getattr(cache, "tandem_decision_interval", 1)))
    if next_call % decision_interval != 0:
        return
    # Support hybrid dense+MoE architectures where the next MoE layer index may skip dense layers
    next_candidates = [idx for idx in registry.keys() if idx > layer_idx]
    next_layer_idx = min(next_candidates) if next_candidates else (layer_idx + 1)
    next_layer_gate = registry.get(next_layer_idx)
    if next_layer_gate is None:
        return
    cache.prefetch_context[layer_idx] = {
        "hidden_states": hidden_states.detach(),
        "next_layer_idx": next_layer_idx,
        "next_layer_gate": next_layer_gate,
        "layers": registry,
        "max_prefetch_layers": getattr(config, "tandem_lookahead_layers", 3),
    }


class KExpertsCPUTandemRuntime:
    """Low-overhead TandemMoE planning layer for the CPU expert execution path."""

    def __init__(self, config: PretrainedConfig, dtype: torch.dtype):
        if hasattr(config, "n_routed_experts"):
            self.num_experts_per_layer = config.n_routed_experts
            intermediate_size = config.moe_intermediate_size
        elif hasattr(config, "num_local_experts"):
            self.num_experts_per_layer = config.num_local_experts
            intermediate_size = config.intermediate_size
        elif hasattr(config, "num_experts"):
            self.num_experts_per_layer = config.num_experts
            intermediate_size = config.intermediate_size
        else:
            raise ValueError("config error, n_routed_experts or num_local_experts or num_experts not found")
        top_k = (
            getattr(config, "num_experts_per_tok", None)
            or getattr(config, "num_local_experts_per_tok", None)
            or getattr(config, "num_experts_per_token", None)
            or 2
        )

        self.num_layers = config.num_hidden_layers
        self.performance_model = ExpertPerformanceModel(
            num_layers=self.num_layers,
            num_experts_per_layer=self.num_experts_per_layer,
            hidden_size=config.hidden_size,
            intermediate_size=intermediate_size,
            dtype=dtype,
        )
        performance_model_path = getattr(config, "performance_model_path", None)
        if performance_model_path and os.path.exists(performance_model_path):
            self.performance_model.load(performance_model_path)
            print(f"Loaded TandemMoE CPU performance model: {performance_model_path}")

        load_size = getattr(config, "load_size", None)
        max_gpu_experts = max(load_size) if load_size else None
        self.scheduler = TandemScheduler(
            performance_model=self.performance_model,
            num_layers=self.num_layers,
            num_experts_per_layer=self.num_experts_per_layer,
            gpu_memory_gb=getattr(config, "gpu_memory_gb", 24.0),
            memory_ratio=getattr(config, "memory_ratio", 0.3),
            max_gpu_experts_per_layer=max_gpu_experts,
            layer_gpu_capacities=load_size,
            prediction_policy=getattr(config, "tandem_prediction_policy", "deadline"),
            prefetch_priority_threshold=getattr(config, "tandem_prefetch_priority_threshold", 0.0),
            prefetch_confidence_threshold=getattr(config, "tandem_prefetch_confidence_threshold", -1.0),
            transfer_chunks=getattr(config, "transfer_chunks", 1),
            min_transfer_chunk_bytes=getattr(config, "tandem_min_transfer_chunk_bytes", 1 << 20),
            prefetch_reuse_horizon=getattr(config, "tandem_prefetch_reuse_horizon", 32),
            top_k=top_k,
        )
        self.scheduler.initial_allocation()
        self.decision_interval = max(1, int(getattr(config, "tandem_decision_interval", 32)))
        self.collect_runtime_performance = bool(
            getattr(config, "tandem_runtime_performance_path", None)
        )
        self.layer_calls = defaultdict(int)

    def should_record(self, layer_idx: int) -> bool:
        self.layer_calls[layer_idx] += 1
        if self.collect_runtime_performance:
            return True
        return self.layer_calls[layer_idx] % self.decision_interval == 0

    def count_experts(self, expert_ids: torch.Tensor, size: int | None = None) -> Dict[int, int]:
        ids = expert_ids.detach().reshape(-1)
        if size is not None:
            ids = ids[:int(size)]
        ids = ids.to("cpu", non_blocking=True).to(torch.long)
        ids = ids[(ids >= 0) & (ids < self.num_experts_per_layer)]
        if ids.numel() == 0:
            return {}
        counts = torch.bincount(ids, minlength=self.num_experts_per_layer)
        return {idx: int(count) for idx, count in enumerate(counts.tolist()) if count > 0}

    def record_cpu_execution(self, layer_idx: int, expert_counts: Dict[int, int], elapsed_ms: float) -> None:
        if not expert_counts or layer_idx >= self.num_layers:
            return
        if self.collect_runtime_performance:
            self.performance_model.record_runtime_cpu(
                layer_idx,
                expert_counts,
                elapsed_ms,
            )
        self.scheduler.dynamic_rebalance(
            layer_idx=layer_idx,
            current_token_counts=expert_counts,
            enable_prefetch=False,
        )
class KExpertsCPU(KExpertsBase):
    input_tensor_cpu: Tensor = None
    size_tensor_cpu: Tensor = None
    expert_ids_cpu: Tensor = None
    weights_cpu: Tensor = None
    output_cpu: Tensor = None
    output_gpu_map: dict = {} # Manage output tensor buffer on different gpu
    #stream_map:dict = {} # Manage cuda stream on different gpu
    #gguf_loader:GGUFLoader = None
    CPU_INFER = None
    TANDEM_RUNTIME = None
    ROUTE_HEAT_PATH = None
    ROUTE_HEAT = defaultdict(lambda: defaultdict(int))
    ROUTE_RANK_HEAT = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    def __init__(
        self,
        key: str,
        gguf_loader: GGUFLoader,
        config: PretrainedConfig,
        n_routed_experts: int,
        orig_module: nn.Module = None,
        device: str = "cpu",
        out_device: str = "cuda", # this device mean which device the output should on. TODO: support cpu.
        **kwargs
    ):
        super().__init__(key, gguf_loader, config, orig_module, device, **kwargs)
        if KExpertsCPU.CPU_INFER is None:
            KExpertsCPU.CPU_INFER = CPUInfer(Config().cpu_infer)
        self.gguf_loader = gguf_loader
        assert device.lower() == "cpu", "KExpertsCPU can only be loaded on CPU"
        self.n_routed_experts = n_routed_experts
        self.out_device = out_device
        self.layer_idx = _extract_layer_idx(key)
        self.tandem_runtime = None
        self._tandem_start_time = None
        self._tandem_expert_counts = None
        self._route_size = 0
        route_heat_path = getattr(config, "tandem_save_decode_heat_path", None)
        if route_heat_path and KExpertsCPU.ROUTE_HEAT_PATH != route_heat_path:
            KExpertsCPU.ROUTE_HEAT_PATH = route_heat_path
            KExpertsCPU.ROUTE_HEAT = defaultdict(lambda: defaultdict(int))
            KExpertsCPU.ROUTE_RANK_HEAT = defaultdict(
                lambda: defaultdict(lambda: defaultdict(int))
            )
        if getattr(config, "use_tandem_scheduler", False) and getattr(config, "tandem_cpu_runtime", True):
            if KExpertsCPU.TANDEM_RUNTIME is None:
                KExpertsCPU.TANDEM_RUNTIME = KExpertsCPUTandemRuntime(config, torch.get_default_dtype())
            self.tandem_runtime = KExpertsCPU.TANDEM_RUNTIME

    def load(self, w: dict | nn.Parameter | tuple | None = None, device:str|None = None, warmup:bool = False):
        if device:
            assert device.lower() == "cpu", "KExpertsCPU can only be loaded on CPU, Parameter \"device\" can be cpu or None."
        if w is None: w = self.load_weights()[self.key]
        self.gate = w["gate"]
        self.up = w["up"]
        self.down = w["down"]
        self.gate_type = w["gate_type"]
        self.up_type = w["up_type"]
        self.down_type = w["down_type"]
        gate_ptr = ctypes.addressof(
            ctypes.cast(self.gate.ctypes.data, ctypes.POINTER(ctypes.c_uint64)).contents
        )
        up_ptr = ctypes.addressof(
            ctypes.cast(self.up.ctypes.data, ctypes.POINTER(ctypes.c_uint64)).contents
        )
        down_ptr = ctypes.addressof(
            ctypes.cast(self.down.ctypes.data, ctypes.POINTER(ctypes.c_uint64)).contents
        )
        #print(self.gate_type, self.up_type, self.down_type)
        n_routed_experts = self.n_routed_experts
        num_experts_per_tok = int(
            getattr(self.config, "num_experts_per_tok", None)
            or getattr(self.config, "num_local_experts_per_tok", None)
            or getattr(self.config, "num_experts_per_token", None)
            or 2
        )
        moe_intermediate_size = int(
            getattr(
                self.config,
                "moe_intermediate_size",
                getattr(self.config, "intermediate_size", 0),
            )
        )
        moe_config = MOEConfig(
            n_routed_experts,
            num_experts_per_tok,
            self.config.hidden_size,
            moe_intermediate_size,
            64,
            10,
            1024,
            gate_ptr,
            up_ptr,
            down_ptr,
            self.gate_type,
            self.up_type,
            self.down_type,
            30,
        )
        self.moe = MOE(moe_config)
        self.cpu_infer = KExpertsCPU.CPU_INFER
        if warmup:
            self.cpu_infer.submit(self.moe.warm_up())
            self.cpu_infer.sync()
        hidden_size = int(self.config.hidden_size)
        existing_gpu_out = KExpertsCPU.output_gpu_map.get(self.out_device)
        if (
            existing_gpu_out is None
            or existing_gpu_out.numel() != hidden_size
            or existing_gpu_out.dtype != torch.get_default_dtype()
        ):
            KExpertsCPU.output_gpu_map[self.out_device] = torch.zeros(
                (hidden_size), device=self.out_device
            )
        if (
            KExpertsCPU.input_tensor_cpu is None
            or KExpertsCPU.input_tensor_cpu.numel() != hidden_size
            or KExpertsCPU.input_tensor_cpu.dtype != torch.get_default_dtype()
        ):
            KExpertsCPU.input_tensor_cpu = torch.zeros(
                (hidden_size), device="cpu", pin_memory=True
            )
            KExpertsCPU.output_cpu = torch.zeros(
                (hidden_size), device="cpu", pin_memory=True, dtype=torch.bfloat16
            )
        if KExpertsCPU.size_tensor_cpu is None:
            KExpertsCPU.size_tensor_cpu = torch.zeros(
                (1), device="cpu", dtype=torch.int64, pin_memory=True
            )
        if (
            KExpertsCPU.expert_ids_cpu is None
            or KExpertsCPU.expert_ids_cpu.numel() < num_experts_per_tok
        ):
            KExpertsCPU.expert_ids_cpu = torch.zeros(
                (num_experts_per_tok), device="cpu", dtype=torch.long, pin_memory=True
            )
            KExpertsCPU.weights_cpu = torch.zeros(
                (num_experts_per_tok), device="cpu", dtype=torch.float32, pin_memory=True
            )
            
    def submit_for_one_decode(self, input_tensor, expert_ids, weights, size=None):
        if size is None:
            size = expert_ids.numel()
        size = int(size)
        if size < 1 or size > KExpertsCPU.expert_ids_cpu.numel():
            raise ValueError(f"invalid decode expert count: {size}")
        self._route_size = size if KExpertsCPU.ROUTE_HEAT_PATH else 0
        if self.tandem_runtime is not None and self.tandem_runtime.should_record(self.layer_idx):
            self._tandem_start_time = time.time()
            self._tandem_expert_counts = self.tandem_runtime.count_experts(expert_ids, size)
        else:
            self._tandem_start_time = None
            self._tandem_expert_counts = None
        KExpertsCPU.input_tensor_cpu.copy_(input_tensor, non_blocking=True)
        KExpertsCPU.size_tensor_cpu.fill_(int(size))
        KExpertsCPU.expert_ids_cpu[:size].copy_(
            expert_ids.reshape(-1)[:size],
            non_blocking=True,
        )
        KExpertsCPU.weights_cpu[:size].copy_(
            weights.reshape(-1)[:size],
            non_blocking=True,
        )
        self.cpu_infer.submit_with_cuda_stream(
            torch.cuda.current_stream(self.out_device).cuda_stream,
            self.moe.forward(
                1,
                size,
                KExpertsCPU.size_tensor_cpu.data_ptr(),
                KExpertsCPU.expert_ids_cpu.data_ptr(),
                KExpertsCPU.weights_cpu.data_ptr(),
                KExpertsCPU.input_tensor_cpu.data_ptr(),
                KExpertsCPU.output_cpu.data_ptr(),
            ),
        )
        
    def sync_for_one_decode(self):
        self.cpu_infer.sync_with_cuda_stream(torch.cuda.current_stream(self.out_device).cuda_stream)
        if self._route_size:
            expert_ids = KExpertsCPU.expert_ids_cpu[: self._route_size].tolist()
            for rank, expert_idx in enumerate(expert_ids):
                expert_idx = int(expert_idx)
                KExpertsCPU.ROUTE_HEAT[self.layer_idx][expert_idx] += 1
                KExpertsCPU.ROUTE_RANK_HEAT[self.layer_idx][rank][expert_idx] += 1
            self._route_size = 0
        KExpertsCPU.output_gpu_map[self.out_device].copy_(KExpertsCPU.output_cpu, non_blocking=True)
        if self.tandem_runtime is not None and self._tandem_start_time is not None:
            if self.tandem_runtime.collect_runtime_performance:
                torch.cuda.current_stream(self.out_device).synchronize()
            elapsed_ms = (time.time() - self._tandem_start_time) * 1000
            self.tandem_runtime.record_cpu_execution(self.layer_idx, self._tandem_expert_counts or {}, elapsed_ms)
            self._tandem_start_time = None
            self._tandem_expert_counts = None
        return KExpertsCPU.output_gpu_map[self.out_device]

    @classmethod
    def export_route_heat(cls, output_path):
        if not cls.ROUTE_HEAT:
            print(f"Skipping decode heat export because no CPU routes were recorded: {output_path}")
            return
        normalized = {
            str(layer_idx): {
                str(expert_idx): int(count)
                for expert_idx, count in sorted(heat.items())
                if int(count) > 0
            }
            for layer_idx, heat in sorted(cls.ROUTE_HEAT.items())
        }
        output_path = os.path.abspath(output_path)
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        temporary_path = output_path + ".tmp"
        with open(temporary_path, "w", encoding="utf-8") as handle:
            json.dump(normalized, handle, ensure_ascii=False, indent=2, sort_keys=True)
        os.replace(temporary_path, output_path)

        rank_normalized = {
            str(layer_idx): {
                str(rank): {
                    str(expert_idx): int(count)
                    for expert_idx, count in sorted(rank_heat.items())
                    if int(count) > 0
                }
                for rank, rank_heat in sorted(layer_heat.items())
            }
            for layer_idx, layer_heat in sorted(cls.ROUTE_RANK_HEAT.items())
        }
        output_root, output_extension = os.path.splitext(output_path)
        rank_output_path = f"{output_root}.rank{output_extension or '.json'}"
        rank_temporary_path = rank_output_path + ".tmp"
        with open(rank_temporary_path, "w", encoding="utf-8") as handle:
            json.dump(
                rank_normalized,
                handle,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
        os.replace(rank_temporary_path, rank_output_path)
        print(
            "CPU decode heat exported: "
            f"path={output_path} layers={len(normalized)} "
            f"total_hits={sum(sum(heat.values()) for heat in normalized.values())} "
            f"rank_path={rank_output_path}"
        )

    def submit(self, input_tensor, expert_ids, weights, shared_experts=None, size_per_token=None):
        if self.tandem_runtime is not None and self.tandem_runtime.should_record(self.layer_idx):
            self._tandem_start_time = time.time()
            self._tandem_expert_counts = self.tandem_runtime.count_experts(expert_ids)
        else:
            self._tandem_start_time = None
            self._tandem_expert_counts = None
        self.input_tensor = input_tensor.contiguous().cpu()
        self.expert_ids = expert_ids.contiguous().cpu()
        self.weights = weights.contiguous().to(torch.float32).cpu()
        self.output = torch.empty_like(self.input_tensor).contiguous().cpu()
        if size_per_token is not None:
            self.size_per_token = size_per_token.contiguous().cpu()
        else:
            self.size_per_token = [self.expert_ids.size(1)] * self.expert_ids.size(0)
            self.size_per_token = torch.tensor(self.size_per_token, dtype=self.expert_ids.dtype)
            self.size_per_token = self.size_per_token.contiguous().cpu()
        self.shared_experts = shared_experts

        self.cpu_infer.submit(
            self.moe.forward(
                self.expert_ids.size(0),
                self.expert_ids.size(1),
                self.size_per_token.data_ptr(),
                self.expert_ids.data_ptr(),
                self.weights.data_ptr(),
                self.input_tensor.data_ptr(),
                self.output.data_ptr(),
            )
        )

    def sync(self):
        if self.shared_experts is not None:
            shared_expert_out = self.shared_experts()
            shared_expert_out.resize_(self.output.size())
        self.cpu_infer.sync()
        if self.tandem_runtime is not None and self._tandem_start_time is not None:
            if self.tandem_runtime.collect_runtime_performance:
                torch.cuda.current_stream(self.out_device).synchronize()
            elapsed_ms = (time.time() - self._tandem_start_time) * 1000
            self.tandem_runtime.record_cpu_execution(self.layer_idx, self._tandem_expert_counts or {}, elapsed_ms)
            self._tandem_start_time = None
            self._tandem_expert_counts = None
        if self.shared_experts is not None:
            self.output += shared_expert_out.to(self.output.device)
        return self.output.to(device=object.__getattribute__(self, "out_device"))

    def forward(self, input_tensor, expert_ids, weights, shared_experts=None, size_per_token=None):
        self.submit(input_tensor, expert_ids, weights, shared_experts, size_per_token)
        return self.sync()
    
    def unload(self):
        return

    def load_weights(self, override_key: str | None = None, device: str = "cpu"):
        # TODO: support Bias
        res = {}
        if override_key is not None:
            keys = override_key
        else:
            keys = [self.key]

        gate = None
        up = None
        down = None
        gate_type = None
        up_type = None
        down_type = None

        for key in keys:
            if self.gguf_loader.safetensor_loader is not None:
                # using a temp ugly way to temprary load the tensor
                gate = self.gguf_loader.safetensor_loader.load_tensor(key + ".ffn_gate_exps.weight").numpy()
                up = self.gguf_loader.safetensor_loader.load_tensor(key + ".ffn_up_exps.weight").numpy()
                down = self.gguf_loader.safetensor_loader.load_tensor(key + ".ffn_down_exps.weight").numpy()
                gate_type = self.gguf_loader.safetensor_loader.load_tensor(key + ".ffn_gate_exps.ggml_type").item()
                up_type = self.gguf_loader.safetensor_loader.load_tensor(key + ".ffn_up_exps.ggml_type").item()
                down_type = self.gguf_loader.safetensor_loader.load_tensor(key + ".ffn_down_exps.ggml_type").item()
            
            elif key + ".ffn_gate_exps.weight" in self.gguf_loader.tensor_info:
                gate = self.gguf_loader.get_mmap_tensor(key + ".ffn_gate_exps.weight")
                up = self.gguf_loader.get_mmap_tensor(key + ".ffn_up_exps.weight")
                down = self.gguf_loader.get_mmap_tensor(key + ".ffn_down_exps.weight")
                gate_type = self.gguf_loader.tensor_info[key + ".ffn_gate_exps.weight"]["ggml_type"]
                up_type = self.gguf_loader.tensor_info[key + ".ffn_up_exps.weight"]["ggml_type"]
                down_type = self.gguf_loader.tensor_info[key + ".ffn_down_exps.weight"]["ggml_type"]
            elif key + ".ffn_down.0.weight" in self.gguf_loader.tensor_info:
                num_experts = (
                    getattr(self, "n_routed_experts", None)
                    or getattr(self.config, "n_routed_experts", None)
                    or getattr(self.config, "num_local_experts", None)
                    or getattr(self.config, "num_experts", None)
                )
                if not num_experts:
                    num_experts = 0
                    while f"{key}.ffn_down.{num_experts}.weight" in self.gguf_loader.tensor_info:
                        num_experts += 1
                gate = []
                up = []
                down = []
                for i in range(int(num_experts)):
                    gate_it = self.gguf_loader.get_mmap_tensor(f"{key}.ffn_gate.{i}.weight")
                    up_it = self.gguf_loader.get_mmap_tensor(f"{key}.ffn_up.{i}.weight")
                    down_it = self.gguf_loader.get_mmap_tensor(f"{key}.ffn_down.{i}.weight")
                    gate.append(gate_it)
                    up.append(up_it)
                    down.append(down_it)
                gate = np.stack(gate)
                up = np.stack(up)
                down = np.stack(down)
                gate_type = self.gguf_loader.tensor_info[key + ".ffn_gate.0.weight"]["ggml_type"]
                up_type = self.gguf_loader.tensor_info[key + ".ffn_up.0.weight"]["ggml_type"]
                down_type = self.gguf_loader.tensor_info[key + ".ffn_down.0.weight"]["ggml_type"]
            else:
                raise ValueError(f"Experts {key} not found in gguf_loader")
            res = {key:{"gate": gate, "up": up, "down": down, "gate_type": gate_type, "up_type": up_type, "down_type": down_type}}
        return res
    
class KExpertsMarlin(KExpertsBase):
    expert_num: int
    loaded_experts_idx: list[int]
    def __init__(
        self,
        key: str,
        gguf_loader: GGUFLoader,
        config: PretrainedConfig,
        n_routed_experts: int,
        orig_module: nn.Module = None,
        device: str = "cuda",
        **kwargs
    ):
        super().__init__(key, gguf_loader, config, orig_module, device, **kwargs)
        self.load_size = config.load_size
        self.prefetch_size = config.prefetch_size
        self.device_usage = config.device_usage
        self.expert_num = n_routed_experts
        self.layer_idx = int(key.split(".")[1])
        self.loaded_experts_idx = []
        self.materialized_experts = set()
        self._static_expert_weights = [None] * self.expert_num
        self._static_expert_runners = [None] * self.expert_num
        self._static_expert_mlp_runners = [None] * self.expert_num
        self._expert_mmap_cache = {}
        self.gpu_candidate_hits = defaultdict(int)
        self.materialize_hit_threshold = max(1, int(getattr(config, 'tandem_materialize_hit_threshold', 999)))
        self.act_fn = ACT2FN[config.hidden_act]
        assert device.lower() != "cpu", "Marlin experts can only be loaded on GPU"
        self.device = device
        self.type = torch.get_default_dtype()
        self.dtype = torch.get_default_dtype()
        self.moe_intermediate_size = getattr(config, "moe_intermediate_size", getattr(config, "intermediate_size", None))
        if self.moe_intermediate_size is None:
            raise ValueError("config error, moe_intermediate_size or intermediate_size not found")
        self.elements_per_tensor = self.moe_intermediate_size * config.hidden_size
        packed_store_path = getattr(config, "marlin_packed_store_path", None)
        self.packed_store = None
        if packed_store_path:
            self.packed_store = getattr(
                config, "_marlin_packed_store_instance", None
            )
            if self.packed_store is None:
                architecture = (
                    config.architectures[0]
                    if getattr(config, "architectures", None)
                    else config.__class__.__name__
                )
                self.packed_store = MarlinPackedExpertStore(
                    packed_store_path,
                    {
                        "architecture": architecture,
                        "num_layers": int(config.num_hidden_layers),
                        "num_experts_per_layer": int(self.expert_num),
                        "hidden_size": int(config.hidden_size),
                        "intermediate_size": int(self.moe_intermediate_size),
                        "source_gguf_path": os.path.abspath(gguf_loader.gguf_path),
                    },
                    writable=bool(getattr(config, "build_marlin_packed_store", False)),
                )
                setattr(
                    config,
                    "_marlin_packed_store_instance",
                    self.packed_store,
                )

        if key + ".ffn_up_exps.weight" in gguf_loader.tensor_info:
            up_keys = [key + ".ffn_up_exps"] * self.expert_num
            gate_keys = [key + ".ffn_gate_exps"] * self.expert_num
            down_keys = [key + ".ffn_down_exps"] * self.expert_num
        else:
            up_keys = [key + f".ffn_up.{i}" for i in range(self.expert_num)]
            gate_keys = [key + f".ffn_gate.{i}" for i in range(self.expert_num)]
            down_keys = [key + f".ffn_down.{i}" for i in range(self.expert_num)]

        self.up_projs = [KLinearMarlin(up_keys[i], gguf_loader, config, device=device) for i in range(self.expert_num)]
        self.gate_projs = [KLinearMarlin(gate_keys[i], gguf_loader, config, device=device) for i in range(self.expert_num)]
        self.down_projs = [KLinearMarlin(down_keys[i], gguf_loader, config, device=device) for i in range(self.expert_num)]
        self.loading_lock = [[torch.cuda.Event() for _ in range(3)] for _ in range(self.expert_num)]
        # Create the CPU expert implementation.
        self.cpu_experts = KExpertsCPU(
            key,
            gguf_loader,
            config,
            n_routed_experts,
            orig_module,
            device="cpu",
            out_device=device,
        )

    def load(self, w: dict | nn.Parameter | tuple | None = None, device: str | None = None, warmup: bool = False):
        if device is None: device = self.device
        assert device.lower() != "cpu", "Marlin experts can only be loaded on GPU"
        use_tandem_scheduler = getattr(self.config, 'use_tandem_scheduler', True)
        if w is None and not use_tandem_scheduler:
            w = {} if self.packed_store is not None else self.load_weights()
        if KExpertsCache._instance is None:
            packed_sample = self.packed_store.first_expert() if self.packed_store else None
            if packed_sample is not None:
                sample_shape = self.packed_store.get_tensor_shape(
                    packed_sample[0],
                    packed_sample[1],
                    "up.qweight",
                )
            else:
                sample_up = self._load_raw_expert_weight("up", 0)
                self.up_projs[0].load(nn.Parameter(sample_up), device=device)
                sample_shape = self.up_projs[0].marlin_q_w_shape
            # Moving this weight here clears marlin_q_w and breaks later accesses.
            # self.up_projs[0].unload()
            
            # Read performance-model and scheduler settings from the config.
            performance_model_path = getattr(self.config, 'performance_model_path', None)
            gpu_memory_gb = getattr(self.config, 'gpu_memory_gb', 24.0)
            memory_ratio = getattr(self.config, 'memory_ratio', 0.3)
            transfer_chunks = getattr(self.config, 'transfer_chunks', 1)
            
            self.cache = KExpertsCache(
                self.config,
                shape=sample_shape,
                dtype=torch.int32,
                load_size=self.load_size,
                prefetch_size=self.prefetch_size,
                devices_usage=self.device_usage,
                performance_model_path=performance_model_path,
                use_tandem_scheduler=use_tandem_scheduler,
                gpu_memory_gb=gpu_memory_gb,
                memory_ratio=memory_ratio,
                transfer_chunks=transfer_chunks,
            )
            weights = None
        else:
            self.cache = KExpertsCache._instance
        self.cache.expert_modules[self.layer_idx] = self
        eager_materialize = getattr(self.config, 'eager_tandem_materialize', False)
        if use_tandem_scheduler and self.cache.tandem_scheduler is not None and eager_materialize:
            heat_init = bool(getattr(self.config, "tandem_prefill_heat_init", False))
            heat_history = getattr(self.config, "tandem_prefill_heat_history", None)
            if heat_init and heat_history and not getattr(self.cache, "tandem_prefill_heat_applied", False):
                self.cache.apply_prefill_heat_initial_allocation(heat_history)
            if heat_init and not getattr(self.cache, "tandem_prefill_heat_applied", False):
                self.cpu_experts.load()
                return
            for i in range(self.expert_num):
                if self.cache.tandem_scheduler.get_allocation(self.layer_idx, i) == 'gpu':
                    self.ensure_expert_resident(i, device=device)
            host_candidate_limit = max(
                0,
                int(getattr(
                    self.config,
                    "tandem_host_candidates_per_layer",
                    1,
                )),
            )
            dynamic_prefetch = (
                not getattr(self.config, "tandem_static_placement", False)
                and getattr(
                    self.config,
                    "tandem_prediction_policy",
                    "none",
                )
                == "deadline"
            )
            if dynamic_prefetch and host_candidate_limit > 0:
                cpu_candidates = self.cache.tandem_scheduler.layer_sorted_experts[
                    self.layer_idx
                ]["cpu"]
                for expert_idx in cpu_candidates[:host_candidate_limit]:
                    if expert_idx in self.materialized_experts:
                        continue
                    self.materialize_expert(expert_idx, device=device)
        elif isinstance(w, dict):
            for i in range(self.expert_num):
                self.materialize_expert(i, w=w, device=device)
            self.dtype = self.up_projs[0].dtype
        self.cpu_experts.load()
        return 

    def _load_raw_expert_weight(self, proj: str, expert_idx: int):
        packed_names = {
            "gate": self.key + ".ffn_gate_exps.weight",
            "up": self.key + ".ffn_up_exps.weight",
            "down": self.key + ".ffn_down_exps.weight",
        }
        name = packed_names[proj]
        if name in self.gguf_loader.tensor_info:
            if name not in self._expert_mmap_cache:
                self._expert_mmap_cache[name] = self.gguf_loader.get_mmap_tensor(name)
            return self.gguf_loader.load_expert_tensor(
                name,
                self._expert_mmap_cache[name],
                expert_idx,
                self.elements_per_tensor,
                device="cpu",
            )

        split_names = {
            "gate": self.key + f".ffn_gate.{expert_idx}.weight",
            "up": self.key + f".ffn_up.{expert_idx}.weight",
            "down": self.key + f".ffn_down.{expert_idx}.weight",
        }
        split_name = split_names[proj]
        if split_name not in self.gguf_loader.tensor_info:
            raise ValueError(f"Expert tensor {split_name} not found in gguf_loader")
        return self.gguf_loader.load_gguf_tensor(split_name, device="cpu")

    def materialize_expert(self, expert_idx: int, w: dict | None = None, device: str | None = None):
        if expert_idx in self.materialized_experts:
            return
        if device is None:
            device = self.device
        packed_hit = self.packed_store is not None and self.packed_store.has_expert(
            self.layer_idx, expert_idx
        )
        if packed_hit:
            packed = self.packed_store.load_expert(self.layer_idx, expert_idx)
            gate_qweight = self.gate_projs[expert_idx].load_packed_state(
                packed["gate"], device=device
            )
            up_qweight = self.up_projs[expert_idx].load_packed_state(
                packed["up"], device=device
            )
            down_qweight = self.down_projs[expert_idx].load_packed_state(
                packed["down"], device=device
            )
        else:
            if w is None or w.get("gate") is None:
                gate = self._load_raw_expert_weight("gate", expert_idx)
                up = self._load_raw_expert_weight("up", expert_idx)
                down = self._load_raw_expert_weight("down", expert_idx)
            else:
                gate = w["gate"][expert_idx, ...]
                up = w["up"][expert_idx, ...]
                down = w["down"][expert_idx, ...]
        if not packed_hit:
            self.up_projs[expert_idx].load(nn.Parameter(up), device=device)
            self.gate_projs[expert_idx].load(nn.Parameter(gate), device=device)
            self.down_projs[expert_idx].load(nn.Parameter(down), device=device)
            gate_qweight = self.gate_projs[expert_idx].move()
            up_qweight = self.up_projs[expert_idx].move()
            down_qweight = self.down_projs[expert_idx].move()
        self.loaded_experts_idx.append(expert_idx)
        if (
            not packed_hit
            and self.packed_store is not None
            and self.packed_store.writable
        ):
            self.packed_store.save_expert(
                self.layer_idx,
                expert_idx,
                {
                    "gate": self.gate_projs[expert_idx].export_packed_state(gate_qweight),
                    "up": self.up_projs[expert_idx].export_packed_state(up_qweight),
                    "down": self.down_projs[expert_idx].export_packed_state(down_qweight),
                },
            )
        self.cache.load_weights_to_storage(
            gate_qweight,
            up_qweight,
            down_qweight,
            expert_idx + self.layer_idx * self.expert_num,
            dtype=torch.int32,
        )
        self.materialized_experts.add(expert_idx)
        self.dtype = self.up_projs[expert_idx].dtype
        self._refresh_static_runner(expert_idx)

    def _invalidate_static_runner(self, expert_idx: int) -> None:
        self._static_expert_weights[expert_idx] = None
        self._static_expert_runners[expert_idx] = None
        self._static_expert_mlp_runners[expert_idx] = None

    def _refresh_static_runner(self, expert_idx: int) -> None:
        if getattr(self.config, "build_marlin_packed_store", False):
            return
        expert_uid = expert_idx + self.layer_idx * self.expert_num
        cache_device = self.cache.layer2device[self.layer_idx]
        if (
            expert_uid not in self.cache.loaded_experts_idx[cache_device][self.layer_idx]
            or expert_uid in self.cache.pending_expert_locks
        ):
            self._invalidate_static_runner(expert_idx)
            return
        static_weights, _ = self.cache.get_static_experts_weights(
            [expert_idx], self.layer_idx
        )
        resident_weights = static_weights[expert_idx]
        if self._static_expert_weights[expert_idx] is resident_weights and self._static_expert_runners[expert_idx] is not None:
            return
        self._static_expert_weights[expert_idx] = resident_weights
        gate_weight, up_weight, down_weight = resident_weights
        self._static_expert_runners[expert_idx] = (
            self.gate_projs[expert_idx].make_packed_token_runner(gate_weight),
            self.up_projs[expert_idx].make_packed_token_runner(up_weight),
            self.down_projs[expert_idx].make_packed_token_runner(down_weight),
        )
        if getattr(self.config, "hidden_act", None) == "silu":
            self._static_expert_mlp_runners[expert_idx] = self.gate_projs[
                expert_idx
            ].make_packed_token_mlp_runner(
                gate_weight,
                self.up_projs[expert_idx],
                up_weight,
                self.down_projs[expert_idx],
                down_weight,
            )

    def ensure_expert_resident(self, expert_idx: int, device: str | None = None):
        if device is None:
            device = self.device
        if expert_idx not in self.materialized_experts:
            self.materialize_expert(expert_idx, device=device)
            return
        expert_uid = expert_idx + self.layer_idx * self.expert_num
        cache_device = self.cache.layer2device[self.layer_idx]
        if expert_uid not in self.cache.loaded_experts_idx[cache_device][self.layer_idx]:
            if self.cache.gate_storage[expert_uid] is None:
                return
            self.cache.load_expert_weights(
                expert_uid,
                init=True,
                loading_lock=self.loading_lock[expert_idx],
            )
        self._refresh_static_runner(expert_idx)

    def unload(self):
        for i in self.loaded_experts_idx:
            self.up_projs[i].unload()
            self.gate_projs[i].unload()
            self.down_projs[i].unload()
        self.loaded_experts_idx = []
        self._static_expert_runners = [None] * self.expert_num
        self._static_expert_mlp_runners = [None] * self.expert_num

    def load_weights(self, override_key: str | None = None):
        res = {}
        if override_key is not None:
            keys = override_key
        else:
            keys = [self.key]

        gate = None
        up = None
        down = None

        for key in keys:
            if key + ".ffn_gate_exps.weight" in self.gguf_loader.tensor_info:
                gate = self.gguf_loader.load_gguf_tensor(key + ".ffn_gate_exps.weight")
                up = self.gguf_loader.load_gguf_tensor(key + ".ffn_up_exps.weight")
                down = self.gguf_loader.load_gguf_tensor(key + ".ffn_down_exps.weight")
                # tensors = self.load_multi(key, [".ffn_gate_exps.weight", ".ffn_up_exps.weight", ".ffn_down_exps.weight"])
            res = {"gate": gate, "up": up, "down": down}
        return res

    def _forward_gpu_expert_pipelined(
        self,
        current_state: torch.Tensor,
        expert_weights,
        gate_run,
        up_run,
        down_run,
        loading_lock,
    ) -> torch.Tensor:
        """Execute each usable projection as soon as its transfer completes."""
        gate_weight, up_weight, down_weight = expert_weights
        loading_lock[0].wait()
        gate_output = gate_run(current_state, gate_weight)
        activation = self.act_fn(gate_output)
        loading_lock[1].wait()
        up_output = up_run(current_state, up_weight)
        hidden_state = activation * up_output
        loading_lock[2].wait()
        return down_run(hidden_state, down_weight)

    def forward(
        self,
        input_tensor: torch.Tensor,
        expert_ids: torch.Tensor,
        weights: torch.Tensor,
        shared_experts: dict = None,
    ) -> torch.Tensor:
        org_device = input_tensor.device
        org_dtype = input_tensor.dtype
        target_device = getattr(self, "_device_obj", None)
        if target_device is None:
            target_device = torch.device(self.device)
            self._device_obj = target_device
        if input_tensor.device != target_device:
            input_tensor = input_tensor.to(self.device)
        if expert_ids.device != target_device:
            expert_ids = expert_ids.to(self.device)
        if weights.device != target_device:
            weights = weights.to(self.device)
        generate = input_tensor.size(0) == 1
        if (
            generate
            and getattr(self.config, "tandem_prefill_heat_init", False)
            and not getattr(self.cache, "tandem_prefill_materialized", False)
        ):
            self.cache.materialize_prefill_heat_allocations()
        if input_tensor.dtype != self.dtype:
            input_tensor = input_tensor.to(self.dtype)
        if weights.dtype != self.dtype:
            weights = weights.to(self.dtype)

        id_counts = None
        if not generate:
            unique_selected_experts = torch.unique(expert_ids).tolist()
            id_counts = torch.bincount(expert_ids.view(-1), minlength=self.expert_num).cpu()
        else:
            generate_expert_row_list = expert_ids.reshape(-1).detach().cpu().tolist()
            unique_selected_experts = []
            id_counts = [0] * self.expert_num
            for expert_idx in generate_expert_row_list:
                expert_idx = int(expert_idx)
                if expert_idx < 0 or expert_idx >= self.expert_num:
                    continue
                if id_counts[expert_idx] == 0:
                    unique_selected_experts.append(expert_idx)
                id_counts[expert_idx] += 1
        tandem_scheduler = self.cache.tandem_scheduler
        batched_decode = bool(
            not generate
            and getattr(self.config, "tandem_batched_decode_active", False)
        )
        if not generate and not batched_decode and self.layer_idx == 0 and tandem_scheduler is not None:
            self.cache.begin_tandem_request()
        static_placement = bool(
            generate
            and tandem_scheduler is not None
            and getattr(self.config, "tandem_static_placement", False)
        )
        if static_placement:
            gpu_allocation = tandem_scheduler.layer_allocations[self.layer_idx]["gpu"]
            gpu_idxs = [
                expert_idx
                for expert_idx in unique_selected_experts
                if int(expert_idx) in gpu_allocation
            ]
            cpu_idxs = [
                expert_idx
                for expert_idx in unique_selected_experts
                if int(expert_idx) not in gpu_allocation
            ]
            cpu_indexes = []
        else:
            direct_dynamic_placement = bool(
                generate
                and tandem_scheduler is not None
                and getattr(self.config, "tandem_prediction_policy", "none")
                == "deadline"
                and (
                    not self.cache.tandem_dynamic_active(self.layer_idx)
                    or (
                        self.cache.tandem_layer_calls[self.layer_idx] + 1
                    )
                    % self.cache.tandem_decision_interval
                    != 0
                )
            )
            if direct_dynamic_placement:
                if self.cache.tandem_dynamic_active(self.layer_idx):
                    self.cache.tandem_layer_calls[self.layer_idx] += 1
                token_counts = {
                    int(expert_idx): int(id_counts[expert_idx])
                    for expert_idx in unique_selected_experts
                    if int(expert_idx) < len(id_counts)
                }
                tandem_scheduler.observe_routes(self.layer_idx, token_counts)
                gpu_allocation = tandem_scheduler.layer_allocations[
                    self.layer_idx
                ]["gpu"]
                gpu_idxs = [
                    expert_idx
                    for expert_idx in unique_selected_experts
                    if int(expert_idx) in gpu_allocation
                ]
                cpu_idxs = [
                    expert_idx
                    for expert_idx in unique_selected_experts
                    if int(expert_idx) not in gpu_allocation
                ]
                cpu_indexes = []
            else:
                load_idxs, unload_idxs, org_indexes = self.cache.get_expert_place(
                    unique_selected_experts, self.layer_idx
                )
                cpu_idxs, gpu_idxs, cpu_indexes = self.cache.calc_experts(
                    load_idxs, unload_idxs, org_indexes, generate, id_counts, self.layer_idx
                )
        if tandem_scheduler is not None:
            if not static_placement:
                self.cache._prune_completed_prefetches()
                ready_gpu_idxs = []
                deferred_cpu_idxs = []
                for expert_idx in gpu_idxs:
                    expert_uid = int(expert_idx) + self.layer_idx * self.expert_num
                    if expert_idx in self.materialized_experts:
                        if self.cache.is_expert_available(expert_uid, prune=False):
                            ready_gpu_idxs.append(expert_idx)
                        else:
                            deferred_cpu_idxs.append(expert_idx)
                        continue
                    hit_count = int(id_counts[expert_idx]) if expert_idx < len(id_counts) else 1
                    self.gpu_candidate_hits[expert_idx] += max(1, hit_count)
                    if self.gpu_candidate_hits[expert_idx] >= self.materialize_hit_threshold:
                        self.materialize_expert(expert_idx)
                        if self.cache.is_expert_available(expert_uid, prune=False):
                            ready_gpu_idxs.append(expert_idx)
                        else:
                            deferred_cpu_idxs.append(expert_idx)
                    else:
                        deferred_cpu_idxs.append(expert_idx)
                if deferred_cpu_idxs:
                    self.cache.cache_telemetry["deferred_cpu_fallbacks"] += len(deferred_cpu_idxs)
                    cpu_idxs = list(cpu_idxs) + deferred_cpu_idxs
                    gpu_idxs = ready_gpu_idxs
        else:
            for expert_idx in gpu_idxs:
                self.materialize_expert(expert_idx)
        if (generate or batched_decode) and getattr(self.cache, "cache_telemetry", None) is not None:
            self.cache.record_decode_route_telemetry(
                self.layer_idx,
                unique_selected_experts,
                gpu_idxs,
                cpu_idxs,
            )
        if (
            generate
            and cpu_idxs
            and gpu_idxs
            and getattr(self.config, "tandem_gpu_full_hit_only", False)
        ):
            cpu_idxs = list(cpu_idxs) + list(gpu_idxs)
            gpu_idxs = []
        renormalize_gpu_top1 = False
        renormalize_single_gpu_expert = False
        if (
            generate
            and len(generate_expert_row_list) == 2
            and len(cpu_idxs) == 1
            and len(gpu_idxs) == 1
            and getattr(self.config, "tandem_resident_only_fallback", False)
        ):
            cpu_idxs = []
            renormalize_single_gpu_expert = True
        elif (
            generate
            and len(generate_expert_row_list) >= 2
            and getattr(self.config, "tandem_drop_cpu_top2", False)
        ):
            top1_expert = int(generate_expert_row_list[0])
            top2_expert = int(generate_expert_row_list[1])
            if top1_expert in gpu_idxs and top2_expert in cpu_idxs:
                cpu_idxs = [idx for idx in cpu_idxs if int(idx) != top2_expert]
                renormalize_gpu_top1 = True
        # The exported heat is intended to seed decode residency. Prefill has a
        # different token distribution and must not contaminate this signal.
        if self.cache.decode_route_heat_enabled and generate:
            for rank, expert_idx in enumerate(generate_expert_row_list):
                self.cache.marlin_route_rank_heat[self.layer_idx][rank][int(expert_idx)] += 1
            for expert_idx in unique_selected_experts:
                expert_idx = int(expert_idx)
                hits = int(id_counts[expert_idx]) if expert_idx < len(id_counts) else 0
                if hits <= 0:
                    continue
                self.cache.marlin_route_heat[self.layer_idx][expert_idx] += hits
                self.cache.marlin_route_hits[self.layer_idx] += hits

        if generate and len(gpu_idxs) == 0:
            self.cpu_experts.submit_for_one_decode(
                input_tensor[0],
                expert_ids[0],
                weights[0],
                expert_ids.size(1),
            )
            final_hidden_states = None
            if shared_experts is not None:
                final_hidden_states = shared_experts()
            cpu_out = self.cpu_experts.sync_for_one_decode().unsqueeze(0)
            if final_hidden_states is None:
                final_hidden_states = cpu_out
            else:
                final_hidden_states += cpu_out
            return final_hidden_states.to(device=org_device, dtype=org_dtype)

        expert_mask = None
        protected_gpu_experts = (
            tandem_scheduler.protected_gpu_experts[self.layer_idx]
            if tandem_scheduler is not None
            else set()
        )
        stable_gpu_idxs = set()
        if generate:
            for expert_idx in gpu_idxs:
                expert_idx_int = int(expert_idx)
                if static_placement:
                    stable_gpu_idxs.add(expert_idx_int)
                    continue
                if (
                    expert_idx_int not in protected_gpu_experts
                    or self._static_expert_weights[expert_idx_int] is None
                ):
                    self._refresh_static_runner(expert_idx_int)
                if self._static_expert_weights[expert_idx_int] is not None:
                    stable_gpu_idxs.add(expert_idx_int)
        fast_top2 = bool(
            generate
            and (static_placement or len(stable_gpu_idxs) == len(gpu_idxs))
            and len(generate_expert_row_list) == 2
            and len(unique_selected_experts) == 2
        )
        generate_positions = None
        if generate and not fast_top2:
            generate_positions = {int(expert_idx): pos for pos, expert_idx in enumerate(generate_expert_row_list)}
        else:
            if not generate:
                expert_mask = torch.nn.functional.one_hot(expert_ids, num_classes=self.expert_num).permute(2, 1, 0)
        if not generate:
            final_hidden_states = torch.zeros_like(input_tensor)
            idx_top_x_list = [torch.where(expert_mask[expert_idx]) for expert_idx in range(self.expert_num)]
            expert_weights, sorted_idx = self.cache.get_experts_weights(
                gpu_idxs, self.layer_idx, self.loading_lock, not batched_decode
            )
            active_cpu_tokens = []
            if len(cpu_idxs) != 0:
                cpu_experts_idxs = [[] for _ in range(input_tensor.size(0))]
                cpu_indexes = [[] for _ in range(input_tensor.size(0))]
                for expert_idx in cpu_idxs:
                    idx, top_x = idx_top_x_list[expert_idx]
                    for i, x in enumerate(top_x):
                        cpu_experts_idxs[x].append(expert_idx)
                        cpu_indexes[x].append(idx[i].item())
                active_cpu_tokens = [
                    i for i in range(len(cpu_experts_idxs)) if len(cpu_experts_idxs[i]) > 0
                ]
                if active_cpu_tokens:
                    sub_idxs = [list(cpu_experts_idxs[i]) for i in active_cpu_tokens]
                    sub_pos = [list(cpu_indexes[i]) for i in active_cpu_tokens]
                    size_per_token = torch.tensor(
                        [len(row) for row in sub_idxs], dtype=torch.int64
                    )
                    k_cols = expert_ids.size(1)
                    for r_i in range(len(sub_idxs)):
                        pad_n = k_cols - len(sub_idxs[r_i])
                        sub_idxs[r_i].extend([0] * pad_n)
                        sub_pos[r_i].extend([0] * pad_n)
                    sub_idxs_t = torch.tensor(sub_idxs, dtype=torch.long, device=expert_ids.device)
                    cpu_weights = torch.zeros(
                        (len(active_cpu_tokens), weights.size(1)),
                        dtype=weights.dtype,
                        device=weights.device,
                    )
                    for r_i, tok_i in enumerate(active_cpu_tokens):
                        valid_len = int(size_per_token[r_i].item())
                        cpu_weights[r_i, :valid_len] = weights[tok_i][sub_pos[r_i][:valid_len]]
                    sub_input = input_tensor[active_cpu_tokens]
                    self.cpu_experts.submit(sub_input, sub_idxs_t, cpu_weights, None, size_per_token)
            for expert_idx in sorted_idx:
                idx, top_x = idx_top_x_list[expert_idx]
                if top_x.numel() == 0:
                    continue
                current_state = input_tensor[top_x].reshape(-1, input_tensor.shape[-1])
                D = self._forward_gpu_expert_pipelined(
                    current_state,
                    expert_weights[expert_idx],
                    self.gate_projs[expert_idx],
                    self.up_projs[expert_idx],
                    self.down_projs[expert_idx],
                    self.loading_lock[expert_idx],
                )
                self.cache.mark_expert_used(
                    int(expert_idx) + self.layer_idx * self.expert_num
                )
                current_hidden_states = D * weights[top_x, idx, None]
                final_hidden_states.index_add_(0, top_x, current_hidden_states)
            if active_cpu_tokens:
                cpu_res = self.cpu_experts.sync().to(dtype=final_hidden_states.dtype, device=final_hidden_states.device)
                acc_idx = torch.tensor(active_cpu_tokens, dtype=torch.long, device=final_hidden_states.device)
                final_hidden_states.index_add_(0, acc_idx, cpu_res)
            if shared_experts is not None:
                shared_out = shared_experts()
                if shared_out is not None:
                    final_hidden_states += shared_out.to(dtype=final_hidden_states.dtype, device=final_hidden_states.device)
            if not batched_decode:
                self.cache.reset_buffer(self.layer_idx)
            return final_hidden_states.to(device=org_device, dtype=org_dtype)
        timeline_t0 = (
            time.perf_counter()
            if generate and getattr(self.cache, "timeline_telemetry_enabled", False)
            else None
        )
        timeline_cpu_t0 = None
        final_hidden_states = None
        if len(cpu_idxs) != 0:
            cpu_count = len(cpu_idxs)
            fast_hybrid_top2 = fast_top2 and cpu_count == 1 and len(gpu_idxs) == 1
            if fast_hybrid_top2:
                cpu_expert_idx = int(cpu_idxs[0])
                cpu_pos = (
                    0
                    if int(generate_expert_row_list[0]) == cpu_expert_idx
                    else 1
                )
                scheduled_idxs = expert_ids[0, cpu_pos : cpu_pos + 1]
                cpu_weights = weights[0, cpu_pos : cpu_pos + 1]
            else:
                scheduled_idxs = list(cpu_idxs) + list(gpu_idxs)
            if not fast_hybrid_top2:
                if generate_positions is not None:
                    weight_row = weights[0]
                    scheduled_weights = [
                        weight_row[generate_positions[int(expert_idx)]]
                        if int(expert_idx) in generate_positions
                        else weight_row.new_zeros(())
                        for expert_idx in scheduled_idxs
                    ]
                    cpu_weights = torch.stack(scheduled_weights)
                else:
                    scheduled_weights = []
                    expert_row = expert_ids[0]
                    weight_row = weights[0]
                    for expert_idx in scheduled_idxs:
                        matches = torch.where(expert_row == int(expert_idx))[0]
                        if matches.numel() == 0:
                            scheduled_weights.append(weight_row.new_zeros(()))
                        else:
                            scheduled_weights.append(weight_row[matches[0]])
                    cpu_weights = torch.stack(scheduled_weights).to(weights.device)
                scheduled_idxs = torch.tensor(
                    scheduled_idxs,
                    dtype=expert_ids.dtype,
                    device=expert_ids.device,
                )
            if timeline_t0 is not None:
                timeline_cpu_t0 = time.perf_counter()
            self.cpu_experts.submit_for_one_decode(input_tensor[0], scheduled_idxs, cpu_weights, cpu_count)
        if shared_experts is not None:
            final_hidden_states = shared_experts()
        runtime_gpu_start = None
        runtime_gpu_end = None
        if (
            generate
            and len(gpu_idxs) != 0
            and (
                getattr(self.cache, "runtime_performance_enabled", False)
                or timeline_t0 is not None
            )
        ):
            runtime_gpu_start = torch.cuda.Event(enable_timing=True)
            runtime_gpu_end = torch.cuda.Event(enable_timing=True)
            runtime_gpu_start.record()
        paired_gpu_top2 = False
        if (
            fast_top2
            and len(cpu_idxs) == 0
            and len(gpu_idxs) == 2
            and not renormalize_gpu_top1
            and not renormalize_single_gpu_expert
        ):
            first_expert = int(gpu_idxs[0])
            second_expert = int(gpu_idxs[1])
            first_run = self._static_expert_mlp_runners[first_expert]
            second_run = self._static_expert_mlp_runners[second_expert]
            pair_run = getattr(first_run, "run_pair_scaled", None)
            if pair_run is not None and second_run is not None:
                route_positions = {
                    int(generate_expert_row_list[0]): 0,
                    int(generate_expert_row_list[1]): 1,
                }
                pair_output = pair_run(
                    second_run,
                    input_tensor,
                    weights[0, route_positions[first_expert]],
                    weights[0, route_positions[second_expert]],
                )
                if pair_output is not None:
                    if final_hidden_states is None:
                        final_hidden_states = pair_output
                    else:
                        final_hidden_states += pair_output
                    if not static_placement:
                        for e_id in (first_expert, second_expert):
                            if e_id not in protected_gpu_experts:
                                self.cache.mark_expert_used(
                                    e_id + self.layer_idx * self.expert_num
                                )
                    paired_gpu_top2 = True
        if len(gpu_idxs) != 0 and not paired_gpu_top2:
            dynamic_gpu_idxs = [
                expert_idx
                for expert_idx in gpu_idxs
                if int(expert_idx) not in stable_gpu_idxs
            ]
            if not dynamic_gpu_idxs:
                expert_weights = None
                sorted_idx = gpu_idxs
            else:
                expert_weights, _ = self.cache.get_experts_weights(
                    dynamic_gpu_idxs, self.layer_idx, self.loading_lock
                )
                sorted_idx = gpu_idxs
            if not static_placement:
                self.cache.prefetch_expert(layer_idx=self.layer_idx)
            for expert_idx in sorted_idx:
                if fast_top2:
                    expert_idx_int = int(expert_idx)
                    if expert_idx_int == int(generate_expert_row_list[0]):
                        idx_pos = 0
                    elif expert_idx_int == int(generate_expert_row_list[1]):
                        idx_pos = 1
                    else:
                        continue
                    current_state = input_tensor
                    if renormalize_single_gpu_expert:
                        route_weight = weights.new_ones(())
                    elif renormalize_gpu_top1 and expert_idx_int == int(generate_expert_row_list[0]):
                        route_weight = weights.new_ones(())
                    else:
                        route_weight = weights[0, idx_pos]
                elif generate_positions is not None:
                    idx_pos = generate_positions.get(int(expert_idx))
                    if idx_pos is None:
                        continue
                    current_state = input_tensor
                    if renormalize_single_gpu_expert:
                        route_weight = weights.new_ones(())
                    elif renormalize_gpu_top1 and int(expert_idx) == int(generate_expert_row_list[0]):
                        route_weight = weights.new_ones(())
                    else:
                        route_weight = weights[0, idx_pos]
                else:
                    idx, top_x = torch.where(expert_mask[expert_idx])
                    current_state = input_tensor[None, top_x].squeeze(0)
                    route_weight = weights[top_x, idx, None]
                stable_expert = int(expert_idx) in stable_gpu_idxs
                fused_scaled_mlp = False
                if stable_expert:
                    expert_idx_int = int(expert_idx)
                    static_runners = self._static_expert_runners[expert_idx_int]
                    if static_runners is None:
                        raise RuntimeError(
                            f"Stable GPU expert {self.layer_idx}:{expert_idx_int} "
                            "is not materialized"
                        )
                    mlp_run = self._static_expert_mlp_runners[expert_idx_int]
                    D = (
                        mlp_run(current_state, route_weight)
                        if mlp_run is not None
                        else None
                    )
                    fused_scaled_mlp = D is not None
                    if D is None:
                        gate_run, up_run, down_run = static_runners
                        G = gate_run(current_state)
                        U = up_run(current_state)
                        H = self.act_fn(G) * U
                        D = down_run(H)
                    if not static_placement and expert_idx_int not in protected_gpu_experts:
                        self.cache.mark_expert_used(
                            expert_idx_int + self.layer_idx * self.expert_num
                        )
                else:
                    D = self._forward_gpu_expert_pipelined(
                        current_state,
                        expert_weights[expert_idx],
                        self.gate_projs[expert_idx].forward_packed_token,
                        self.up_projs[expert_idx].forward_packed_token,
                        self.down_projs[expert_idx].forward_packed_token,
                        self.loading_lock[expert_idx],
                    )
                    self.cache.mark_expert_used(
                        int(expert_idx) + self.layer_idx * self.expert_num
                    )
                current_hidden_states = D if fused_scaled_mlp else D * route_weight
                if generate:
                    if final_hidden_states is None:
                        final_hidden_states = current_hidden_states
                    else:
                        final_hidden_states += current_hidden_states
                else:
                    final_hidden_states.index_add_(0, top_x, current_hidden_states)
        if runtime_gpu_start is not None and runtime_gpu_end is not None:
            runtime_gpu_end.record()
            runtime_gpu_end.synchronize()
            gpu_elapsed_ms = runtime_gpu_start.elapsed_time(runtime_gpu_end)
            if getattr(self.cache, "runtime_performance_enabled", False):
                runtime_gpu_counts = {
                    int(expert_idx): (
                        int(id_counts[int(expert_idx)])
                        if int(expert_idx) < len(id_counts)
                        else 1
                    )
                    for expert_idx in gpu_idxs
                }
                self.cache.performance_model.record_runtime_gpu(
                    self.layer_idx,
                    runtime_gpu_counts,
                    gpu_elapsed_ms,
                )
            if timeline_t0 is not None:
                self.cache.cache_telemetry["gpu_branch_ms_total"] += float(gpu_elapsed_ms)
        if len(cpu_idxs) != 0:
            cpu_out = self.cpu_experts.sync_for_one_decode().unsqueeze(0)
            if timeline_cpu_t0 is not None:
                self.cache.cache_telemetry["cpu_branch_ms_total"] += (
                    time.perf_counter() - timeline_cpu_t0
                ) * 1000.0
            if final_hidden_states is None:
                final_hidden_states = cpu_out
            else:
                final_hidden_states += cpu_out
        if timeline_t0 is not None:
            self.cache.cache_telemetry["critical_path_ms_total"] += (
                time.perf_counter() - timeline_t0
            ) * 1000.0
            self.cache.cache_telemetry["timeline_layer_calls"] += 1
        return final_hidden_states.to(device=org_device, dtype=org_dtype)
    
# untested, CUDA OOM
class KExpertsTorch(KExpertsBase):
    expert_num: int
    loaded_experts_idx: list[int]
    gate: torch.Tensor
    up: torch.Tensor
    down: torch.Tensor
    def __init__(
        self,
        key: str,
        gguf_loader: GGUFLoader,
        config: PretrainedConfig,
        n_routed_experts: int,
        orig_module: nn.Module = None,
        device: str = "cpu",
        **kwargs
    ):
        super().__init__(key, gguf_loader, config, orig_module, device, **kwargs)
        self.layer_idx = int(key.split(".")[1])
        self.expert_num = n_routed_experts
        # self.loaded_experts_idx = []
        self.act_fn = ACT2FN[config.hidden_act]
        self.device = device
        self.elements_per_tensor = config.moe_intermediate_size * config.hidden_size
        self.gate = [None for _ in range(self.expert_num)]
        self.up = [None for _ in range(self.expert_num)]
        self.down = [None for _ in range(self.expert_num)]
        self.dtype = torch.get_default_dtype()
        self.cache = KExpertsCache._instance
        self.loading_lock = [[torch.cuda.Event() for _ in range(3)] for _ in range(self.expert_num)]

    def load(self, w: dict | nn.Parameter | tuple | None = None, device: str | None = None, warmup: bool = False):
        if device is None:
            device = self.device
        if w is None:
            w = self.load_weights(device=device)[self.key]
        if isinstance(w, dict):
            for expert_idx in range(self.expert_num):
                self.cache.load_weights_to_storage(
                    w["gate"][expert_idx],
                    w["up"][expert_idx],
                    w["down"][expert_idx],
                    expert_idx + self.layer_idx * self.expert_num,
                    dtype=self.dtype,
                )
        w = None
        return

    def unload(self):
        if self.cache is None:
            return
        for expert_idx in range(self.expert_num):
            self.cache.unload_expert_weights(
                expert_uid=expert_idx + self.layer_idx * self.expert_num,
            )

    def load_weights(self, override_key: str | None = None):
        res = {}
        if override_key is not None:
            keys = override_key
        else:
            keys = [self.key]

        gate = None
        up = None
        down = None

        for key in keys:
            if key + ".ffn_gate_exps.weight" in self.gguf_loader.tensor_info:
                gate = self.gguf_loader.get_mmap_tensor(key + ".ffn_gate_exps.weight")
                up = self.gguf_loader.get_mmap_tensor(key + ".ffn_up_exps.weight")
                down = self.gguf_loader.get_mmap_tensor(key + ".ffn_down_exps.weight")
            res = {"gate": gate, "up": up, "down": down}
        return res

    def forward(self, hidden_states_cpu: torch.Tensor, selected_experts_cpu: torch.Tensor, routing_weights_cpu: torch.Tensor) -> torch.Tensor:

        org_device = hidden_states_cpu.device
        hidden_states_cpu = hidden_states_cpu.to(self.device)
        selected_experts_cpu = selected_experts_cpu.to(self.device)
        routing_weights_cpu = routing_weights_cpu.to(self.device)
        
        batch_sequence_length, hidden_dim = hidden_states_cpu.size()

        final_hidden_states = torch.zeros(
            (batch_sequence_length, hidden_dim), dtype=self.gate.dtype, device=hidden_states_cpu.device
        )
        org_dtype = hidden_states_cpu.dtype
        hidden_states_cpu = hidden_states_cpu.to(self.gate.dtype)
        routing_weights_cpu = routing_weights_cpu.to(self.gate.dtype)
        # One hot encode the selected experts to create an expert mask
        # this will be used to easily index which expert is going to be sollicitated
        expert_mask = torch.nn.functional.one_hot(selected_experts_cpu, num_classes=self.expert_num).permute(2, 1, 0)

        unique_selected_experts = torch.unique(selected_experts_cpu).tolist()
        expert_weights, sorted_idx = self.cache.get_experts_weights(
            unique_selected_experts, self.layer_idx, self.loading_lock
        )
        self.cache.prefetch_expert(layer_idx=self.layer_idx)
        # Loop over all available experts in the model and perform the computation on each expert
        for expert_idx in sorted_idx:
            idx, top_x = torch.where(expert_mask[expert_idx])
            # Index the correct hidden states and compute the expert hidden state for
            # the current expert. We need to make sure to multiply the output hidden
            # states by `routing_weights` on the corresponding tokens (top-1 and top-2)
            current_state = hidden_states_cpu[None, top_x].reshape(-1, hidden_dim)
            gate_weight, up_weight, down_weight = expert_weights[expert_idx]
            self.loading_lock[expert_idx][0].wait()
            G = current_state @ self.gate[expert_idx,...].T
            A = self.act_fn(G)
            self.loading_lock[expert_idx][1].wait()
            U = current_state @ self.up[expert_idx,...].T
            H = A * U  # Element-wise multiplication
            self.loading_lock[expert_idx][2].wait()
            current_hidden_states = H @ self.down[expert_idx,...].T * routing_weights_cpu[top_x, idx, None]
            self.cache.mark_expert_used(
                int(expert_idx) + self.layer_idx * self.expert_num
            )
            # However `index_add_` only support torch tensors for indexing so we'll use
            # the `top_x` tensor here.
            final_hidden_states.index_add_(0, top_x, current_hidden_states)


        return final_hidden_states.to(dtype=org_dtype, device=org_device)

class KScoreAwareCache:
    # S =α×TopP(s)+(1−α)×S
    _instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super(KScoreAwareCache, cls).__new__(cls)
        return cls._instance

    def __init__(self, num_layers, num_experts, alpha=0.5, p=12):
        self.num_experts = num_experts
        self.num_layers = num_layers
        self.alpha = alpha
        self.p = p
        self.priority_scores = [0.0] * (num_layers * num_experts)
        self.priority_scores = torch.tensor(self.priority_scores, dtype=torch.float32, device="cuda")

    def update_priority_scores(self, layer_idx, routing_scores):
        top_p_scores, top_p_id = torch.topk(routing_scores, self.p, dim=1)
        top_p_scores = top_p_scores[0]
        top_p_id = top_p_id[0]

        start_idx = layer_idx * self.num_experts
        end_idx = (layer_idx + 1) * self.num_experts
        current_priority_scores = self.priority_scores[start_idx:end_idx]

        mask = torch.zeros(self.num_experts, dtype=torch.bool, device=top_p_id.device)
        mask[top_p_id] = True

        current_priority_scores[mask] = self.alpha * top_p_scores + (1 - self.alpha) * current_priority_scores[mask]
        current_priority_scores[~mask] = (1 - self.alpha) * current_priority_scores[~mask]

        self.priority_scores[start_idx:end_idx] = current_priority_scores

    def get_expert_to_unload(self, experts=None):
        # find the expert with the lowest priority score
        if experts is None:
            experts = torch.arange(self.num_experts, device=self.priority_scores.device)
        else:
            experts = torch.tensor(list(experts.keys()), device=self.priority_scores.device)

        expert_scores = self.priority_scores[experts]
        min_expert_idx = torch.argmin(expert_scores)
        min_expert = experts[min_expert_idx].item()

        return min_expert

    def get_experts_to_prefetch(self, layer_idx, k):
        # get the top k experts with the highest priority scores
        priority_scores = self.priority_scores[layer_idx * self.num_experts : (layer_idx + 1) * self.num_experts]
        top_k_scores, top_k_id = torch.topk(torch.tensor(priority_scores), k)
        return top_k_id

class KExpertsCache:
    _instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super(KExpertsCache, cls).__new__(cls)
        return cls._instance

    def __init__(
        self,
        config: PretrainedConfig,
        load_size=None,
        shape=None,
        prefetch_size=None,
        dtype=torch.get_default_dtype(),
        devices_usage=None,
        performance_model_path: Optional[str] = None,
        use_tandem_scheduler: bool = True,
        gpu_memory_gb: float = 24.0,
        memory_ratio: float = 0.3,
        transfer_chunks: int = 1,
    ):
        if not hasattr(self, "initialized"):
            self.config = config
            if load_size is None:
                self.load_size = [16] * (config.num_hidden_layers)
            else:
                assert len(load_size) == config.num_hidden_layers
                self.load_size = load_size
            if prefetch_size is None:
                self.prefetch_size = 0
            else:
                self.prefetch_size = prefetch_size
            self.dtype = dtype
            self.transfer_chunks = max(1, int(transfer_chunks))
            self.min_transfer_chunk_bytes = max(1, int(getattr(config, "tandem_min_transfer_chunk_bytes", 1 << 20)))
            self.tandem_prefetch_materialize = bool(getattr(config, "tandem_prefetch_materialize", False))
            self.tandem_pinned_staging_slot_count = max(
                0,
                int(getattr(config, "tandem_pinned_staging_slots", 2)),
            )
            if hasattr(config, "n_routed_experts"):
                self.model_n = 0
                self.expert_num_per_layer = config.n_routed_experts
                self.total_expert_num = config.n_routed_experts * (config.num_hidden_layers)
                self.hidden_size = config.hidden_size
                self.moe_intermediate_size = config.moe_intermediate_size
            elif hasattr(config, "num_local_experts"):
                self.model_n = 1
                self.expert_num_per_layer = config.num_local_experts
                self.total_expert_num = config.num_local_experts * (config.num_hidden_layers)
                self.hidden_size = config.hidden_size
                self.moe_intermediate_size = config.intermediate_size
            elif hasattr(config, "num_experts"):
                self.model_n = 2
                self.expert_num_per_layer = config.num_experts
                self.total_expert_num = config.num_experts * (config.num_hidden_layers)
                self.hidden_size = config.hidden_size
                self.moe_intermediate_size = config.intermediate_size
            else:
                raise ValueError("config error, n_routed_experts or num_local_experts or num_experts not found")
            self.top_k = (
                getattr(config, "num_experts_per_tok", None)
                or getattr(config, "num_local_experts_per_tok", None)
                or getattr(config, "num_experts_per_token", None)
                or 2
            )
            if shape is None:
                self.gate_shape = torch.Size([self.moe_intermediate_size, self.hidden_size])
                self.up_shape = torch.Size([self.moe_intermediate_size, self.hidden_size])
                self.down_shape = torch.Size([self.hidden_size, self.moe_intermediate_size])
            else:
                self.gate_shape = shape
                self.up_shape = shape
                self.down_shape = shape
            # default to load experts on cuda:0
            if devices_usage is None:
                devices_usage = {}
                devices_usage["cuda:0"] = [i for i in range(0, config.num_hidden_layers)]
            self.devices_usage = devices_usage
            self.layer2device = {}
            for device, layers in devices_usage.items():
                for layer in layers:
                    self.layer2device[layer] = device

            # DRAM
            size_per_expert = self.dtype.itemsize * self.gate_shape.numel()
            self.capacity_report = {
                "mode": (
                    "auto"
                    if bool(getattr(config, "tandem_auto_gpu_capacity", False))
                    else "declared"
                ),
                "devices": {},
            }
            if use_tandem_scheduler:
                qweight_slot_bytes = 3 * size_per_expert
                slot_size_bytes = qweight_slot_bytes
                packed_store_path = getattr(config, "marlin_packed_store_path", None)
                if packed_store_path:
                    try:
                        store_summary = packed_store_summary(packed_store_path)
                        slot_size_bytes = max(
                            slot_size_bytes,
                            int(store_summary["maximum_expert_file_bytes"]),
                        )
                        self.capacity_report["packed_store"] = store_summary
                    except Exception as exc:
                        self.capacity_report["packed_store_error"] = str(exc)
                else:
                    # Scales, indices, workspaces, and bound runner buffers live
                    # outside the qweight slot. Keep a conservative allowance.
                    slot_size_bytes = int(slot_size_bytes * 1.08)

                adjusted_load_size = list(self.load_size)
                originally_requested_slots = sum(adjusted_load_size)
                reserve_bytes = int(
                    max(
                        0.0,
                        float(
                            getattr(
                                config,
                                "tandem_gpu_memory_reserve_gb",
                                0.75,
                            )
                        ),
                    )
                    * 1024**3
                )
                reserve_ratio = max(
                    0.0,
                    float(
                        getattr(
                            config,
                            "tandem_gpu_memory_reserve_ratio",
                            0.05,
                        )
                    ),
                )
                first_moe_layer = int(getattr(config, "first_k_dense_replace", 0) or 0)
                for device, raw_layers in self.devices_usage.items():
                    layers = list(raw_layers)
                    moe_layers_on_device = [l for l in layers if l >= first_moe_layer]
                    requested_total = sum(
                        adjusted_load_size[layer] for layer in layers
                    )
                    try:
                        with torch.cuda.device(device):
                            free_bytes, total_bytes = torch.cuda.mem_get_info()
                    except Exception as exc:
                        total_bytes = int(float(gpu_memory_gb) * 1024**3)
                        free_bytes = total_bytes
                        self.capacity_report["devices"].setdefault(
                            str(device),
                            {},
                        )["probe_error"] = str(exc)
                    effective_total, report = resolve_safe_gpu_slots(
                        free_bytes=int(free_bytes),
                        total_bytes=int(total_bytes),
                        slot_bytes=slot_size_bytes,
                        requested_slots=requested_total,
                        minimum_slots=len(moe_layers_on_device),
                        reserve_bytes=reserve_bytes,
                        reserve_ratio=reserve_ratio,
                        memory_ratio=memory_ratio,
                        allow_partial_layers=bool(
                            getattr(config, "tandem_auto_gpu_capacity", False)
                        ),
                    )
                    report["qweight_slot_bytes"] = int(qweight_slot_bytes)
                    self.capacity_report["devices"][str(device)] = {
                        **self.capacity_report["devices"].get(str(device), {}),
                        **report,
                    }
                    if effective_total >= requested_total:
                        continue

                    route_heat = getattr(config, "tandem_route_heat", None)
                    can_recompute_global = (
                        len(self.devices_usage) == 1
                        and not bool(
                            getattr(
                                config,
                                "tandem_layer_cache_explicit",
                                False,
                            )
                        )
                    )
                    if can_recompute_global:
                        from tandem_policy import resolve_layer_cache_sizes

                        adjusted_load_size = resolve_layer_cache_sizes(
                            max(1, max(adjusted_load_size)),
                            None,
                            num_layers=config.num_hidden_layers,
                            num_experts=self.expert_num_per_layer,
                            total_slots=effective_total,
                            route_heat=route_heat,
                            allow_zero_slots=True,
                            first_moe_layer=first_moe_layer,
                        )
                    else:
                        overflow = requested_total - effective_total
                        min_floor = 0 if effective_total < len(layers) else 1
                        while overflow:
                            candidates = [
                                layer
                                for layer in layers
                                if adjusted_load_size[layer] > min_floor
                            ]
                            if not candidates:
                                break
                            layer = max(
                                candidates,
                                key=lambda item: (
                                    adjusted_load_size[item],
                                    item,
                                ),
                            )
                            adjusted_load_size[layer] -= 1
                            overflow -= 1
                self.load_size = adjusted_load_size
                config.load_size = list(adjusted_load_size)
                self.capacity_report["resolved_layer_cache_sizes"] = list(
                    adjusted_load_size
                )
                self.capacity_report["resolved_total_slots"] = sum(
                    adjusted_load_size
                )
                print(
                    "TandemMoE GPU capacity: "
                    f"mode={self.capacity_report['mode']} "
                    f"requested={originally_requested_slots} "
                    f"resolved={sum(adjusted_load_size)} "
                    f"slot_bytes={slot_size_bytes}"
                )
                capacity_report_path = getattr(
                    config,
                    "tandem_save_capacity_report",
                    None,
                )
                if capacity_report_path:
                    output_path = os.path.abspath(capacity_report_path)
                    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
                    temporary_path = output_path + ".tmp"
                    with open(temporary_path, "w", encoding="utf-8") as handle:
                        json.dump(
                            self.capacity_report,
                            handle,
                            indent=2,
                            sort_keys=True,
                        )
                    os.replace(temporary_path, output_path)
                    print(f"TandemMoE capacity report: {output_path}")
            if use_tandem_scheduler:
                self.gate_storage = [None] * self.total_expert_num
                self.up_storage = [None] * self.total_expert_num
                self.down_storage = [None] * self.total_expert_num
            else:
                total_size = size_per_expert * self.total_expert_num
                gate_large = torch.UntypedStorage(total_size).pin_memory()
                up_large = torch.UntypedStorage(total_size).pin_memory()
                down_large = torch.UntypedStorage(total_size).pin_memory()

                self.gate_storage = [
                    gate_large[i * size_per_expert : (i + 1) * size_per_expert] for i in range(self.total_expert_num)
                ]
                self.up_storage = [
                    up_large[i * size_per_expert : (i + 1) * size_per_expert] for i in range(self.total_expert_num)
                ]
                self.down_storage = [
                    down_large[i * size_per_expert : (i + 1) * size_per_expert] for i in range(self.total_expert_num)
                ]

            # VRAM
            self.gate_memory = {}
            self.up_memory = {}
            self.down_memory = {}
            self.buffer_gate_memory = {}
            self.buffer_up_memory = {}
            self.buffer_down_memory = {}
            self.gate_views = {}
            self.up_views = {}
            self.down_views = {}
            self.buffer_gate_views = {}
            self.buffer_up_views = {}
            self.buffer_down_views = {}
            static_placement = bool(getattr(config, "tandem_static_placement", False))
            # TandemMoE keeps prefill on the CPU and decode replacements reuse
            # an evicted layer slot. The legacy full-layer GPU buffer is only
            # needed by the original non-scheduler prefill cache path.
            buffer_experts_num = (
                self.expert_num_per_layer
                if not use_tandem_scheduler and not static_placement
                else 0
            )
            for device in devices_usage:
                load_experts_num = sum(self.load_size[layer_idx] for layer_idx in self.devices_usage[device])
                total_size = load_experts_num * size_per_expert
                if load_experts_num > 0:
                    total_gate_memory = torch.UntypedStorage(total_size, device=device)
                    self.gate_memory[device] = [
                        total_gate_memory[i * size_per_expert : (i + 1) * size_per_expert] for i in range(load_experts_num)
                    ]
                    self.gate_views[device] = [
                        torch.as_tensor(storage, dtype=dtype, device=device).view(self.gate_shape)
                        for storage in self.gate_memory[device]
                    ]
                    total_up_memory = torch.UntypedStorage(total_size, device=device)
                    self.up_memory[device] = [
                        total_up_memory[i * size_per_expert : (i + 1) * size_per_expert] for i in range(load_experts_num)
                    ]
                    self.up_views[device] = [
                        torch.as_tensor(storage, dtype=dtype, device=device).view(self.up_shape)
                        for storage in self.up_memory[device]
                    ]
                    total_down_memory = torch.UntypedStorage(total_size, device=device)
                    self.down_memory[device] = [
                        total_down_memory[i * size_per_expert : (i + 1) * size_per_expert] for i in range(load_experts_num)
                    ]
                    self.down_views[device] = [
                        torch.as_tensor(storage, dtype=dtype, device=device).view(self.down_shape)
                        for storage in self.down_memory[device]
                    ]
                else:
                    self.gate_memory[device] = []
                    self.gate_views[device] = []
                    self.up_memory[device] = []
                    self.up_views[device] = []
                    self.down_memory[device] = []
                    self.down_views[device] = []

                if buffer_experts_num:
                    buffer_total_size = buffer_experts_num * size_per_expert
                    buffer_total_gate_memory = torch.UntypedStorage(buffer_total_size, device=device)
                    self.buffer_gate_memory[device] = [
                        buffer_total_gate_memory[i * size_per_expert : (i + 1) * size_per_expert]
                        for i in range(buffer_experts_num)
                    ]
                    self.buffer_gate_views[device] = [
                        torch.as_tensor(storage, dtype=dtype, device=device).view(self.gate_shape)
                        for storage in self.buffer_gate_memory[device]
                    ]
                    buffer_total_up_memory = torch.UntypedStorage(buffer_total_size, device=device)
                    self.buffer_up_memory[device] = [
                        buffer_total_up_memory[i * size_per_expert : (i + 1) * size_per_expert]
                        for i in range(buffer_experts_num)
                    ]
                    self.buffer_up_views[device] = [
                        torch.as_tensor(storage, dtype=dtype, device=device).view(self.up_shape)
                        for storage in self.buffer_up_memory[device]
                    ]
                    buffer_total_down_memory = torch.UntypedStorage(buffer_total_size, device=device)
                    self.buffer_down_memory[device] = [
                        buffer_total_down_memory[i * size_per_expert : (i + 1) * size_per_expert]
                        for i in range(buffer_experts_num)
                    ]
                    self.buffer_down_views[device] = [
                        torch.as_tensor(storage, dtype=dtype, device=device).view(self.down_shape)
                        for storage in self.buffer_down_memory[device]
                    ]
                else:
                    self.buffer_gate_memory[device] = []
                    self.buffer_up_memory[device] = []
                    self.buffer_down_memory[device] = []
                    self.buffer_gate_views[device] = []
                    self.buffer_up_views[device] = []
                    self.buffer_down_views[device] = []
                self.buffer_slots = [-1] * buffer_experts_num
                # print(f"device {device} memory: {3 * total_gate_memory.size() / 1024 / 1024 / 1024}GB")
                # print(f"device {device} dtype: {dtype}")

            # current loaded experts index and position in memory
            self.loaded_experts_idx = {}
            for device, layers in self.devices_usage.items():
                self.loaded_experts_idx[device] = {}
                for layer in layers:
                    self.loaded_experts_idx[device][layer] = {}
            self.free_memory_slots, self.slots2layer = self.initialize_free_memory_slots()

            # CUDA Stream
            first_device = next(iter(self.devices_usage.keys()), "cuda:0")
            self.copy_streams = {}
            self.prefetch_streams = {}
            for stream_device in self.devices_usage:
                with torch.cuda.device(stream_device):
                    self.copy_streams[stream_device] = torch.cuda.Stream()
                    self.prefetch_streams[stream_device] = torch.cuda.Stream()
            self.copy_stream = self.copy_streams[first_device]
            self.prefetch_stream = self.prefetch_streams[first_device]
            self.pinned_staging_slots = {}
            static_placement = bool(getattr(config, "tandem_static_placement", False))
            staging_slot_count = (
                0 if static_placement else self.tandem_pinned_staging_slot_count
            )
            for stream_device in self.devices_usage:
                slots = []
                with torch.cuda.device(stream_device):
                    for _ in range(staging_slot_count):
                        slots.append(
                            {
                                "gate": torch.UntypedStorage(size_per_expert).pin_memory(),
                                "up": torch.UntypedStorage(size_per_expert).pin_memory(),
                                "down": torch.UntypedStorage(size_per_expert).pin_memory(),
                                "ready": torch.cuda.Event(),
                                "busy": False,
                            }
                        )
                self.pinned_staging_slots[stream_device] = slots
            self.prefetch_lock = [[torch.cuda.Event() for _ in range(3)] for _ in range(self.expert_num_per_layer)]
            self.pending_expert_locks = {}
            self.active_expert_uids = set()
            self.slot_last_use_events = {
                device: {} for device in self.devices_usage
            }
            self.prefetching = False
            self.prefetch_issued_count = 0
            self.hits = 0
            self.misses = 0
            self.fetch_hits = 0
            self.fetch_misses = 0
            self.fetchs = {}
            self.tandem_prefetch_pending = defaultdict(set)
            self.tandem_prefill_heat_applied = False
            self.tandem_prefill_materialized = False
            self.runtime_performance_enabled = bool(
                getattr(config, "tandem_runtime_performance_path", None)
            )
            self.decode_route_heat_enabled = bool(
                getattr(config, "tandem_save_decode_heat_path", None)
            )
            self.tandem_save_decode_heat_path = getattr(
                config, "tandem_save_decode_heat_path", None
            )
            self.marlin_route_heat = defaultdict(lambda: defaultdict(int))
            self.marlin_route_rank_heat = defaultdict(
                lambda: defaultdict(lambda: defaultdict(int))
            )
            self.marlin_route_hits = defaultdict(int)
            self.initialized = True

            self.prefill = None
            self.tandem_decision_interval = max(1, int(getattr(config, "tandem_decision_interval", 1)))
            self.tandem_dynamic_start_tokens = max(
                0,
                int(getattr(config, "tandem_dynamic_start_tokens", 128)),
            )
            self.tandem_layer_calls = defaultdict(int)
            self.prefetch_context = {}
            self.expert_modules = {}
            self.expert_qweight_slot_bytes = 3 * size_per_expert
            self.timeline_telemetry_enabled = bool(
                getattr(config, "tandem_enable_timeline_telemetry", False)
            )
            self.prefetched_unused_uids = set()
            self.cache_telemetry = {}
            self.reset_cache_telemetry()

            self.score_aware_cache = KScoreAwareCache._instance
            
            # Initialize the performance model and scheduler.
            self.use_tandem_scheduler = use_tandem_scheduler
            self.performance_model = None
            self.tandem_scheduler = None
            
            if use_tandem_scheduler:
                # Create the performance model.
                self.performance_model = ExpertPerformanceModel(
                    num_layers=config.num_hidden_layers,
                    num_experts_per_layer=self.expert_num_per_layer,
                    hidden_size=self.hidden_size,
                    intermediate_size=self.moe_intermediate_size,
                    dtype=dtype
                )
                
                # Load measured data when a profile is available; otherwise run
                # a fast (<0.2s) online micro-calibration for the active device.
                if performance_model_path and os.path.exists(performance_model_path):
                    self.performance_model.load(performance_model_path)
                    print(f"Loaded performance model: {performance_model_path}")
                elif not getattr(config, "build_marlin_packed_store", False):
                    first_cuda = next(
                        (
                            str(dev)
                            for dev in self.devices_usage
                            if str(dev).startswith("cuda")
                        ),
                        "cuda:0",
                    )
                    probed = self.performance_model.calibrate_device_defaults(
                        slot_bytes=3 * size_per_expert,
                        device=first_cuda,
                    )
                    print(
                        "Online startup micro-calibration (PerfTable defaults): "
                        f"cpu={probed['cpu_exec']:.3f}ms, gpu={probed['gpu_exec']:.3f}ms, "
                        f"h2d={probed['cpu_to_gpu']:.3f}ms"
                    )
                
                # Create the scheduler.
                self.tandem_scheduler = TandemScheduler(
                    performance_model=self.performance_model,
                    num_layers=config.num_hidden_layers,
                    num_experts_per_layer=self.expert_num_per_layer,
                    gpu_memory_gb=gpu_memory_gb,
                    memory_ratio=memory_ratio,
                    beta=float(getattr(config, "tandem_esh_beta", 0.2)),
                    max_gpu_experts_per_layer=max(self.load_size) if self.load_size else None,
                    layer_gpu_capacities=self.load_size,
                    expert_size_bytes=3 * size_per_expert,
                    num_gpu_devices=sum(
                        1
                        for device in self.devices_usage
                        if str(device).startswith("cuda")
                    ),
                    prediction_policy=getattr(config, "tandem_prediction_policy", "deadline"),
                    prefetch_priority_threshold=getattr(config, "tandem_prefetch_priority_threshold", 0.0),
                    prefetch_confidence_threshold=getattr(config, "tandem_prefetch_confidence_threshold", -1.0),
                    prefetch_gate_mode=getattr(config, "tandem_prefetch_gate_mode", "confidence"),
                    prefetch_margin_threshold=getattr(config, "tandem_prefetch_margin_threshold", 0.08),
                    enable_deadline_check=bool(getattr(config, "tandem_enable_deadline_check", True)),
                    enable_deferred_prefetch=bool(getattr(config, "tandem_enable_deferred_prefetch", True)),
                    eager_unthrottled_replace=bool(getattr(config, "tandem_eager_unthrottled_replace", False)),
                    chunk_setup_ms=float(getattr(config, "tandem_chunk_setup_ms", 0.0)),
                    transfer_chunks=getattr(config, "transfer_chunks", 1),
                    min_transfer_chunk_bytes=getattr(config, "tandem_min_transfer_chunk_bytes", 1 << 20),
                    prefetch_reuse_horizon=getattr(config, "tandem_prefetch_reuse_horizon", 32),
                    prefetch_replace=getattr(config, "tandem_prefetch_replace", False),
                    stable_heat_coverage=getattr(config, "tandem_stable_heat_coverage", 1.0),
                    min_elastic_slots=getattr(config, "tandem_min_elastic_slots", 1),
                    replacement_margin=getattr(config, "tandem_replacement_margin", 1.0),
                    replacement_warmup_margin=getattr(
                        config,
                        "tandem_replacement_warmup_margin",
                        1.5,
                    ),
                    replacement_warmup_tokens=getattr(
                        config,
                        "tandem_replacement_warmup_tokens",
                        128,
                    ),
                    replacement_margin_decay_tokens=getattr(
                        config,
                        "tandem_replacement_margin_decay_tokens",
                        128,
                    ),
                    replacement_cooldown=getattr(config, "tandem_replacement_cooldown", 8),
                    min_net_benefit_ms=getattr(config, "tandem_min_net_benefit_ms", 0.0),
                    top_k=self.top_k,
                    first_moe_layer=int(getattr(config, "first_k_dense_replace", 0) or 0),
                )
                # Establish the initial placement.
                self.tandem_scheduler.initial_allocation()
                decode_heat_path = getattr(config, "tandem_decode_heat_path", None)
                if decode_heat_path and os.path.exists(decode_heat_path):
                    try:
                        with open(decode_heat_path, "r", encoding="utf-8") as f:
                            raw_decode_heat = json.load(f)
                        decode_heat = {
                            int(layer_idx): {
                                int(expert_idx): int(count)
                                for expert_idx, count in dict(heat).items()
                            }
                            for layer_idx, heat in dict(raw_decode_heat).items()
                        }
                        self.tandem_scheduler.initial_allocation(decode_heat)
                        print(f"Loaded decode heat for initial placement: {decode_heat_path}")
                    except Exception as exc:
                        print(f"Skipping decode heat initialization: {exc}")

    def reset_cache_telemetry(self) -> None:
        self.prefetched_unused_uids.clear()
        self.cache_telemetry = {
            "prefetches_issued": 0,
            "prefetch_used_hits": 0,
            "prefetch_on_time_hits": 0,
            "prefetch_full_on_time_hits": 0,
            "prefetch_chunk_on_time_hits": 0,
            "prefetch_late_stalls": 0,
            "prefetch_wasted_evictions": 0,
            "staging_slot_busy_skips": 0,
            "total_routed_experts": 0,
            "gpu_executed_experts": 0,
            "gpu_resident_hits": 0,
            "cpu_executed_experts": 0,
            "deferred_cpu_fallbacks": 0,
            "gpu_branch_ms_total": 0.0,
            "cpu_branch_ms_total": 0.0,
            "critical_path_ms_total": 0.0,
            "timeline_layer_calls": 0,
        }
        if getattr(self, "tandem_scheduler", None) is not None:
            self.tandem_scheduler.reset_telemetry()

    def record_decode_route_telemetry(
        self,
        layer_idx: int,
        unique_selected_experts,
        gpu_idxs,
        cpu_idxs,
    ) -> None:
        self.cache_telemetry["total_routed_experts"] += len(unique_selected_experts)
        self.cache_telemetry["gpu_executed_experts"] += len(gpu_idxs)
        self.cache_telemetry["cpu_executed_experts"] += len(cpu_idxs)
        for expert_idx in gpu_idxs:
            expert_uid = int(expert_idx) + int(layer_idx) * self.expert_num_per_layer
            if expert_uid in self.prefetched_unused_uids:
                self.prefetched_unused_uids.discard(expert_uid)
                self.cache_telemetry["prefetch_used_hits"] += 1
                locks = self.pending_expert_locks.get(expert_uid)
                if locks is None:
                    self.cache_telemetry["prefetch_on_time_hits"] += 1
                    self.cache_telemetry["prefetch_full_on_time_hits"] += 1
                else:
                    try:
                        all_done = all(lock.query() for lock in locks)
                        first_done = bool(locks[0].query())
                    except RuntimeError:
                        all_done = False
                        first_done = False
                    if all_done:
                        self.cache_telemetry["prefetch_on_time_hits"] += 1
                        self.cache_telemetry["prefetch_full_on_time_hits"] += 1
                    elif self.transfer_chunks > 1 and first_done:
                        self.cache_telemetry["prefetch_on_time_hits"] += 1
                        self.cache_telemetry["prefetch_chunk_on_time_hits"] += 1
                    else:
                        self.cache_telemetry["prefetch_late_stalls"] += 1
            else:
                self.cache_telemetry["gpu_resident_hits"] += 1

    def get_combined_telemetry(self) -> dict:
        unused_remaining = len(self.prefetched_unused_uids)
        wasted_total = int(self.cache_telemetry["prefetch_wasted_evictions"]) + unused_remaining
        slot_bytes = int(getattr(self, "expert_qweight_slot_bytes", 0))
        out = {
            **self.cache_telemetry,
            "prefetch_unused_remaining": unused_remaining,
            "prefetch_wasted_total": wasted_total,
            "expert_slot_bytes": slot_bytes,
            "prefetched_bytes_total": int(self.cache_telemetry["prefetches_issued"]) * slot_bytes,
            "wasted_bytes_total": wasted_total * slot_bytes,
        }
        if getattr(self, "tandem_scheduler", None) is not None:
            out["scheduler"] = self.tandem_scheduler.get_telemetry()
        return out

    def initialize_free_memory_slots(self):
        # each device has continuous indices, allocated according to the number of experts
        free_memory_slots = {}
        slots2layer = [-1] * sum(self.load_size)
        for device, layers in self.devices_usage.items():
            free_memory_slots[device] = {}
            current_index = 0
            for layer in layers:
                next_index = current_index + self.load_size[layer]
                free_memory_slots[device][layer] = list(range(current_index, next_index))
                slots2layer[current_index:next_index] = [layer] * self.load_size[layer]
                current_index = next_index
        return free_memory_slots, slots2layer

    def weight_to_storage(self, weight, dtype=torch.float16, device="cpu"):
        weight = weight.to(dtype)

        storage_size = weight.nbytes
        target_device = torch.device(device)
        storage = torch.UntypedStorage(storage_size, device=target_device)

        a_view = torch.as_tensor(
            storage,
            dtype=dtype,
            device=target_device,
        ).view(weight.shape)
        a_view.copy_(weight)
        assert a_view.data_ptr() == storage.data_ptr()
        return storage

    def storage_to_weight(self, storage, shape, dtype=torch.float16, device="cuda"):
        weight = torch.as_tensor(storage, dtype=dtype, device=device).view(shape)
        return weight

    def _prune_completed_prefetches(self):
        """Promote completed copies without synchronizing the host."""
        for expert_uid, locks in list(self.pending_expert_locks.items()):
            if expert_uid in self.active_expert_uids:
                continue
            try:
                completed = all(lock.query() for lock in locks)
            except RuntimeError:
                completed = False
            if not completed:
                continue
            self.pending_expert_locks.pop(expert_uid, None)
            layer_idx = expert_uid // self.expert_num_per_layer
            self.tandem_prefetch_pending[layer_idx].discard(expert_uid)

    def _reserve_pinned_staging_slot(self, device):
        for slot in self.pinned_staging_slots.get(device, []):
            if slot["busy"]:
                try:
                    slot["busy"] = not slot["ready"].query()
                except RuntimeError:
                    slot["busy"] = True
            if not slot["busy"]:
                slot["busy"] = True
                return slot
        return None

    @staticmethod
    def _release_pinned_staging_slot(slot):
        if slot is not None:
            slot["busy"] = False

    def begin_tandem_request(self) -> None:
        """Start a request with stable placement before enabling adaptation."""
        self._prune_completed_prefetches()
        self.tandem_layer_calls.clear()
        self.prefetch_context.clear()
        if self.tandem_scheduler is not None:
            self.tandem_scheduler.begin_request()

    def tandem_dynamic_active(self, layer_idx: int) -> bool:
        if self.tandem_scheduler is None:
            return False
        first_layer = getattr(self.tandem_scheduler, "first_moe_layer", 0)
        prospective_step = self.tandem_scheduler.decode_step
        if layer_idx == first_layer:
            prospective_step += 1
        return prospective_step > self.tandem_dynamic_start_tokens

    def is_expert_available(self, expert_uid: int, prune: bool = True) -> bool:
        if prune:
            self._prune_completed_prefetches()
        layer_idx = expert_uid // self.expert_num_per_layer
        device = self.layer2device[layer_idx]
        return expert_uid in self.loaded_experts_idx[device][layer_idx]

    def mark_expert_used(self, expert_uid: int):
        """Protect a cache slot until kernels using its weights have completed."""
        layer_idx = expert_uid // self.expert_num_per_layer
        device = self.layer2device[layer_idx]
        memory_slot = self.loaded_experts_idx[device][layer_idx].get(expert_uid)
        if memory_slot is None:
            return
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(device))
        self.slot_last_use_events[device][memory_slot] = event
        self.active_expert_uids.discard(expert_uid)
        self.pending_expert_locks.pop(expert_uid, None)
        self.tandem_prefetch_pending[layer_idx].discard(expert_uid)

    def load_expert_weights(
        self,
        expert_uid,
        init=False,
        non_blocking=True,
        loading_lock=None,
        stream=None,
        prefill=False,
        use_pinned_staging=False,
        staging_slot=None,
    ):
        layer_idx = expert_uid // self.expert_num_per_layer
        initial_layer_idx = layer_idx
        device = self.layer2device[layer_idx]
        if loading_lock is None:
            loading_lock = [torch.cuda.Event() for _ in range(3)]
        self._prune_completed_prefetches()
        if expert_uid in self.loaded_experts_idx[device][initial_layer_idx]:
            return True
        if self.gate_storage[expert_uid] is None:
            return False
        if use_pinned_staging and staging_slot is None:
            staging_slot = self._reserve_pinned_staging_slot(device)
            if staging_slot is None:
                return False

        if not self.free_memory_slots[device][layer_idx]:
            if use_pinned_staging:
                self._release_pinned_staging_slot(staging_slot)
                return False
            if prefill:
                for i, slot in enumerate(self.buffer_slots):
                    if slot == -1:
                        self.buffer_slots[i] = expert_uid
                        with torch.cuda.stream(self.copy_stream):
                            self.buffer_gate_memory[device][i].copy_(
                                self.gate_storage[expert_uid],
                                non_blocking=non_blocking,
                            )
                            loading_lock[0].record()
                            self.buffer_up_memory[device][i].copy_(
                                self.up_storage[expert_uid],
                                non_blocking=non_blocking,
                            )
                            loading_lock[1].record()
                            self.buffer_down_memory[device][i].copy_(
                                self.down_storage[expert_uid],
                                non_blocking=non_blocking,
                            )
                            loading_lock[2].record()
                        return True
            if init:
                return False
            # Use MRS
            if not self.free_memory_slots[device][layer_idx]:
                evictable_experts = {
                    uid: slot
                    for uid, slot in self.loaded_experts_idx[device][layer_idx].items()
                    if uid not in self.pending_expert_locks and uid not in self.active_expert_uids
                }
                if not evictable_experts:
                    return False
                if self.score_aware_cache is not None:
                    offload_expert = self.score_aware_cache.get_expert_to_unload(evictable_experts)
                else:
                    offload_expert = next(iter(evictable_experts))
                layer_idx = self.unload_expert_weights(
                    offload_expert,
                    device,
                    layer_idx,
                )
                if layer_idx is None:
                    return False

        memory_slot = self.free_memory_slots[device][layer_idx].pop(0)
        # CUDA Stream
        if stream is None:
            stream = self.copy_streams.get(device, self.copy_stream)
        copy_sources = (
            self.gate_storage[expert_uid],
            self.up_storage[expert_uid],
            self.down_storage[expert_uid],
        )
        if use_pinned_staging:
            staging_targets = (
                staging_slot["gate"],
                staging_slot["up"],
                staging_slot["down"],
            )
            try:
                for target, source in zip(staging_targets, copy_sources):
                    target.copy_(source)
            except Exception:
                self.free_memory_slots[device][layer_idx].insert(0, memory_slot)
                self._release_pinned_staging_slot(staging_slot)
                return False
            copy_sources = (
                staging_slot["gate"],
                staging_slot["up"],
                staging_slot["down"],
            )
        with torch.cuda.stream(stream):
            previous_use = self.slot_last_use_events[device].get(memory_slot)
            if previous_use is not None:
                previous_use.wait()
            self.copy_storage_chunked(self.gate_memory[device][memory_slot], copy_sources[0], non_blocking)
            loading_lock[0].record()
            self.copy_storage_chunked(self.up_memory[device][memory_slot], copy_sources[1], non_blocking)
            loading_lock[1].record()
            self.copy_storage_chunked(self.down_memory[device][memory_slot], copy_sources[2], non_blocking)
            loading_lock[2].record()
            if staging_slot is not None:
                staging_slot["ready"].record()

        self.loaded_experts_idx[device][initial_layer_idx][expert_uid] = memory_slot
        self.pending_expert_locks[expert_uid] = loading_lock
        return True

    def copy_storage_chunked(self, dst, src, non_blocking=True):
        if self.transfer_chunks <= 1:
            dst.copy_(src, non_blocking=non_blocking)
            return
        try:
            total = len(src)
            if getattr(self.config, "tandem_allow_fine_chunks", False):
                effective_chunks = max(1, int(self.transfer_chunks))
            else:
                size_limited_chunks = max(1, total // self.min_transfer_chunk_bytes)
                effective_chunks = max(1, min(self.transfer_chunks, size_limited_chunks))
            if effective_chunks <= 1:
                dst.copy_(src, non_blocking=non_blocking)
                return
            chunk = max(1, (total + effective_chunks - 1) // effective_chunks)
            fine_events = getattr(self.config, "tandem_allow_fine_chunks", False)
            for start in range(0, total, chunk):
                end = min(total, start + chunk)
                dst[start:end].copy_(src[start:end], non_blocking=non_blocking)
                if fine_events and effective_chunks > 3:
                    ev = torch.cuda.Event()
                    ev.record()
        except Exception:
            dst.copy_(src, non_blocking=non_blocking)

    def reset_offload(self):
        self._prune_completed_prefetches()
        for device, layers in self.loaded_experts_idx.items():
            for layer, experts in layers.items():
                experts_copy = list(experts.keys())
                for expert in experts_copy:
                    self.unload_expert_weights(expert, device, layer)

    def unload_expert_weights(self, expert_uid, device=None, layer_idx=None):
        if device is None:
            layer_idx = expert_uid // self.expert_num_per_layer
            device = self.layer2device[layer_idx]
        if expert_uid not in self.loaded_experts_idx[device][layer_idx]:
            return
        if expert_uid in self.pending_expert_locks or expert_uid in self.active_expert_uids:
            return
        memory_slot = self.loaded_experts_idx[device][layer_idx][expert_uid]
        if expert_uid in self.prefetched_unused_uids:
            self.prefetched_unused_uids.discard(expert_uid)
            self.cache_telemetry["prefetch_wasted_evictions"] += 1
        self.free_memory_slots[device][self.slots2layer[memory_slot]].append(memory_slot)
        self.loaded_experts_idx[device][layer_idx].pop(expert_uid)
        expert_module = self.expert_modules.get(layer_idx)
        if expert_module is not None and hasattr(expert_module, "_invalidate_static_runner"):
            expert_module._invalidate_static_runner(int(expert_uid % self.expert_num_per_layer))
        return self.slots2layer[memory_slot]

    def get_expert_place(self, expert_idxs, layer_idx):
        self._prune_completed_prefetches()
        load_ids = []
        unload_ids = []
        load_indices = []
        unload_indices = []
        device = self.layer2device[layer_idx]
        loaded_experts = self.loaded_experts_idx[device][layer_idx].keys()
        for idx, expert_idx in enumerate(expert_idxs):
            expert_uid = expert_idx + layer_idx * self.expert_num_per_layer
            if expert_uid in loaded_experts:
                load_ids.append(expert_idx)
                load_indices.append(idx)
            else:
                unload_ids.append(expert_idx)
                unload_indices.append(idx)
        return load_ids, unload_ids, load_indices + unload_indices

    def get_experts_weights(self, expert_idxs, layer_idx, loading_lock, prefill=False):
        self._prune_completed_prefetches()
        experts = {}
        load_idxs = []
        unload_idxs = []
        device = self.layer2device[layer_idx]
        loaded_experts_keys = self.loaded_experts_idx[device][layer_idx].keys()
        for expert_idx in expert_idxs:
            expert_uid = expert_idx + layer_idx * self.expert_num_per_layer
            if expert_uid in loaded_experts_keys:
                load_idxs.append(expert_idx)
                self.fetch_hits += 1
            else:
                unload_idxs.append(expert_idx)
                self.fetch_misses += 1
            if layer_idx in self.fetchs.keys():
                if expert_uid in self.fetchs[layer_idx]:
                    self.hits += 1
                else:
                    self.misses += 1
        if layer_idx in self.fetchs.keys():
            self.fetchs[layer_idx] = []

        sorted_idxs = load_idxs + unload_idxs
        for expert_idx in sorted_idxs:
            experts[expert_idx] = self.get_expert_weights(
                expert_idx + layer_idx * self.expert_num_per_layer,
                loading_lock=loading_lock[expert_idx],
                prefill=prefill,
            )
        return experts, sorted_idxs

    def get_static_experts_weights(self, expert_idxs, layer_idx):
        device = self.layer2device[layer_idx]
        loaded_experts = self.loaded_experts_idx[device][layer_idx]
        experts = {}
        sorted_idxs = []
        for expert_idx in expert_idxs:
            expert_idx = int(expert_idx)
            expert_uid = expert_idx + layer_idx * self.expert_num_per_layer
            memory_slot = loaded_experts.get(expert_uid)
            if memory_slot is None:
                raise RuntimeError(
                    f"Static GPU expert {expert_uid} is not materialized"
                )
            experts[expert_idx] = (
                self.gate_views[device][memory_slot],
                self.up_views[device][memory_slot],
                self.down_views[device][memory_slot],
            )
            sorted_idxs.append(expert_idx)
        return experts, sorted_idxs

    def prefetch_expert(self, layer_idx):
        if self.prefetch_size <= 0 or self.score_aware_cache is None:
            return
        if layer_idx + 1 < len(self.load_size):
            next_layer = layer_idx + 1
        else:
            return
        experts = self.score_aware_cache.get_experts_to_prefetch(next_layer, self.prefetch_size)
        for idx, expert_idx in enumerate(experts):
            device = self.layer2device[next_layer]
            # item() keeps the expert identifier compatible with dictionary keys.
            expert_uid = expert_idx.item() + next_layer * self.expert_num_per_layer
            self.fetchs[next_layer] = self.loaded_experts_idx[device][next_layer].keys()
            if not expert_uid in self.loaded_experts_idx[device][next_layer].keys():
                expert_module = self.expert_modules.get(next_layer)
                loading_lock = (
                    expert_module.loading_lock[int(expert_idx)]
                    if expert_module is not None
                    else self.prefetch_lock[idx]
                )
                self.load_expert_weights(
                    expert_uid,
                    non_blocking=True,
                    loading_lock=loading_lock,
                    stream=self.prefetch_streams.get(device, self.prefetch_stream),
                )

    def prefetch_tandem_experts(self, prefetches):
        if not prefetches:
            return []
        self._prune_completed_prefetches()
        issued = 0
        seen = set()
        accepted = []
        for item in prefetches:
            if issued >= len(self.prefetch_lock):
                break
            if len(item) >= 3:
                expert_idx, target_device, target_layer_idx = item[:3]
            else:
                expert_idx, target_device = item
                target_layer_idx = None
            if target_device != 'gpu' or target_layer_idx is None or target_layer_idx >= len(self.load_size):
                continue
            victim_idx = item[4] if len(item) >= 5 else None
            if victim_idx is not None:
                victim_idx = int(victim_idx)
            device = self.layer2device[target_layer_idx]
            expert_uid = int(expert_idx) + target_layer_idx * self.expert_num_per_layer
            victim_uid = (
                victim_idx + target_layer_idx * self.expert_num_per_layer
                if victim_idx is not None
                else None
            )
            key = (target_layer_idx, expert_uid)
            if key in seen:
                continue
            seen.add(key)
            loaded_experts = self.loaded_experts_idx[device][target_layer_idx]
            self.fetchs[target_layer_idx] = loaded_experts.keys()
            if expert_uid in loaded_experts:
                if victim_uid is not None and victim_uid in loaded_experts:
                    self.unload_expert_weights(
                        victim_uid,
                        device=device,
                        layer_idx=target_layer_idx,
                    )
                    if victim_uid in loaded_experts:
                        continue
                accepted.append(item)
                continue
            pending = self.tandem_prefetch_pending[target_layer_idx]
            if expert_uid in pending:
                accepted.append(item)
                continue
            if self.gate_storage[expert_uid] is None:
                if not self.tandem_prefetch_materialize:
                    continue
                expert_module = self.expert_modules.get(target_layer_idx)
                if expert_module is None:
                    continue
                expert_module.materialize_expert(int(expert_idx))
                if expert_uid in loaded_experts:
                    accepted.append(item)
                    continue
            expert_module = self.expert_modules.get(target_layer_idx)
            if expert_module is None:
                continue
            staging_slot = self._reserve_pinned_staging_slot(device)
            if staging_slot is None:
                self.cache_telemetry["staging_slot_busy_skips"] += 1
                continue
            evicted_victim = False
            if victim_uid is not None and victim_uid in loaded_experts:
                self.unload_expert_weights(
                    victim_uid,
                    device=device,
                    layer_idx=target_layer_idx,
                )
                evicted_victim = victim_uid not in loaded_experts
                if not evicted_victim:
                    self._release_pinned_staging_slot(staging_slot)
                    continue
            copied = self.load_expert_weights(
                expert_uid,
                non_blocking=True,
                loading_lock=expert_module.loading_lock[int(expert_idx)],
                stream=self.prefetch_streams.get(device, self.prefetch_stream),
                use_pinned_staging=True,
                staging_slot=staging_slot,
            )
            if not copied:
                self._release_pinned_staging_slot(staging_slot)
            if not copied and evicted_victim:
                victim_module = self.expert_modules.get(target_layer_idx)
                victim_lock = (
                    victim_module.loading_lock[victim_idx]
                    if victim_module is not None
                    else None
                )
                self.load_expert_weights(
                    victim_uid,
                    init=True,
                    loading_lock=victim_lock,
                    stream=self.prefetch_streams.get(device, self.prefetch_stream),
                )
            if copied:
                self.cache_telemetry["prefetches_issued"] += 1
                self.prefetched_unused_uids.add(expert_uid)
                pending.add(expert_uid)
                accepted.append(item)
                issued += 1
        return accepted

    def export_marlin_route_heat(self, output_path):
        if not self.marlin_route_hits:
            print(f"Skipping decode heat export because no routes were recorded: {output_path}")
            return
        normalized = {
            str(layer_idx): {
                str(expert_idx): int(count)
                for expert_idx, count in sorted(heat.items())
                if int(count) > 0
            }
            for layer_idx, heat in sorted(self.marlin_route_heat.items())
        }
        output_path = os.path.abspath(output_path)
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        temporary_path = output_path + ".tmp"
        with open(temporary_path, "w", encoding="utf-8") as f:
            json.dump(normalized, f, ensure_ascii=False, indent=2, sort_keys=True)
        os.replace(temporary_path, output_path)
        rank_normalized = {
            str(layer_idx): {
                str(rank): {
                    str(expert_idx): int(count)
                    for expert_idx, count in sorted(rank_heat.items())
                    if int(count) > 0
                }
                for rank, rank_heat in sorted(layer_heat.items())
            }
            for layer_idx, layer_heat in sorted(self.marlin_route_rank_heat.items())
        }
        output_root, output_ext = os.path.splitext(output_path)
        rank_output_path = f"{output_root}.rank{output_ext or '.json'}"
        rank_temporary_path = rank_output_path + ".tmp"
        with open(rank_temporary_path, "w", encoding="utf-8") as f:
            json.dump(rank_normalized, f, ensure_ascii=False, indent=2, sort_keys=True)
        os.replace(rank_temporary_path, rank_output_path)
        print(
            "Decode heat exported: "
            f"path={output_path} layers={len(normalized)} "
            f"total_hits={sum(sum(heat.values()) for heat in normalized.values())} "
            f"rank_path={rank_output_path}"
        )

    def apply_prefill_heat_initial_allocation(self, heat_history):
        if self.tandem_scheduler is None or self.tandem_prefill_heat_applied:
            return
        normalized = {}
        for layer_idx, heat in heat_history.items():
            layer = int(layer_idx)
            normalized[layer] = {}
            if hasattr(heat, "tolist"):
                values = heat.tolist()
                for expert_idx, count in enumerate(values):
                    count = int(count)
                    if count > 0:
                        normalized[layer][expert_idx] = count
            else:
                for expert_idx, count in dict(heat).items():
                    count = int(count)
                    if count > 0:
                        normalized[layer][int(expert_idx)] = count
        if not normalized:
            return
        self.tandem_scheduler.initial_allocation(normalized)
        self.tandem_prefill_heat_applied = True

    def materialize_prefill_heat_allocations(self):
        """Apply prefill routing heat once, immediately before the first decode."""
        if self.tandem_prefill_materialized:
            return
        if not self.expert_modules:
            return
        if not self.tandem_prefill_heat_applied:
            self.apply_prefill_heat_initial_allocation(
                getattr(self.config, "tandem_prefill_heat_history", None)
            )
        if not self.tandem_prefill_heat_applied:
            return
        self.materialize_current_gpu_allocations()
        self.tandem_prefill_materialized = True

    def materialize_current_gpu_allocations(self):
        if self.tandem_scheduler is None:
            return
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.active_expert_uids.clear()
        self._prune_completed_prefetches()
        for layer_idx in sorted(self.expert_modules):
            device = self.layer2device[layer_idx]
            desired_uids = {
                layer_idx * self.expert_num_per_layer + expert_idx
                for expert_idx in range(self.expert_num_per_layer)
                if self.tandem_scheduler.get_allocation(layer_idx, expert_idx) == "gpu"
            }
            loaded_uids = list(self.loaded_experts_idx[device][layer_idx].keys())
            for expert_uid in loaded_uids:
                if expert_uid not in desired_uids:
                    self.pending_expert_locks.pop(expert_uid, None)
                    self.unload_expert_weights(expert_uid, device=device, layer_idx=layer_idx)
        for layer_idx, expert_module in sorted(self.expert_modules.items()):
            for expert_idx in range(self.expert_num_per_layer):
                if self.tandem_scheduler.get_allocation(layer_idx, expert_idx) == "gpu":
                    expert_module.ensure_expert_resident(int(expert_idx))
                else:
                    expert_module._refresh_static_runner(int(expert_idx))

    def build_marlin_packed_store(
        self,
        layers=None,
        experts=None,
        allocated_only=False,
    ):
        selected_layers = (
            sorted(self.expert_modules)
            if layers is None
            else sorted(set(int(layer_idx) for layer_idx in layers))
        )
        selected_experts = (
            list(range(self.expert_num_per_layer))
            if experts is None
            else sorted(set(int(expert_idx) for expert_idx in experts))
        )
        built = 0
        skipped = 0
        start = time.perf_counter()
        for layer_idx in selected_layers:
            expert_module = self.expert_modules.get(layer_idx)
            if expert_module is None or expert_module.packed_store is None:
                continue
            layer_experts = selected_experts
            if allocated_only:
                if self.tandem_scheduler is None:
                    raise RuntimeError("allocated_only requires the TandemMoE scheduler")
                layer_experts = sorted(
                    self.tandem_scheduler.layer_allocations[layer_idx]["gpu"]
                )
            for expert_idx in layer_experts:
                if expert_module.packed_store.has_expert(layer_idx, expert_idx):
                    skipped += 1
                    continue
                expert_module.materialize_expert(expert_idx)
                built += 1
                print(
                    "Marlin packed store build: "
                    f"layer={layer_idx} expert={expert_idx} "
                    f"built={built} skipped={skipped}"
                )
        store = next(
            (
                module.packed_store
                for module in self.expert_modules.values()
                if module.packed_store is not None
            ),
            None,
        )
        print(
            "Marlin packed store build complete: "
            f"built={built} skipped={skipped} "
            f"total={store.expert_count() if store else 0} "
            f"elapsed_s={time.perf_counter() - start:.3f}"
        )

    def wait_prefetch(self):
        # Kept for compatibility with older callers. Waiting is now attached only
        # to the expert that is actually consumed by the current MoE forward.
        self._prune_completed_prefetches()

    def get_expert_weights(self, expert_uid, loading_lock=None, prefill=False):
        layer = expert_uid // self.expert_num_per_layer
        device = self.layer2device[layer]
        if expert_uid in self.loaded_experts_idx[device][layer].keys():
            self.loaded_experts_idx[device][layer][expert_uid] = self.loaded_experts_idx[device][layer].pop(expert_uid)
            memory_slot = self.loaded_experts_idx[device][layer][expert_uid]
            self.active_expert_uids.add(expert_uid)
            expert = (
                self.gate_views[device][memory_slot],
                self.up_views[device][memory_slot],
                self.down_views[device][memory_slot],
            )
            return expert
        if expert_uid in self.buffer_slots:
            memory_slot = self.buffer_slots.index(expert_uid)
            expert = (
                self.buffer_gate_views[device][memory_slot],
                self.buffer_up_views[device][memory_slot],
                self.buffer_down_views[device][memory_slot],
            )
            return expert
        if not self.load_expert_weights(
            expert_uid,
            non_blocking=True,
            loading_lock=loading_lock,
            prefill=prefill,
        ):
            raise RuntimeError(f"No safe GPU cache slot available for expert {expert_uid}")
        return self.get_expert_weights(expert_uid, loading_lock=loading_lock)

    def reset_buffer(self, layer_idx):
        if getattr(self.config, "tandem_static_placement", False):
            return
        for i in range(len(self.buffer_slots)):
            self.buffer_slots[i] = -1
        if layer_idx < len(self.load_size) - 2:
            layer_idx += 1
            if self.tandem_scheduler is not None:
                prefetch_experts = [
                    i for i in range(self.expert_num_per_layer)
                    if self.tandem_scheduler.get_allocation(layer_idx + 1, i) == 'gpu'
                ]
            else:
                prefetch_experts = range(self.expert_num_per_layer)
            for i in prefetch_experts:
                expert_uid = i + (layer_idx + 1) * self.expert_num_per_layer
                if self.gate_storage[expert_uid] is None:
                    continue
                self.load_expert_weights(
                    expert_uid,
                    prefill=True,
                    loading_lock=self.prefetch_lock[i],
                )

    def load_weights_to_storage(self, gate, up, down, expert_uid, dtype):
        gate = self.weight_to_storage(gate, dtype, torch.device("cpu"))
        up = self.weight_to_storage(up, dtype, torch.device("cpu"))
        down = self.weight_to_storage(down, dtype, torch.device("cpu"))
        if self.gate_storage[expert_uid] is None:
            self.gate_storage[expert_uid] = gate
            self.up_storage[expert_uid] = up
            self.down_storage[expert_uid] = down
        else:
            self.gate_storage[expert_uid].copy_(gate)
            self.up_storage[expert_uid].copy_(up)
            self.down_storage[expert_uid].copy_(down)

        layer_idx = expert_uid // self.expert_num_per_layer
        expert_idx = expert_uid % self.expert_num_per_layer
        if self.tandem_scheduler is not None and self.tandem_scheduler.get_allocation(layer_idx, expert_idx) != 'gpu':
            return

        expert_module = self.expert_modules.get(layer_idx)
        loading_lock = (
            expert_module.loading_lock[expert_idx]
            if expert_module is not None
            else [torch.cuda.Event() for _ in range(3)]
        )
        self.load_expert_weights(expert_uid, init=True, loading_lock=loading_lock)

    def calc_experts(self, load_idxs, unload_idxs, org_indexes, generate, id_counts, layer_idx=0):
        all_idxs = load_idxs + unload_idxs
        batched_decode = bool(getattr(self.config, "tandem_batched_decode_active", False))
        if not generate and not batched_decode:
            if self.use_tandem_scheduler and self.tandem_scheduler is not None:
                return all_idxs, [], org_indexes
            return [], all_idxs, org_indexes
        else:
            # Use the TandemMoE scheduler when enabled.
            if self.use_tandem_scheduler and self.tandem_scheduler is not None:
                return self.tandem_calc_experts(load_idxs, unload_idxs, org_indexes, id_counts, layer_idx)
            else:
                return self.HSS(load_idxs, unload_idxs, id_counts)
    
    def tandem_calc_experts(self, load_idxs, unload_idxs, org_indexes, id_counts, layer_idx,
                             next_layer_idx=None, hidden_states=None, next_layer_gate=None,
                             executed_experts=None, enable_prefetch=True,
                             layers=None, max_prefetch_layers=3):
        """
        Compute expert placement and optional cross-layer prefetches.
        
        Args:
            load_idxs: Experts already present in the cache.
            unload_idxs: Experts not currently present in the cache.
            org_indexes: Original routing order.
            id_counts: Per-expert token counts.
            layer_idx: Current layer index.
            next_layer_idx: Optional next-layer index for compatibility.
            hidden_states: Current hidden states for prediction.
            next_layer_gate: Optional next-layer router.
            executed_experts: Experts already executed in the current layer.
            enable_prefetch: Whether cross-layer prefetch is enabled.
            layers: Registered future layer routers.
            max_prefetch_layers: Maximum prediction lookahead.
        """
        # Convert token counts to the scheduler's sparse dictionary format.
        token_counts = {idx: int(id_counts[idx]) for idx in load_idxs + unload_idxs if idx < len(id_counts)}
        context = self.prefetch_context.pop(layer_idx, {})
        if hidden_states is None:
            hidden_states = context.get("hidden_states")
        if next_layer_idx is None:
            next_layer_idx = context.get("next_layer_idx")
        if next_layer_gate is None:
            next_layer_gate = context.get("next_layer_gate")
        if layers is None:
            layers = context.get("layers")
        max_prefetch_layers = int(context.get("max_prefetch_layers", max_prefetch_layers))
        
        self.tandem_layer_calls[layer_idx] += 1
        should_rebalance = self.tandem_layer_calls[layer_idx] % self.tandem_decision_interval == 0
        if should_rebalance:
            # Run a full scheduling decision at the configured interval.
            migrations, prefetches = self.tandem_scheduler.dynamic_rebalance(
                layer_idx, token_counts,
                next_layer_idx=next_layer_idx,
                hidden_states=hidden_states,
                next_layer_gate=next_layer_gate,
                executed_experts=executed_experts,
                enable_prefetch=enable_prefetch,
                layers=layers,
                max_prefetch_layers=max_prefetch_layers
            )
        else:
            migrations, prefetches = [], []
            self.tandem_scheduler.update_layer_heat(layer_idx, token_counts)
        use_deadline_prediction = (
            self.tandem_scheduler is not None
            and getattr(self.tandem_scheduler, 'prediction_policy', 'deadline') == 'deadline'
        )
        if enable_prefetch and not prefetches and not use_deadline_prediction and layer_idx + 1 < len(self.load_size):
            # Fallback when the caller cannot provide the next layer gate: reuse the
            # current hot experts as next-layer demand candidates and let the scheduler
            # allocation decide whether they should be resident on GPU.
            next_layer_idx = layer_idx + 1
            active = sorted(token_counts, key=token_counts.get, reverse=True)
            for expert_idx in active[: self.prefetch_size or len(active)]:
                if self.tandem_scheduler.get_allocation(next_layer_idx, expert_idx) == 'gpu':
                    prefetches.append((expert_idx, 'gpu', next_layer_idx))
        accepted_prefetches = self.prefetch_tandem_experts(prefetches)
        self.tandem_scheduler.commit_prefetches(accepted_prefetches)
        
        # Split active experts according to the current placement.
        cpu_idxs = []
        gpu_idxs = []
        cpu_indexes = []
        gpu_indexes = []
        
        for idx, expert_idx in enumerate(load_idxs + unload_idxs):
            device = self.tandem_scheduler.get_allocation(layer_idx, expert_idx)
            if device == 'gpu':
                gpu_idxs.append(expert_idx)
                gpu_indexes.append(idx)
            else:
                cpu_idxs.append(expert_idx)
        return cpu_idxs, gpu_idxs, cpu_indexes + gpu_indexes

    # HybridSchedulingStrategy
    def HSS(self, load_experts, unload_experts, id_counts):
        gpu_total_time = 0
        cpu_total_time = 0
        move_total_time = 0
        gpu_queue = []
        cpu_queue = []
        original_gpu_queue = []
        original_cpu_queue = []

        # sort load_experts by token_num
        load_experts_sorted = sorted(load_experts, key=lambda idx: id_counts[idx], reverse=True)
        # sort unload_experts by token_num
        unload_experts_sorted = sorted(unload_experts, key=lambda idx: id_counts[idx], reverse=True)
        sorted_experts = load_experts_sorted + unload_experts_sorted

        while sorted_experts:
            first_idx = sorted_experts[0]
            last_idx = sorted_experts[-1]
            is_move = first_idx in unload_experts
            gpu_time, intercept = self.model_gpu_time(id_counts[first_idx])
            if len(gpu_queue) == 0:
                gpu_time += intercept
            cpu_time, intercept = self.model_cpu_time(id_counts[last_idx])
            if len(cpu_queue) == 0:
                cpu_time += intercept
            if is_move:
                move_time = self.model_move_time()
                if move_total_time + move_time > gpu_total_time:
                    gpu_time += move_total_time + move_time - gpu_total_time
            if gpu_total_time + gpu_time <= cpu_total_time + cpu_time:
                if is_move:
                    move_total_time += move_time
                gpu_total_time += gpu_time
                gpu_queue.append(first_idx)
                original_gpu_queue.append(
                    load_experts.index(first_idx) if first_idx in load_experts else unload_experts.index(first_idx)
                )
                sorted_experts.pop(0)
            else:
                cpu_total_time += cpu_time
                cpu_queue.append(last_idx)
                original_cpu_queue.append(
                    load_experts.index(last_idx) if last_idx in load_experts else unload_experts.index(last_idx)
                )
                sorted_experts.pop(-1)

        return cpu_queue, gpu_queue, original_cpu_queue + original_gpu_queue

    def model_cpu_time(self, token_num):
        return float(token_num), 0.79

    def model_gpu_time(self, token_num):
        return 0.5, 0.0

    def model_move_time(self):
        return 0.418

EXPERTS_MAP = {
    "KExpertsCPU": KExpertsCPU,
    "KExpertsTorch": KExpertsTorch,
    "KExpertsMarlin": KExpertsMarlin,
}

#finish
class KTransformersExperts(BaseInjectedModule, KExpertsBase):
    def __init__(
        self,
        key: str,
        gguf_loader: GGUFLoader,
        config: PretrainedConfig,
        orig_module: nn.Module,
    #  device: str = "cuda",
        prefill_device: str = "cuda",
        prefill_op: str | None = "KExpertsTorch",
        generate_device: str = "cpu",
        generate_op: str | None = "KExpertsCPU",
        **kwargs
    ):
        BaseInjectedModule.__init__(self, key, gguf_loader, config, orig_module, prefill_device, generate_device, **kwargs)
        KExpertsBase.__init__(self, key, gguf_loader, config, orig_module, generate_device, **kwargs)
        if generate_op is not None:
            self.generate_experts = EXPERTS_MAP[generate_op](key, gguf_loader, config, len(orig_module), device=generate_device, **kwargs)
        else:
            self.generate_experts = None
        if prefill_op is not None:
            self.prefill_experts = EXPERTS_MAP[prefill_op](key, gguf_loader, config, len(orig_module), device=prefill_device, **kwargs)
        else:
            self.prefill_experts = None
        self.gpu_mlp_type = prefill_op
        self.cpu_mlp_type = generate_op
        self.mode = InferenceState.UNLOAD

    def load(self, w: dict = None,  mode: InferenceState = None, warmup: bool = True):
        # TODO support w as input
        if not mode: mode = InferenceState.GENERATE
        if mode == InferenceState.GENERATE:
            self.prefill_experts.unload()
            self.generate_experts.load(w, warmup=warmup)
            self.device = self.generate_experts.device
            self.mode = mode
        elif mode == InferenceState.PREFILL:
            self.generate_experts.unload()
            self.prefill_experts.load(w, warmup=warmup)
            self.device = self.prefill_experts.device
            self.mode = mode
        elif mode == InferenceState.UNLOAD:
            self.unload()
            self.mode = mode
            self.device = self.generate_experts.device
        else:
            raise ValueError("mode must be either InferenceState.GENERATE, InferenceState.PREFILL or InferenceState.UNLOAD")

    def unload(self):
        if self.generate_experts is not None:
            self.generate_experts.unload()
        if self.prefill_experts is not None:
            self.prefill_experts.unload()
        self.device = self.generate_experts.device

    def forward(self, input_tensor, expert_ids, weights, shared_experts=None):
        if self.mode == InferenceState.GENERATE:
            assert self.generate_experts is not None, "generate_experts is None"
            return self.generate_experts.forward(input_tensor, expert_ids, weights, shared_experts)
        elif self.mode == InferenceState.PREFILL:
            assert self.prefill_experts is not None, "prefill_experts is None"
            return self.prefill_experts.forward(input_tensor, expert_ids, weights, shared_experts)
        else:
            raise ValueError("load or set_inference_mode before forward")

    def set_inference_mode(self, mode: InferenceState):
        if mode == InferenceState.GENERATE:
            self.load(mode=InferenceState.GENERATE, warmup=False)
        elif mode == InferenceState.PREFILL:
            self.load(mode=InferenceState.PREFILL, warmup=False)
        elif mode == InferenceState.UNLOAD:
            self.unload()
        else:
            raise ValueError("mode must be either InferenceState.GENERATE, InferenceState.PREFILL or InferenceState.UNLOAD")


from ktransformers.models.modeling_deepseek import DeepseekV2MoE
from ktransformers.models.modeling_deepseek_v3 import DeepseekV3MoE
from ktransformers.models.modeling_qwen2_moe import Qwen2MoeSparseMoeBlock
from ktransformers.models.modeling_mixtral import MixtralSparseMoeBlock


class KQwen2MoeSparseMoeBlock(BaseInjectedModule, Qwen2MoeSparseMoeBlock):
    def _set_tandem_prefetch_context(self, hidden_states):
        _register_and_set_tandem_prefetch_context(self, hidden_states)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """ """
        orig_shape = hidden_states.shape
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        if getattr(self.config, "use_tandem_scheduler", False):
            self._set_tandem_prefetch_context(hidden_states)
        hidden_states = hidden_states.view(-1, hidden_dim)
        # router_logits: (batch * sequence_length, n_experts)
        router_logits = self.gate(hidden_states)

        routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float)
        routing_weights, selected_experts = torch.topk(routing_weights, self.top_k, dim=-1)
        _record_tandem_prefill_heat(self, selected_experts, sequence_length)
        if self.norm_topk_prob:
            routing_weights /= routing_weights.sum(dim=-1, keepdim=True)
        # we cast back to the input dtype
        routing_weights = routing_weights.to(hidden_states.dtype)
        use_tandem_scheduler = getattr(self.config, "use_tandem_scheduler", False)
        tandem_execution_mode = getattr(self.config, "tandem_execution_mode", "auto")
        if (
            sequence_length == 1
            and hasattr(self.experts.generate_experts, "submit_for_one_decode")
            and not (use_tandem_scheduler and tandem_execution_mode == "gpu")
        ):
            self.experts.generate_experts.submit_for_one_decode(hidden_states[0], selected_experts[0], routing_weights[0])
            shared_expert_output = self.shared_expert(hidden_states)
            shared_expert_output = F.sigmoid(self.shared_expert_gate(hidden_states)) * shared_expert_output
            y = self.experts.generate_experts.sync_for_one_decode().unsqueeze(0)
            y += shared_expert_output
            y.resize_(*orig_shape)
            return y, router_logits
        
        hidden_states_expert = hidden_states.to(self.experts.device)  if isinstance(self.experts, KExpertsBase) else hidden_states_expert.cpu()
        selected_experts_expert = selected_experts.to(self.experts.device) if isinstance(self.experts, KExpertsBase) else selected_experts_expert.cpu()
        routing_weights_expert = routing_weights.to(self.experts.device) if isinstance(self.experts, KExpertsBase) else routing_weights_expert.cpu()

        shared_expert_output = self.shared_expert(hidden_states)
        shared_expert_output = (
            F.sigmoid(self.shared_expert_gate(hidden_states)) * shared_expert_output
        )

        if isinstance(self.experts, KExpertsBase):
            y = (
                self.moe_kexperts(
                    hidden_states_expert, selected_experts_expert, routing_weights_expert
                )
                .view(*orig_shape)
                .to(device=hidden_states.device)
            )
        elif hidden_states_expert.size(0) > 10:
            y = self.moe_infer(
                hidden_states_expert, selected_experts_expert, routing_weights_expert, orig_shape
            ).to(device=hidden_states.device)
        else:
            y = self.moe_infer_simple(
                hidden_states_expert, selected_experts_expert, routing_weights_expert
            ).to(device=hidden_states.device)
        y += shared_expert_output
        y.resize_(*orig_shape)
        return y, router_logits
    
    @torch.no_grad()
    def moe_kexperts(self, x: torch.Tensor, topk_ids: torch.Tensor, topk_weight: torch.Tensor) -> torch.Tensor:
        # Mixtral normally does not use shared experts.
        outs = self.experts(x, topk_ids, topk_weight, shared_experts=None)
        return outs

    @torch.no_grad()
    # TODO may bugs here
    def moe_infer_simple(self, hidden_states_cpu: torch.Tensor, selected_experts_cpu: torch.Tensor, routing_weights_cpu: torch.Tensor) -> torch.Tensor:
        '''
        hidden_states_cpu: [num_tokens, hidden_size]
        topk_ids, topk_weight: [num_tokens, num_selected_experts]
        '''
        outs = torch.zeros_like(hidden_states_cpu)
        for token_idx in range(selected_experts_cpu.size(0)):
            for expert_idx in range(selected_experts_cpu.size(1)):
                expert = self.experts[selected_experts_cpu[token_idx, expert_idx]]
                outs[token_idx] += expert.forward(hidden_states_cpu[token_idx]) * routing_weights_cpu[token_idx, expert_idx]
        return outs
    
    @torch.no_grad()
    # TODO may bugs here
    def moe_infer(self, hidden_states_cpu: torch.Tensor, selected_experts_cpu: torch.Tensor, routing_weights_cpu: torch.Tensor, orig_shape: tuple) -> torch.Tensor:
        
        batch_size, sequence_length, hidden_dim = orig_shape

        final_hidden_states = torch.zeros(
            (batch_size * sequence_length, hidden_dim), dtype=hidden_states_cpu.dtype, device=hidden_states_cpu.device
        )

        # One hot encode the selected experts to create an expert mask
        # this will be used to easily index which expert is going to be sollicitated
        expert_mask = torch.nn.functional.one_hot(selected_experts_cpu, num_classes=self.num_experts).permute(2, 1, 0)

        # Loop over all available experts in the model and perform the computation on each expert
        for expert_idx in range(self.num_experts):
            expert_layer = self.experts[expert_idx]
            idx, top_x = torch.where(expert_mask[expert_idx])

            # Index the correct hidden states and compute the expert hidden state for
            # the current expert. We need to make sure to multiply the output hidden
            # states by `routing_weights` on the corresponding tokens (top-1 and top-2)
            current_state = hidden_states_cpu[None, top_x].reshape(-1, hidden_dim)
            current_hidden_states = expert_layer.forward(current_state) * routing_weights_cpu[top_x, idx, None]

            # However `index_add_` only support torch tensors for indexing so we'll use
            # the `top_x` tensor here.
            final_hidden_states.index_add_(0, top_x, current_hidden_states.to(hidden_states_cpu.dtype))

        return final_hidden_states

#finish
class KDeepseekV2MoE(BaseInjectedModule, DeepseekV2MoE):
    def _set_tandem_prefetch_context(self, hidden_states):
        _register_and_set_tandem_prefetch_context(self, hidden_states)

    def forward(self, hidden_states):
        identity = hidden_states
        orig_shape = hidden_states.shape
        sequence_length = orig_shape[1]
        topk_idx, topk_weight, aux_loss = self.gate(hidden_states)
        _record_tandem_prefill_heat(self, topk_idx, sequence_length)
        generate_experts = getattr(self.experts, "generate_experts", None)
        cache = getattr(generate_experts, "cache", None)
        use_tandem_scheduler = cache is not None and getattr(cache, "tandem_scheduler", None) is not None
        has_decode_fast_path = hasattr(generate_experts, "submit_for_one_decode")
        tandem_execution_mode = getattr(self.config, "tandem_execution_mode", "auto")
        tandem_prediction_policy = getattr(self.config, "tandem_prediction_policy", "legacy")
        use_periodic_fast_path = tandem_execution_mode == "gpu" and tandem_prediction_policy == "deadline"
        if sequence_length == 1 and use_tandem_scheduler and has_decode_fast_path and use_periodic_fast_path:
            layer_idx = getattr(self, "_tandem_layer_idx", None)
            if layer_idx is None:
                layer_idx = _extract_layer_idx(self.key)
                self._tandem_layer_idx = layer_idx
            local_call = getattr(self, "_tandem_local_call", cache.tandem_layer_calls[layer_idx]) + 1
            self._tandem_local_call = local_call
            decision_interval = max(1, int(getattr(cache, "tandem_decision_interval", 1)))
            if local_call % decision_interval != 0:
                hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
                generate_experts.submit_for_one_decode(hidden_states[0], topk_idx[0], topk_weight[0])
                shared_out = None
                if self.config.n_shared_experts is not None:
                    shared_out = self.shared_experts(identity).squeeze(0)
                y = generate_experts.sync_for_one_decode().unsqueeze(0)
                if shared_out is not None:
                    y += shared_out
                y.resize_(*orig_shape)
                return y
            cache.tandem_layer_calls[layer_idx] = local_call - 1
        if getattr(self.config, "use_tandem_scheduler", False):
            self._set_tandem_prefetch_context(identity)
        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])

        if sequence_length == 1 and not use_tandem_scheduler and has_decode_fast_path:
            generate_experts.submit_for_one_decode(hidden_states[0], topk_idx[0], topk_weight[0])
            shared_out = None
            if self.config.n_shared_experts is not None:
                shared_out = self.shared_experts(identity).squeeze(0)
            y = generate_experts.sync_for_one_decode().unsqueeze(0)
            if shared_out is not None:
                y += shared_out
            y.resize_(*orig_shape)
            return y
        
        def shared_experts():
            if self.config.n_shared_experts is not None:
                y_ = self.shared_experts(identity).view(-1, identity.shape[-1])
                return y_
            return None
        
        if isinstance(self.experts, KExpertsBase):
            y = self.moe_kexperts(hidden_states, topk_idx, topk_weight, shared_experts).view(*orig_shape).to(device=hidden_states.device)
        elif hidden_states.size(0) > 10:
            # TODO may bugs here
            y = (
                self.moe_infer(hidden_states, topk_idx, topk_weight)
                .view(*orig_shape)
                .to(device=hidden_states.device)
            )
            if self.config.n_shared_experts is not None:
                y_ = self.shared_experts(identity).squeeze(0)
                y += y_
        else:
            # TODO may bugs here
            y = (
                self.moe_infer_simple(hidden_states, topk_idx, topk_weight)
                .view(*orig_shape)
                .to(device=hidden_states.device)
            )
            if self.config.n_shared_experts is not None:
                y_ = self.shared_experts(identity).squeeze(0)
                y += y_
        return y

    @torch.no_grad()
    def moe_kexperts(self, x: torch.Tensor, topk_ids: torch.Tensor, topk_weight: torch.Tensor, shared_experts=None) -> torch.Tensor:
        outs = torch.empty_like(x)
        outs = self.experts(x, topk_ids, topk_weight, shared_experts)
        return outs

    @torch.no_grad()
    # TODO may bugs here
    def moe_infer_simple(
        self, x: torch.Tensor, topk_ids: torch.Tensor, topk_weight: torch.Tensor
    ) -> torch.Tensor:
        """
        x: [num_tokens, hidden_size]
        topk_ids, topk_weight: [num_tokens, num_selected_experts]
        """
        outs = torch.zeros_like(x)
        for token_idx in range(topk_ids.size(0)):
            for expert_idx in range(topk_ids.size(1)):
                expert = self.experts[topk_ids[token_idx, expert_idx]]
                outs[token_idx] += (
                    expert.forward(x[token_idx]) * topk_weight[token_idx, expert_idx]
                )
        return outs

    @torch.no_grad()
    # TODO may bugs here
    def moe_infer(self, x, topk_ids, topk_weight):
        cnts = topk_ids.new_zeros((topk_ids.shape[0], len(self.experts)))
        cnts.scatter_(1, topk_ids, 1)
        tokens_per_expert = cnts.sum(dim=0)
        idxs = topk_ids.view(-1).argsort()
        sorted_tokens = x[idxs // topk_ids.shape[1]]
        tokens_per_expert = tokens_per_expert.cpu().numpy()

        outputs = []
        start_idx = 0
        for i, num_tokens in enumerate(tokens_per_expert):
            end_idx = start_idx + num_tokens
            if num_tokens == 0:
                continue
            expert = self.experts[i + self.ep_rank * self.experts_per_rank]
            tokens_for_this_expert = sorted_tokens[start_idx:end_idx]
            expert_out = expert.forward(tokens_for_this_expert)
            outputs.append(expert_out)
            start_idx = end_idx

        outs = torch.cat(outputs, dim=0) if len(outputs) else sorted_tokens.new_empty(0)

        new_x = torch.empty_like(outs)
        new_x[idxs] = outs
        final_out = (
            new_x.view(*topk_ids.shape, -1)
            .type(topk_weight.dtype)
            .mul_(topk_weight.unsqueeze(dim=-1))
            .sum(dim=1)
            .type(new_x.dtype)
        )
        return final_out

class KDeepseekV3MoE(BaseInjectedModule, DeepseekV3MoE):
    def _set_tandem_prefetch_context(self, hidden_states):
        _register_and_set_tandem_prefetch_context(self, hidden_states)

    def forward(self, hidden_states):
        identity = hidden_states
        orig_shape = hidden_states.shape
        sequence_length = orig_shape[1]
        topk_idx, topk_weight = self.gate(hidden_states)
        _record_tandem_prefill_heat(self, topk_idx, sequence_length)
        if getattr(self.config, "use_tandem_scheduler", False):
            self._set_tandem_prefetch_context(identity)
        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
        
        # only for generate phase
        if sequence_length == 1 and hasattr(self.experts.generate_experts, "submit_for_one_decode") and torch.cuda.is_current_stream_capturing():
            self.experts.generate_experts.submit_for_one_decode(hidden_states[0], topk_idx[0], topk_weight[0])
            if self.config.n_shared_experts is not None:
                y_ = self.shared_experts(identity).squeeze(0)
            y = self.experts.generate_experts.sync_for_one_decode().unsqueeze(0)
            y += y_
            y.resize_(*orig_shape)
            return y

        if self.config.n_shared_experts is not None:
            y_ = self.shared_experts(identity).squeeze(0)
            
        if isinstance(self.experts, KExpertsBase):
            y = self.moe_kexperts(hidden_states, topk_idx, topk_weight).view(*orig_shape).to(device=hidden_states.device)
        elif hidden_states.size(0) > 10:
            # TODO may bugs here
            y = (
                self.moe_infer(hidden_states, topk_idx, topk_weight)
                .view(*orig_shape)
                .to(device=hidden_states.device)
            )
        else:
            # TODO may bugs here
            y = (
                self.moe_infer_simple(hidden_states, topk_idx, topk_weight)
                .view(*orig_shape)
                .to(device=hidden_states.device)
            )
        if self.config.n_shared_experts is not None:
            y += y_
        return y

    @torch.no_grad()
    def moe_kexperts(self, x: torch.Tensor, topk_ids: torch.Tensor, topk_weight: torch.Tensor) -> torch.Tensor:
        # Mixtral normally does not use shared experts.
        outs = self.experts(x, topk_ids, topk_weight, shared_experts=None)
        return outs

    @torch.no_grad()
    # TODO may bugs here
    def moe_infer_simple(
        self, x: torch.Tensor, topk_ids: torch.Tensor, topk_weight: torch.Tensor
    ) -> torch.Tensor:
        """
        x: [num_tokens, hidden_size]
        topk_ids, topk_weight: [num_tokens, num_selected_experts]
        """
        outs = torch.zeros_like(x)
        for token_idx in range(topk_ids.size(0)):
            for expert_idx in range(topk_ids.size(1)):
                expert = self.experts[topk_ids[token_idx, expert_idx]]
                outs[token_idx] += (
                    expert.forward(x[token_idx]) * topk_weight[token_idx, expert_idx]
                )
        return outs

    @torch.no_grad()
    # TODO may bugs here
    def moe_infer(self, x, topk_ids, topk_weight):
        cnts = topk_ids.new_zeros((topk_ids.shape[0], len(self.experts)))
        cnts.scatter_(1, topk_ids, 1)
        tokens_per_expert = cnts.sum(dim=0)
        idxs = topk_ids.view(-1).argsort()
        sorted_tokens = x[idxs // topk_ids.shape[1]]
        tokens_per_expert = tokens_per_expert.cpu().numpy()

        outputs = []
        start_idx = 0
        for i, num_tokens in enumerate(tokens_per_expert):
            end_idx = start_idx + num_tokens
            if num_tokens == 0:
                continue
            expert = self.experts[i + self.ep_rank * self.experts_per_rank]
            tokens_for_this_expert = sorted_tokens[start_idx:end_idx]
            expert_out = expert.forward(tokens_for_this_expert)
            outputs.append(expert_out)
            start_idx = end_idx

        outs = torch.cat(outputs, dim=0) if len(outputs) else sorted_tokens.new_empty(0)

        new_x = torch.empty_like(outs)
        new_x[idxs] = outs
        final_out = (
            new_x.view(*topk_ids.shape, -1)
            .type(topk_weight.dtype)
            .mul_(topk_weight.unsqueeze(dim=-1))
            .sum(dim=1)
            .type(new_x.dtype)
        )
        return final_out

class KMistralSparseMoEBlock(BaseInjectedModule, MixtralSparseMoeBlock):
    def _set_tandem_prefetch_context(self, hidden_states):
        _register_and_set_tandem_prefetch_context(self, hidden_states)
    
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """ """
        orig_shape = hidden_states.shape
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        if self.training and self.jitter_noise > 0:
            hidden_states *= torch.empty_like(hidden_states).uniform_(1.0 - self.jitter_noise, 1.0 + self.jitter_noise)
        hidden_states = hidden_states.view(-1, hidden_dim)
        # router_logits: (batch * sequence_length, n_experts)
        router_logits = self.gate(hidden_states)

        routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float)
        routing_weights, selected_experts = torch.topk(routing_weights, self.top_k, dim=-1)
        routing_weights /= routing_weights.sum(dim=-1, keepdim=True)
        # we cast back to the input dtype
        routing_weights = routing_weights.to(hidden_states.dtype)

        if (
            sequence_length > 1
            and getattr(self.config, "use_tandem_scheduler", False)
            and getattr(self.config, "tandem_prefill_heat_init", False)
        ):
            layer_idx = getattr(self, "_tandem_layer_idx", None)
            if layer_idx is None:
                layer_idx = _extract_layer_idx(self.key)
                self._tandem_layer_idx = layer_idx
            heat_history = getattr(self.config, "tandem_prefill_heat_history", None)
            if heat_history is None:
                heat_history = {}
                setattr(self.config, "tandem_prefill_heat_history", heat_history)
            counts = torch.bincount(
                selected_experts.reshape(-1).detach().to("cpu"),
                minlength=self.num_experts,
            )
            existing = heat_history.get(layer_idx)
            heat_history[layer_idx] = counts if existing is None else existing + counts

        if getattr(self.config, "use_tandem_scheduler", False):
            self._set_tandem_prefetch_context(hidden_states.view(*orig_shape))
        
        use_tandem_scheduler = getattr(self.config, "use_tandem_scheduler", False)
        tandem_execution_mode = getattr(self.config, "tandem_execution_mode", "auto")
        if (
            sequence_length == 1
            and hasattr(self.experts.generate_experts, "submit_for_one_decode")
            and not (use_tandem_scheduler and tandem_execution_mode == "gpu")
        ):
            self.experts.generate_experts.submit_for_one_decode(hidden_states[0], selected_experts[0], routing_weights[0])
            y = self.experts.generate_experts.sync_for_one_decode().unsqueeze(0)
            y.resize_(*orig_shape)
            return y, router_logits
        
        hidden_states_expert = hidden_states.to(self.experts.device)  if isinstance(self.experts, KExpertsBase) else hidden_states_expert.cpu()
        selected_experts_expert = selected_experts.to(self.experts.device) if isinstance(self.experts, KExpertsBase) else selected_experts_expert.cpu()
        routing_weights_expert = routing_weights.to(self.experts.device) if isinstance(self.experts, KExpertsBase) else routing_weights_expert.cpu()

        if isinstance(self.experts, KExpertsBase):
            y = (
                self.moe_kexperts(
                    hidden_states_expert, selected_experts_expert, routing_weights_expert
                )
                .view(*orig_shape)
                .to(device=hidden_states.device)
            )
        elif hidden_states_expert.size(0) > 10:
            y = self.moe_infer(
                hidden_states_expert, selected_experts_expert, routing_weights_expert, orig_shape
            ).to(device=hidden_states.device)
        else:
            y = self.moe_infer_simple(
                hidden_states_expert, selected_experts_expert, routing_weights_expert
            ).to(device=hidden_states.device)
            
        y.resize_(*orig_shape)
        return y, router_logits
    
    @torch.no_grad()
    def moe_kexperts(self, x: torch.Tensor, topk_ids: torch.Tensor, topk_weight: torch.Tensor) -> torch.Tensor:
        # Mixtral normally does not use shared experts.
        outs = self.experts(x, topk_ids, topk_weight, shared_experts=None)
        return outs

    @torch.no_grad()
    # TODO may bugs here
    def moe_infer_simple(self, hidden_states_cpu: torch.Tensor, selected_experts_cpu: torch.Tensor, routing_weights_cpu: torch.Tensor) -> torch.Tensor:
        '''
        hidden_states_cpu: [num_tokens, hidden_size]
        topk_ids, topk_weight: [num_tokens, num_selected_experts]
        '''
        outs = torch.zeros_like(hidden_states_cpu)
        for token_idx in range(selected_experts_cpu.size(0)):
            for expert_idx in range(selected_experts_cpu.size(1)):
                expert = self.experts[selected_experts_cpu[token_idx, expert_idx]]
                outs[token_idx] += expert.forward(hidden_states_cpu[token_idx]) * routing_weights_cpu[token_idx, expert_idx]
        return outs
    
    @torch.no_grad()
    # TODO may bugs here
    def moe_infer(self, hidden_states_cpu: torch.Tensor, selected_experts_cpu: torch.Tensor, routing_weights_cpu: torch.Tensor, orig_shape: tuple) -> torch.Tensor:
        
        batch_size, sequence_length, hidden_dim = orig_shape

        final_hidden_states = torch.zeros(
            (batch_size * sequence_length, hidden_dim), dtype=hidden_states_cpu.dtype, device=hidden_states_cpu.device
        )

        # One hot encode the selected experts to create an expert mask
        # this will be used to easily index which expert is going to be sollicitated
        expert_mask = torch.nn.functional.one_hot(selected_experts_cpu, num_classes=self.num_experts).permute(2, 1, 0)

        # Loop over all available experts in the model and perform the computation on each expert
        for expert_idx in range(self.num_experts):
            expert_layer = self.experts[expert_idx]
            idx, top_x = torch.where(expert_mask[expert_idx])

            # Index the correct hidden states and compute the expert hidden state for
            # the current expert. We need to make sure to multiply the output hidden
            # states by `routing_weights` on the corresponding tokens (top-1 and top-2)
            current_state = hidden_states_cpu[None, top_x].reshape(-1, hidden_dim)
            current_hidden_states = expert_layer.forward(current_state) * routing_weights_cpu[top_x, idx, None]

            # However `index_add_` only support torch tensors for indexing so we'll use
            # the `top_x` tensor here.
            final_hidden_states.index_add_(0, top_x, current_hidden_states.to(hidden_states_cpu.dtype))

        return final_hidden_states
