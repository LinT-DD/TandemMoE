"""
Expert execution and transfer performance model.
"""
import torch
import time
import json
import os
import statistics
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
import numpy as np


class ExpertPerformanceModel:
    """Record and predict per-expert CPU, GPU, and transfer latency."""
    
    def __init__(self, num_layers: int, num_experts_per_layer: int, 
                 hidden_size: int, intermediate_size: int,
                 dtype: torch.dtype = torch.float16):
        self.num_layers = num_layers
        self.num_experts_per_layer = num_experts_per_layer
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.dtype = dtype
        
        # {expert_uid: {"cpu_exec": float, "gpu_exec": float, "cpu_to_gpu": float}}
        self.performance_data: Dict[int, Dict[str, float]] = {}
        self.runtime_cpu_samples: Dict[int, List[float]] = defaultdict(list)
        self.runtime_gpu_samples: Dict[int, List[float]] = defaultdict(list)
        
        # Unquantized expert size used as a conservative fallback.
        self.expert_size_bytes = self._calculate_expert_size()
        
        # Conservative defaults used when no measurement is available.
        self.default_cpu_exec_per_token = 1.0  # ms per token
        self.default_gpu_exec_per_token = 0.5  # ms per token
        self.default_transfer_time = 0.417  # ms per expert

    def calibrate_device_defaults(
        self,
        slot_bytes: int,
        device: str = "cuda:0",
        num_warmup: int = 2,
        num_runs: int = 4,
    ) -> Dict[str, float]:
        """Fast (<0.2s) startup micro-calibration for zero-profile runs on any GPU/CPU."""
        slot_bytes = max(4096, int(slot_bytes))
        results = {
            "cpu_exec": self.default_cpu_exec_per_token,
            "gpu_exec": self.default_gpu_exec_per_token,
            "cpu_to_gpu": self.default_transfer_time,
        }
        try:
            if torch.cuda.is_available() and str(device).startswith("cuda"):
                host_buf = torch.empty(slot_bytes, dtype=torch.uint8, pin_memory=True)
                dev_buf = torch.empty(slot_bytes, dtype=torch.uint8, device=device)
                for _ in range(num_warmup):
                    dev_buf.copy_(host_buf, non_blocking=True)
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                for _ in range(num_runs):
                    dev_buf.copy_(host_buf, non_blocking=True)
                    torch.cuda.synchronize(device)
                results["cpu_to_gpu"] = max(0.05, ((time.perf_counter() - t0) * 1000.0) / num_runs)
                del host_buf, dev_buf

                x_gpu = torch.ones((1, self.hidden_size), dtype=torch.float16, device=device)
                w_g = torch.ones((self.hidden_size, self.intermediate_size), dtype=torch.float16, device=device)
                w_d = torch.ones((self.intermediate_size, self.hidden_size), dtype=torch.float16, device=device)
                for _ in range(num_warmup):
                    _ = (torch.nn.functional.silu(x_gpu @ w_g) * (x_gpu @ w_g)) @ w_d
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                for _ in range(num_runs):
                    _ = (torch.nn.functional.silu(x_gpu @ w_g) * (x_gpu @ w_g)) @ w_d
                torch.cuda.synchronize(device)
                fp16_gpu_ms = ((time.perf_counter() - t0) * 1000.0) / num_runs
                results["gpu_exec"] = max(0.03, fp16_gpu_ms * 0.35)
                del x_gpu, w_g, w_d

            cpu_probe = torch.ones(slot_bytes // 4, dtype=torch.float32, device="cpu")
            _ = float(cpu_probe.sum().item())
            t0 = time.perf_counter()
            for _ in range(max(1, num_runs // 2)):
                _ = float(cpu_probe.sum().item())
            dram_read_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, num_runs // 2)
            results["cpu_exec"] = max(results["gpu_exec"] * 1.5, dram_read_ms * 1.15)
            del cpu_probe
        except Exception:
            pass

        self.default_cpu_exec_per_token = float(results["cpu_exec"])
        self.default_gpu_exec_per_token = float(results["gpu_exec"])
        self.default_transfer_time = float(results["cpu_to_gpu"])
        return results
        
    def _calculate_expert_size(self) -> int:
        """Return the unquantized size of one expert in bytes."""
        # gate: [intermediate_size, hidden_size]
        # up: [intermediate_size, hidden_size]
        # down: [hidden_size, intermediate_size]
        gate_size = self.intermediate_size * self.hidden_size
        up_size = self.intermediate_size * self.hidden_size
        down_size = self.hidden_size * self.intermediate_size
        total_elements = gate_size + up_size + down_size
        return total_elements * self.dtype.itemsize
    
    def measure_expert_performance(self, expert_uid: int, 
                                   expert_weights: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
                                   num_tokens: int = 1,
                                   gpu_num_tokens: Optional[int] = None,
                                   num_warmup: int = 3,
                                   num_runs: int = 10) -> Dict[str, float]:
        """
        Measure one expert on CPU and GPU.

        Args:
            expert_uid: Global expert identifier.
            expert_weights: Gate, up, and down projection weights.
            num_tokens: CPU measurement batch size.
            gpu_num_tokens: GPU measurement batch size, or num_tokens when unset.
            num_warmup: Number of warmup iterations.
            num_runs: Number of measured iterations.
            
        Returns:
            {'cpu_exec': float, 'gpu_exec': float, 'cpu_to_gpu': float}
        """
        gate, up, down = expert_weights
        
        # Normalize inputs to tensors.
        if not isinstance(gate, torch.Tensor):
            gate = torch.from_numpy(gate) if hasattr(gate, 'shape') else gate
        if not isinstance(up, torch.Tensor):
            up = torch.from_numpy(up) if hasattr(up, 'shape') else up
        if not isinstance(down, torch.Tensor):
            down = torch.from_numpy(down) if hasattr(down, 'shape') else down
        
        # Use the actual weight dtype when available.
        weight_dtype = gate.dtype if isinstance(gate, torch.Tensor) else self.dtype
        
        # Create synthetic inputs with the weight dtype.
        test_input_cpu = torch.randn(num_tokens, self.hidden_size, dtype=weight_dtype, device='cpu')
        
        # A larger GPU batch reduces kernel-launch noise when requested.
        if gpu_num_tokens is None:
            gpu_num_tokens = num_tokens
        test_input_gpu = torch.randn(gpu_num_tokens, self.hidden_size, dtype=weight_dtype, device='cuda') if torch.cuda.is_available() else test_input_cpu
        
        results = {}
        
        # Measure CPU execution.
        cpu_times = []
        for _ in range(num_warmup):
            _ = self._execute_expert_cpu(test_input_cpu, gate, up, down)
        for _ in range(num_runs):
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            start = time.time()
            _ = self._execute_expert_cpu(test_input_cpu, gate, up, down)
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            cpu_times.append((time.time() - start) * 1000)
        results['cpu_exec'] = np.mean(cpu_times) / num_tokens
        
        # Measure GPU execution.
        if torch.cuda.is_available():
            # Transfer weights once before timing computation.
            gate_gpu = gate.to('cuda').to(test_input_gpu.dtype)
            up_gpu = up.to('cuda').to(test_input_gpu.dtype)
            down_gpu = down.to('cuda').to(test_input_gpu.dtype)
            torch.cuda.synchronize()

            # Warm up GPU kernels.
            for _ in range(num_warmup):
                _ = self._execute_expert_gpu(test_input_gpu, gate_gpu, up_gpu, down_gpu)
            torch.cuda.synchronize()
            
            # Measure compute with weights already resident.
            gpu_times = []
            for _ in range(num_runs):
                torch.cuda.synchronize()
                start = time.time()
                _ = self._execute_expert_gpu(test_input_gpu, gate_gpu, up_gpu, down_gpu)
                torch.cuda.synchronize()
                gpu_times.append((time.time() - start) * 1000)
            # Normalize by the actual GPU batch size.
            results['gpu_exec'] = np.mean(gpu_times) / gpu_num_tokens
        else:
            results['gpu_exec'] = self.default_gpu_exec_per_token
        
        # Measure CPU-to-GPU weight transfer.
        if torch.cuda.is_available():
            transfer_times = []
            for _ in range(num_warmup):
                _ = gate.cuda()
            torch.cuda.synchronize()
            for _ in range(num_runs):
                torch.cuda.synchronize()
                start = time.time()
                gate_gpu = gate.cuda()
                up_gpu = up.cuda()
                down_gpu = down.cuda()
                torch.cuda.synchronize()
                transfer_times.append((time.time() - start) * 1000)
            results['cpu_to_gpu'] = np.mean(transfer_times)
        else:
            results['cpu_to_gpu'] = self.default_transfer_time
        
        # Cache the measurement.
        self.performance_data[expert_uid] = results
        return results
    
    def _execute_expert_cpu(self, x: torch.Tensor, gate: torch.Tensor, 
                           up: torch.Tensor, down: torch.Tensor) -> torch.Tensor:
        """Execute an expert on CPU."""
        # Normalize inputs to tensors.
        if not isinstance(gate, torch.Tensor):
            gate = torch.from_numpy(gate) if hasattr(gate, 'shape') else gate
        if not isinstance(up, torch.Tensor):
            up = torch.from_numpy(up) if hasattr(up, 'shape') else up
        if not isinstance(down, torch.Tensor):
            down = torch.from_numpy(down) if hasattr(down, 'shape') else down
        
        # Match the input device and dtype.
        gate = gate.to(x.device).to(x.dtype)
        up = up.to(x.device).to(x.dtype)
        down = down.to(x.device).to(x.dtype)
        
        # gate projection
        gate_out = torch.nn.functional.silu(x @ gate.T)
        # up projection
        up_out = x @ up.T
        # element-wise multiply
        hidden = gate_out * up_out
        # down projection
        output = hidden @ down.T
        return output
    
    def _execute_expert_gpu(self, x: torch.Tensor, gate: torch.Tensor,
                           up: torch.Tensor, down: torch.Tensor) -> torch.Tensor:
        """Execute an expert on GPU."""
        # Normalize inputs to tensors.
        if not isinstance(gate, torch.Tensor):
            gate = torch.from_numpy(gate) if hasattr(gate, 'shape') else gate
        if not isinstance(up, torch.Tensor):
            up = torch.from_numpy(up) if hasattr(up, 'shape') else up
        if not isinstance(down, torch.Tensor):
            down = torch.from_numpy(down) if hasattr(down, 'shape') else down
        
        # Match the input device and dtype.
        gate = gate.to(x.device).to(x.dtype)
        up = up.to(x.device).to(x.dtype)
        down = down.to(x.device).to(x.dtype)
        
        # gate projection
        gate_out = torch.nn.functional.silu(x @ gate.T)
        # up projection
        up_out = x @ up.T
        # element-wise multiply
        hidden = gate_out * up_out
        # down projection
        output = hidden @ down.T
        return output
    
    def get_cpu_exec_time(self, expert_uid: int, num_tokens: int) -> float:
        """Return estimated CPU execution time in milliseconds."""
        if expert_uid in self.performance_data:
            return self.performance_data[expert_uid]['cpu_exec'] * num_tokens
        return self.default_cpu_exec_per_token * num_tokens
    
    def get_gpu_exec_time(self, expert_uid: int, num_tokens: int) -> float:
        """Return estimated GPU execution time in milliseconds."""
        if expert_uid in self.performance_data:
            return self.performance_data[expert_uid]['gpu_exec'] * num_tokens
        return self.default_gpu_exec_per_token * num_tokens
    
    def get_transfer_time(self, expert_uid: int) -> float:
        """Return estimated CPU-to-GPU transfer time in milliseconds."""
        if expert_uid in self.performance_data:
            return self.performance_data[expert_uid]['cpu_to_gpu']
        return self.default_transfer_time
    
    def update_performance(self, expert_uid: int, cpu_exec: Optional[float] = None,
                          gpu_exec: Optional[float] = None, 
                          cpu_to_gpu: Optional[float] = None):
        """Update stored values with an exponential moving average."""
        if expert_uid not in self.performance_data:
            self.performance_data[expert_uid] = {
                'cpu_exec': self.default_cpu_exec_per_token,
                'gpu_exec': self.default_gpu_exec_per_token,
                'cpu_to_gpu': self.default_transfer_time
            }
        
        if cpu_exec is not None:
            # Smooth runtime observations to avoid reacting to one noisy sample.
            old_cpu = self.performance_data[expert_uid]['cpu_exec']
            self.performance_data[expert_uid]['cpu_exec'] = 0.7 * old_cpu + 0.3 * cpu_exec
        
        if gpu_exec is not None:
            old_gpu = self.performance_data[expert_uid]['gpu_exec']
            self.performance_data[expert_uid]['gpu_exec'] = 0.7 * old_gpu + 0.3 * gpu_exec
        
        if cpu_to_gpu is not None:
            old_transfer = self.performance_data[expert_uid]['cpu_to_gpu']
            self.performance_data[expert_uid]['cpu_to_gpu'] = 0.7 * old_transfer + 0.3 * cpu_to_gpu

    def record_runtime_cpu(
        self,
        layer_idx: int,
        expert_counts: Dict[int, int],
        elapsed_ms: float,
    ) -> None:
        """Record actual CPUInfer critical-path latency for active experts."""
        if elapsed_ms <= 0 or not expert_counts:
            return
        for expert_idx, token_count in expert_counts.items():
            if token_count <= 0:
                continue
            expert_uid = int(layer_idx) * self.num_experts_per_layer + int(expert_idx)
            self.runtime_cpu_samples[expert_uid].append(
                float(elapsed_ms) / max(1, int(token_count))
            )

    def record_runtime_gpu(
        self,
        layer_idx: int,
        expert_counts: Dict[int, int],
        elapsed_ms: float,
    ) -> None:
        """Record actual serial Marlin latency and apportion a fused pair call."""
        active = {
            int(expert_idx): max(1, int(token_count))
            for expert_idx, token_count in expert_counts.items()
            if token_count > 0
        }
        if elapsed_ms <= 0 or not active:
            return
        per_expert_ms = float(elapsed_ms) / len(active)
        for expert_idx, token_count in active.items():
            expert_uid = int(layer_idx) * self.num_experts_per_layer + expert_idx
            self.runtime_gpu_samples[expert_uid].append(
                per_expert_ms / token_count
            )

    @staticmethod
    def _fill_missing_runtime_values(
        observed: Dict[int, float],
        fallback: Dict[int, Dict[str, float]],
        key: str,
        default: float,
    ) -> Dict[int, float]:
        values = list(observed.values())
        global_median = statistics.median(values) if values else None
        result = {}
        for expert_uid in fallback:
            if expert_uid in observed:
                result[expert_uid] = observed[expert_uid]
            elif global_median is not None:
                result[expert_uid] = global_median
            else:
                result[expert_uid] = float(fallback[expert_uid].get(key, default))
        return result

    def runtime_measurements(self) -> Dict[int, Dict[str, float]]:
        total_experts = self.num_layers * self.num_experts_per_layer
        base = {
            expert_uid: dict(
                self.performance_data.get(
                    expert_uid,
                    {
                        "cpu_exec": self.default_cpu_exec_per_token,
                        "gpu_exec": self.default_gpu_exec_per_token,
                        "cpu_to_gpu": self.default_transfer_time,
                    },
                )
            )
            for expert_uid in range(total_experts)
        }
        cpu_observed = {
            expert_uid: statistics.median(samples)
            for expert_uid, samples in self.runtime_cpu_samples.items()
            if samples
        }
        gpu_observed = {
            expert_uid: statistics.median(samples)
            for expert_uid, samples in self.runtime_gpu_samples.items()
            if samples
        }
        cpu_values = self._fill_missing_runtime_values(
            cpu_observed,
            base,
            "cpu_exec",
            self.default_cpu_exec_per_token,
        )
        gpu_values = self._fill_missing_runtime_values(
            gpu_observed,
            base,
            "gpu_exec",
            self.default_gpu_exec_per_token,
        )
        return {
            expert_uid: {
                "cpu_exec": cpu_values[expert_uid],
                "gpu_exec": gpu_values[expert_uid],
                "cpu_to_gpu": float(
                    base[expert_uid].get(
                        "cpu_to_gpu",
                        self.default_transfer_time,
                    )
                ),
            }
            for expert_uid in range(total_experts)
        }

    def save_runtime_measurements(self, filepath: str) -> None:
        output_path = os.path.abspath(filepath)
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        temporary_path = output_path + ".tmp"
        data = self.runtime_measurements()
        with open(temporary_path, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, sort_keys=True)
        os.replace(temporary_path, output_path)
        print(
            "Runtime expert performance exported: "
            f"path={output_path} rows={len(data)} "
            f"cpu_observed={len(self.runtime_cpu_samples)} "
            f"gpu_observed={len(self.runtime_gpu_samples)}"
        )
    
    def save(self, filepath: str):
        """Save performance data to JSON."""
        with open(filepath, 'w') as f:
            json.dump(self.performance_data, f, indent=2)
    
    def load(self, filepath: str):
        """Load performance data from JSON."""
        if os.path.exists(filepath):
            with open(filepath, 'r') as f:
                self.performance_data = json.load(f)
                # JSON object keys are strings.
                self.performance_data = {int(k): v for k, v in self.performance_data.items()}
    
    def batch_measure_all_experts(self, gguf_loader, config, 
                                  num_tokens: int = 1,
                                  save_path: Optional[str] = None,
                                  use_larger_batch_for_gpu: bool = True):
        """
        Measure every expert exposed by a GGUF loader.

        Args:
            gguf_loader: GGUF tensor loader.
            config: Model configuration.
            num_tokens: CPU measurement batch size.
            save_path: Optional JSON output path.
            use_larger_batch_for_gpu: Use a larger GPU batch to reduce launch noise.
        """
        from ktransformers.util.custom_gguf import translate_name_to_gguf

        print("Measuring all experts...")
        total_experts = self.num_layers * self.num_experts_per_layer
        
        for layer_idx in range(self.num_layers):
            for expert_idx in range(self.num_experts_per_layer):
                expert_uid = layer_idx * self.num_experts_per_layer + expert_idx
                
                # Build both GGUF-native and original model keys.
                key_gguf = f"blk.{layer_idx}"
                key_original = f"model.layers.{layer_idx}.mlp"
                
                # Load expert weights from the first matching layout.
                try:
                    # Mixtral GGUF layout with one tensor per expert.
                    mixtral_gate_key = f"{key_gguf}.ffn_gate.{expert_idx}.weight"
                    if mixtral_gate_key in gguf_loader.tensor_info:
                        gate = gguf_loader.load_gguf_tensor(mixtral_gate_key)
                        up = gguf_loader.load_gguf_tensor(f"{key_gguf}.ffn_up.{expert_idx}.weight")
                        down = gguf_loader.load_gguf_tensor(f"{key_gguf}.ffn_down.{expert_idx}.weight")
                        
                        # Normalize loaded arrays to tensors.
                        if not isinstance(gate, torch.Tensor):
                            gate = torch.from_numpy(gate)
                        if not isinstance(up, torch.Tensor):
                            up = torch.from_numpy(up)
                        if not isinstance(down, torch.Tensor):
                            down = torch.from_numpy(down)
                        
                        gate_exp = gate
                        up_exp = up
                        down_exp = down
                        
                        # Use a larger GPU batch to reduce launch overhead noise.
                        gpu_num_tokens = max(num_tokens, 32) if use_larger_batch_for_gpu and torch.cuda.is_available() else num_tokens
                        results = self.measure_expert_performance(
                            expert_uid, (gate_exp, up_exp, down_exp), 
                            num_tokens=num_tokens,
                            gpu_num_tokens=gpu_num_tokens
                        )
                        
                        print(f"Expert {expert_uid} (Layer {layer_idx}, Expert {expert_idx}): "
                              f"CPU={results['cpu_exec']:.3f}ms/token, "
                              f"GPU={results['gpu_exec']:.3f}ms/token, "
                              f"Transfer={results['cpu_to_gpu']:.3f}ms")
                    # Mixtral layout using original model keys.
                    elif key_original + ".ffn_gate.0.weight" in gguf_loader.tensor_info:
                        gate = gguf_loader.load_gguf_tensor(key_original + f".ffn_gate.{expert_idx}.weight")
                        up = gguf_loader.load_gguf_tensor(key_original + f".ffn_up.{expert_idx}.weight")
                        down = gguf_loader.load_gguf_tensor(key_original + f".ffn_down.{expert_idx}.weight")
                        
                        # Normalize loaded arrays to tensors.
                        if not isinstance(gate, torch.Tensor):
                            gate = torch.from_numpy(gate)
                        if not isinstance(up, torch.Tensor):
                            up = torch.from_numpy(up)
                        if not isinstance(down, torch.Tensor):
                            down = torch.from_numpy(down)
                        
                        gate_exp = gate
                        up_exp = up
                        down_exp = down
                        
                        # Use a larger GPU batch to reduce launch overhead noise.
                        gpu_num_tokens = max(num_tokens, 32) if use_larger_batch_for_gpu and torch.cuda.is_available() else num_tokens
                        results = self.measure_expert_performance(
                            expert_uid, (gate_exp, up_exp, down_exp), 
                            num_tokens=num_tokens,
                            gpu_num_tokens=gpu_num_tokens
                        )
                        
                        print(f"Expert {expert_uid} (Layer {layer_idx}, Expert {expert_idx}): "
                              f"CPU={results['cpu_exec']:.3f}ms/token, "
                              f"GPU={results['gpu_exec']:.3f}ms/token, "
                              f"Transfer={results['cpu_to_gpu']:.3f}ms")
                    # DeepSeek-V2 GGUF layout with experts packed by projection.
                    elif f"{key_gguf}.ffn_gate.weight" in gguf_loader.tensor_info:
                        # All experts are packed into one tensor per projection.
                        # gate: [hidden_size, num_experts * intermediate_size]
                        # up: [hidden_size, num_experts * intermediate_size]
                        # down: [num_experts * intermediate_size, hidden_size]
                        gate = gguf_loader.load_gguf_tensor(f"{key_gguf}.ffn_gate.weight")
                        up = gguf_loader.load_gguf_tensor(f"{key_gguf}.ffn_up.weight")
                        down = gguf_loader.load_gguf_tensor(f"{key_gguf}.ffn_down.weight")
                        
                        # Normalize loaded arrays to tensors.
                        if not isinstance(gate, torch.Tensor):
                            gate = torch.from_numpy(gate)
                        if not isinstance(up, torch.Tensor):
                            up = torch.from_numpy(up)
                        if not isinstance(down, torch.Tensor):
                            down = torch.from_numpy(down)
                        
                        # Infer the intermediate dimension of one expert.
                        # gate shape: [hidden_size, num_experts * intermediate_size]
                        # Each expert occupies total_cols / num_experts columns.
                        total_cols = gate.shape[1]
                        expert_intermediate_size = total_cols // self.num_experts_per_layer
                        
                        # Slice the requested expert.
                        start_idx = expert_idx * expert_intermediate_size
                        end_idx = (expert_idx + 1) * expert_intermediate_size
                        
                        # gate: [hidden_size, intermediate_size]
                        gate_exp = gate[:, start_idx:end_idx]
                        # up: [hidden_size, intermediate_size]
                        up_exp = up[:, start_idx:end_idx]
                        # down: [intermediate_size, hidden_size]
                        down_exp = down[start_idx:end_idx, :]
                        
                        # Use a larger GPU batch to reduce launch overhead noise.
                        gpu_num_tokens = max(num_tokens, 32) if use_larger_batch_for_gpu and torch.cuda.is_available() else num_tokens
                        results = self.measure_expert_performance(
                            expert_uid, (gate_exp, up_exp, down_exp), 
                            num_tokens=num_tokens,
                            gpu_num_tokens=gpu_num_tokens
                        )
                        
                        print(f"Expert {expert_uid} (Layer {layer_idx}, Expert {expert_idx}): "
                              f"CPU={results['cpu_exec']:.3f}ms/token, "
                              f"GPU={results['gpu_exec']:.3f}ms/token, "
                              f"Transfer={results['cpu_to_gpu']:.3f}ms")
                    # DeepSeek/Qwen GGUF layout using the _exps suffix.
                    elif f"{key_gguf}.ffn_gate_exps.weight" in gguf_loader.tensor_info:
                        # All experts are packed into one tensor per projection.
                        gate = gguf_loader.load_gguf_tensor(f"{key_gguf}.ffn_gate_exps.weight")
                        up = gguf_loader.load_gguf_tensor(f"{key_gguf}.ffn_up_exps.weight")
                        down = gguf_loader.load_gguf_tensor(f"{key_gguf}.ffn_down_exps.weight")
                        
                        # Normalize loaded arrays to tensors.
                        if not isinstance(gate, torch.Tensor):
                            gate = torch.from_numpy(gate)
                        if not isinstance(up, torch.Tensor):
                            up = torch.from_numpy(up)
                        if not isinstance(down, torch.Tensor):
                            down = torch.from_numpy(down)
                        
                        # Slice the requested expert.
                        gate_exp = gate[expert_idx]
                        up_exp = up[expert_idx]
                        down_exp = down[expert_idx]
                        
                        # Use a larger GPU batch to reduce launch overhead noise.
                        gpu_num_tokens = max(num_tokens, 32) if use_larger_batch_for_gpu and torch.cuda.is_available() else num_tokens
                        results = self.measure_expert_performance(
                            expert_uid, (gate_exp, up_exp, down_exp), 
                            num_tokens=num_tokens,
                            gpu_num_tokens=gpu_num_tokens
                        )
                        
                        print(f"Expert {expert_uid} (Layer {layer_idx}, Expert {expert_idx}): "
                              f"CPU={results['cpu_exec']:.3f}ms/token, "
                              f"GPU={results['gpu_exec']:.3f}ms/token, "
                              f"Transfer={results['cpu_to_gpu']:.3f}ms")
                    elif key_original + ".ffn_gate_exps.weight" in gguf_loader.tensor_info:
                        # Original-key DeepSeek/Qwen packed layout.
                        gate = gguf_loader.load_gguf_tensor(key_original + ".ffn_gate_exps.weight")
                        up = gguf_loader.load_gguf_tensor(key_original + ".ffn_up_exps.weight")
                        down = gguf_loader.load_gguf_tensor(key_original + ".ffn_down_exps.weight")
                        
                        # Normalize loaded arrays to tensors.
                        if not isinstance(gate, torch.Tensor):
                            gate = torch.from_numpy(gate)
                        if not isinstance(up, torch.Tensor):
                            up = torch.from_numpy(up)
                        if not isinstance(down, torch.Tensor):
                            down = torch.from_numpy(down)
                        
                        # Slice the requested expert.
                        gate_exp = gate[expert_idx]
                        up_exp = up[expert_idx]
                        down_exp = down[expert_idx]
                        
                        # Use a larger GPU batch to reduce launch overhead noise.
                        gpu_num_tokens = max(num_tokens, 32) if use_larger_batch_for_gpu and torch.cuda.is_available() else num_tokens
                        results = self.measure_expert_performance(
                            expert_uid, (gate_exp, up_exp, down_exp), 
                            num_tokens=num_tokens,
                            gpu_num_tokens=gpu_num_tokens
                        )
                        
                        print(f"Expert {expert_uid} (Layer {layer_idx}, Expert {expert_idx}): "
                              f"CPU={results['cpu_exec']:.3f}ms/token, "
                              f"GPU={results['gpu_exec']:.3f}ms/token, "
                              f"Transfer={results['cpu_to_gpu']:.3f}ms")
                    else:
                        # Report nearby tensor names to make unsupported layouts actionable.
                        available_tensors = [k for k in gguf_loader.tensor_info.keys() 
                                           if f"blk.{layer_idx}" in k or f"layers.{layer_idx}" in k]
                        if available_tensors:
                            print(
                                f"Warning: weights for expert {expert_uid} were not found. "
                                f"Related tensors include: {available_tensors[:3]}..."
                            )
                        else:
                            print(f"Warning: weights for expert {expert_uid} were not found in layer {layer_idx}")
                except Exception as e:
                    print(f"Failed to measure expert {expert_uid}: {e}")
                    # Fall back to conservative defaults.
                    self.performance_data[expert_uid] = {
                        'cpu_exec': self.default_cpu_exec_per_token,
                        'gpu_exec': self.default_gpu_exec_per_token,
                        'cpu_to_gpu': self.default_transfer_time
                    }
        
        print(f"Measured {len(self.performance_data)} experts")
        
        if save_path:
            self.save(save_path)
            print(f"Performance data saved to {save_path}")

