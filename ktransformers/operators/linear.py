#!/usr/bin/env python
# coding=utf-8
'''
Description  :  
Author       : Azure-Tang, Boxin Zhang
Date         : 2024-07-25 11:25:24
Version      : 0.1.0
LastEditors  : Azure 
LastEditTime : 2024-08-29 09:11:16
Copyright (c) 2024 by KVCache.AI, All Rights Reserved. 
'''


import ctypes
import torch
from torch import Tensor, nn
import KTransformersOps 
from ktransformers.util.custom_gguf import GGUFLoader
from ktransformers.util.utils import InferenceState
from ktransformers.ktransformers_ext.operators.custom_marlin.quantize.utils.marlin_utils import (
    MarlinWorkspace,
    marlin_quantize,
    GPTQ_MARLIN_MIN_THREAD_N,
    GPTQ_MARLIN_MIN_THREAD_K,
    GPTQ_MARLIN_MAX_PARALLEL,
)
from ktransformers.operators.base_operator import BaseInjectedModule
from transformers.configuration_utils import PretrainedConfig
from ktransformers.ktransformers_ext.triton.fp8gemm import fp8_gemm, act_quant, weight_dequant
from abc import ABC, abstractmethod
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "ktransformers_ext", "build"))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "ktransformers_ext", "build", "Release"))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "ktransformers_ext", "build", "Debug"))
import cpuinfer_ext
from ktransformers.operators.cpuinfer import CPUInfer
from ktransformers.config import Config
from typing import Dict, Tuple, Optional, Union
import numpy as np

#class KLinearBase(BaseInjectedModule, ABC):
class KLinearBase(ABC):
    def __init__(
        self,
        key: str,
        gguf_loader: GGUFLoader,
        config: PretrainedConfig,
        orig_module: nn.Module = None,
        device: str = "cuda",
        **kwargs,
    ):
        # super().__init__(key, gguf_loader, config, orig_module, device, **kwargs)
        super().__init__()
        self.key = key
        self.gguf_loader = gguf_loader
        self.device = device
        self.config = config

        self.has_bias = False
        self.dtype = torch.get_default_dtype()
        if orig_module is not None:
            self.in_features = orig_module.in_features
            self.out_features = orig_module.out_features
        else:
            shape = self.gguf_loader.tensor_info[key + ".weight"]["shape"]
            if len(shape) == 1:
                print("Warning: orig_module is not set, but has in_features or out_features equals to 1, can't get in_features and out_features from GGUF")
            self.in_features  = self.gguf_loader.tensor_info[key + ".weight"]["shape"][0]
            self.out_features = self.gguf_loader.tensor_info[key + ".weight"]["shape"][1]

        self.loaded = False # for lm_head pre-load, TODO: use new way to do lm_head pre-load when layer wise prefill.

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pass

    def load_weight(self, override_key: str | None = None, device: str | None = None):
        if override_key is not None:
            keys = override_key
        else:
            keys = [self.key]

        for key in keys:
            if self.gguf_loader.safetensor_loader is not None:
                # using safetensor_loader
                tensor = self.gguf_loader.safetensor_loader.load_tensor(key+'.weight')
                weight_scale_inv = self.gguf_loader.safetensor_loader.load_tensor(key+'.weight_scale_inv')
                return nn.Parameter(tensor), nn.Parameter(weight_scale_inv)
                
            elif key + ".weight" in self.gguf_loader.tensor_file_map:
                if key + ".bias" in self.gguf_loader.tensor_file_map:
                    tensors = self.load_multi(key, ["weight", "bias"], device=device)
                    tensor = tensors["weight"]
                    bias = tensors["bias"]
                    # self.qtype = GGML_TYPE_QTYPE_MAP[tensorinfo[key + ".weight"]["ggml_type"]]
                    # print(torch.isinf(tensor).any(), torch.isinf(bias).any())
                    return nn.Parameter(tensor), nn.Parameter(bias)
                else:
                    tensors = self.load_multi(key, ["weight"], device=device)
                    tensor = tensors["weight"]
                    # self.qtype = GGML_TYPE_QTYPE_MAP[tensorinfo[key + ".weight"]["ggml_type"]]
                    return nn.Parameter(tensor)
            else:
                raise FileNotFoundError(f"Weight file not found for key {key}")

    def load_multi(self, key: str, keys: list[str], device: str = "cpu"):
        tensors = {}
        for k in keys:
            tensors[k] = self.gguf_loader.load_gguf_tensor(key + "." + k, device=device)
        return tensors

    @abstractmethod
    def load(self, w: dict | nn.Parameter | tuple | None = None, device: str|None = "cuda"):
        pass

    @abstractmethod
    def unload(self):
        pass

    def __call__(self, *args, **kwds):
        return self.forward(*args, **kwds)

class KLinearTorch(KLinearBase):
    def __init__(
        self,
        key: str,
        gguf_loader: GGUFLoader,
        config: PretrainedConfig,
        orig_module: nn.Module = None,
        device: str = "cuda",
        **kwargs,
    ):
        super().__init__(key, gguf_loader, config, orig_module, device, **kwargs)
        self.has_bias = False
        self.dtype = torch.get_default_dtype()
        self.weight = None
        self.has_bias = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        out_device = x.device
        # TODO: support CUDA Graph when using cpu, but CPUInfer is recommended.
        x = x.to(device=self.device, dtype=self.dtype)
        x = x @ self.weight
        if self.has_bias:
            x = x + self.bias
        x = x.to(dtype=dtype, device=out_device)
        return x

    def load(self, w: dict | nn.Parameter | tuple | None = None, device: str|None = None):
        if self.loaded: return
        if device is None: device = self.device
        if w is None: w = self.load_weight(device=device)
        # else: self.out_features = w.shape[0], self.in_features = w.shape[1]
        
        if isinstance(w, nn.Parameter):
            try:
                self.weight = w.to(dtype=self.dtype).view(self.out_features, self.in_features).T
            except: 
                self.weight = w.to(dtype=self.dtype).T
            self.has_bias = False
        elif isinstance(w, tuple):
            try:
                self.weight = w[0].to(dtype=self.dtype).view(self.out_features, self.in_features).T
            except:
                self.weight = w[0].to(dtype=self.dtype).T
            self.bias = w[1].to(dtype=self.dtype)
            self.has_bias = True
        else:
            raise ValueError("Invalid weight type")
        # self.linear = self.linear.to(device)
        self.weight = self.weight.to(device)
        if self.has_bias:
            self.bias = self.bias.to(device)
        self.loaded = True

    def unload(self):
        if self.weight is not None:
            self.weight = None
        if self.has_bias:
            self.bias = None


class KLinearQ8(KLinearBase):
    def __init__(
        self,
        key: str,
        gguf_loader: GGUFLoader,
        config: PretrainedConfig,
        orig_module: nn.Module = None,
        device: str = "cuda",
        **kwargs,
    ):
        super().__init__(key, gguf_loader, config, orig_module, device, **kwargs)
        self.has_bias = False
        self.compute_dtype = torch.float32
        self.weight = None
        self.weight_scale = None
        self.weight_zero_point = None
        self.bias = None
        self.loaded = False
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        out_device = x.device
        
        x = x.to(device=self.device, dtype=self.compute_dtype)
        
        # Dequantize the stored weight before matrix multiplication.
        weight_dequant = self._dequantize_weight(self.weight, self.weight_scale, bits=8)
        out = x @ weight_dequant.T
        
        if self.has_bias:
            out = out + self.bias
        
        return out.to(dtype=orig_dtype, device=out_device)
    
    def _dequantize_weight(self, q_matrix, scales, bits=8):
        """
        Dequantize a low-precision matrix back to floating-point
        
        Args:
            q_matrix (torch.Tensor): Quantized int matrix
            scales (torch.Tensor): Scale factors for each column
            bits (int): Quantization bits used (8 or 4)
        
        Returns:
            torch.Tensor: Dequantized floating-point matrix
        """
        # Ensure inputs are torch tensors
        if not isinstance(q_matrix, torch.Tensor):
            q_matrix = torch.tensor(q_matrix, dtype=torch.int8)
        if not isinstance(scales, torch.Tensor):
            scales = torch.tensor(scales, dtype=torch.float32)
        
        # Convert to correct dtype if needed
        if q_matrix.dtype != torch.int8:
            q_matrix = q_matrix.to(torch.int8)
        if scales.dtype != torch.float32:
            scales = scales.to(torch.float32)
        
        # For Q4, ensure the values stay within 4-bit range
        if bits == 4:
            q_matrix = torch.clamp(q_matrix, -7, 7)
        rows, cols = q_matrix.shape
        dequant_matrix = q_matrix.to(torch.float32)
        scales_broadcast = scales.view(1, cols)
        # Apply dequantization to all columns at once using matrix multiplication
        dequant_matrix = dequant_matrix * scales_broadcast
        
        return dequant_matrix

    
    def _quantize_weight(self, matrix, bits=8):
        """
        Quantize a floating-point matrix to lower precision (Q8 or Q4)
        
        Args:
            matrix (torch.Tensor): Input matrix in floating-point format
            bits (int): Quantization bits, either 8 or 4
        
        Returns:
            tuple: (quantized int matrix, scale factors for each column)
        """
        if not isinstance(matrix, torch.Tensor):
            matrix = torch.tensor(matrix, dtype=torch.float32)
        
        # Convert to float32 if needed
        if matrix.dtype != torch.float32:
            matrix = matrix.to(torch.float32)
        
        # Get matrix shape
        rows, cols = matrix.shape
        
        # Determine quantization parameters based on bits
        if bits == 8:
            max_int = 127
            qtype = torch.int8
        elif bits == 4:
            max_int = 7
            qtype = torch.int8  # We'll still use int8 storage but limit to 4-bit range, wait for native support
        else:
            raise ValueError("Quantization bits must be either 8 or 4")
       
        scales = torch.zeros(cols, dtype=torch.float32, device=matrix.device)
        
        # Calculate max absolute value for each column
        max_abs_vals, _ = torch.max(torch.abs(matrix), dim=0)
        
        # Handle zero columns (avoid division by zero)
        zero_cols = max_abs_vals == 0
        max_abs_vals[zero_cols] = 1.0
        
        # Calculate scale factors for all columns at once
        scales = max_abs_vals / max_int
        
        # Prepare the scales for broadcasting [1, cols]
        scales_broadcast = scales.view(1, cols)
        
        # Apply quantization to the entire matrix at once
        q_matrix = torch.round(matrix / scales_broadcast).to(qtype)
        
        # For Q4, clamp values to ensure they stay within 4-bit range
        if bits == 4:
            q_matrix = torch.clamp(q_matrix, -max_int, max_int)
        
        return q_matrix, scales
    
    def load(self, w: Union[Dict, nn.Parameter, Tuple, None] = None, device: Optional[str] = None):
        if self.loaded: return
        if device is None: device = self.device 
        if w is None: w = self.load_weight(device=device)
        
        if isinstance(w, nn.Parameter):
            try:
                weight = w.to(dtype=self.compute_dtype).view(self.out_features, self.in_features)
            except:
                weight = w.to(dtype=self.compute_dtype)
            self.has_bias = False
        elif isinstance(w, tuple):
            try:
                weight = w[0].to(dtype=self.compute_dtype).view(self.out_features, self.in_features)
            except:
                weight = w[0].to(dtype=self.compute_dtype)
            self.bias = w[1].to(dtype=self.compute_dtype).to(device)
            self.has_bias = True
        else:
            raise ValueError("Invalid weight type")
        
        self.weight, self.weight_scale = self._quantize_weight(weight, bits=8)
        
        self.weight = self.weight.to(device)
        self.weight_scale = self.weight_scale.to(device)
        
        if self.has_bias:
            self.bias = self.bias.to(device)
            
        self.loaded = True
    
    def unload(self):
        self.weight = None
        self.weight_scale = None
        self.weight_zero_point = None
        self._orig_weight = None
        
        if self.has_bias:
            self.bias = None
            
        self.loaded = False


class KLinearFP8(KLinearBase):
    # this kernel requires special handling for weight
    # Please load the weight file downloaded from KVCache.AI
    has_bias: bool
    weight: torch.Tensor
    bias: torch.Tensor
    def __init__(
        self,
        key: str,
        gguf_loader: GGUFLoader,
        config: PretrainedConfig,
        orig_module: nn.Module = None,
        device: str = "cuda",
        block_size: int = 128,
        **kwargs,
    ):
        super().__init__(key, gguf_loader, config, orig_module, device, **kwargs)
        self.has_bias = False
        self.dtype = torch.get_default_dtype()
        self.block_size = block_size
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device)
        orig_dtype = x.dtype        
        x_quantized, scale_x = act_quant(x, self.block_size)
        y = fp8_gemm(x_quantized, scale_x, self.weight, self.weight_scale_inv)
        return y.to(dtype=orig_dtype)
    
    def load(self, w: dict | nn.Parameter | tuple | None = None, device: str|None = None):
        if device is None: device = self.device
        if w is None: 
            w = self.load_weight(device=device) 
        ### TODO fit weight_inv format
        if isinstance(w, tuple):
            self.weight = w[0].to(device)
            self.weight_scale_inv = w[1].to(device)
            self.has_bias = False
        else:
            raise ValueError("Invalid weight type")
        self.weight = self.weight.to(device)
        if self.has_bias:
            self.bias = self.bias.to(device)
        
    def unload(self):
        if self.weight is not None:
            self.weight = None
        if self.has_bias:
            self.bias = None
        
        
class KLinearMarlin(KLinearBase):
    marlin_q_w: torch.Tensor
    marlin_s: torch.Tensor
    g_idx: torch.Tensor
    sort_indices: torch.Tensor
    has_bias: bool
    def __init__(
        self,
        key: str,
        gguf_loader: GGUFLoader,
        config: PretrainedConfig,
        orig_module: nn.Module = None,
        device: str = "cuda",
        num_bits: int = 4,  # 4-bit/8-bit is supported
        group_size: int = 64,  # -1, 32, 64, 128
        act_order: bool = False,
        is_k_full=True,
        **kwargs,
    ):
        assert device.lower() != "cpu", "Marlin quantized linear only supports GPU device"
        super().__init__(key, gguf_loader, config, orig_module, device, **kwargs)
        self.num_bits = num_bits
        self.group_size = group_size
        self.act_order = act_order
        self.is_k_full = is_k_full
        self.padding = False
        self.orin_in_features = self.in_features
        self.orin_out_features = self.out_features
        if self.in_features%GPTQ_MARLIN_MIN_THREAD_K!=0 or self.out_features%GPTQ_MARLIN_MIN_THREAD_K!=0:
            #print(f"warning!, in_features={in_features} or out_features={out_features} is undivisible by GPTQ_MARLIN_MIN_THREAD_K={GPTQ_MARLIN_MIN_THREAD_K} and GPTQ_MARLIN_MIN_THREAD_N={GPTQ_MARLIN_MIN_THREAD_N}, padding")
            self.padding = True
            self.in_features = (self.in_features+GPTQ_MARLIN_MIN_THREAD_K-1)//GPTQ_MARLIN_MIN_THREAD_K*GPTQ_MARLIN_MIN_THREAD_K
            self.out_features = (self.out_features+GPTQ_MARLIN_MIN_THREAD_N-1)//GPTQ_MARLIN_MIN_THREAD_N*GPTQ_MARLIN_MIN_THREAD_N
            #print(f"After padding: in_features={in_features}, out_features={out_features}")
        
        self.k = self.in_features
        self.n = self.out_features

    def load(self, w: dict | nn.Parameter | tuple | None = None, device: str|None = None):
        if self.loaded: return
        if device is None: device = self.device
        assert device.lower() != "cpu", "Marlin quantized linear only supports GPU device"
        
        #if self.in_features * self.out_features:
        if w is None:
            # Marlin packing is bit-identical on CPU for the supported
            # symmetric format. Keeping the dequantized source and packing
            # temporaries off CUDA avoids a large model-load memory spike.
            w = self.load_weight(device="cpu")

        if isinstance(w, nn.Parameter):
            # pad weight
            weight = w.view(self.orin_out_features, self.orin_in_features).T
            self.has_bias = False
        elif isinstance(w, tuple):
            w = list(w)
            weight = w[0].view(self.orin_out_features, self.orin_in_features).T
            self.bias = w[1]
            self.has_bias = True
        else:
            raise ValueError("Invalid weight type")
        if self.has_bias:
            self.bias = self.bias.to(device)
            
        if self.padding:
            padded_weight = torch.zeros(
                self.in_features,
                self.out_features,
                device=weight.device,
                dtype=weight.dtype,
            )
            padded_weight[:self.orin_in_features, :self.orin_out_features] = weight
            weight = padded_weight

        # Pack Marlin linear
        marlin_q_w, marlin_s, g_idx, sort_indices, _ = marlin_quantize(
            weight, self.num_bits, self.group_size, self.act_order
        )
        marlin_q_w = marlin_q_w.to(device)
        marlin_s = marlin_s.to(device)
        g_idx = g_idx.to(device)
        sort_indices = sort_indices.to(device)
        self.workspace = MarlinWorkspace(
            self.out_features, GPTQ_MARLIN_MIN_THREAD_N, GPTQ_MARLIN_MAX_PARALLEL,self.device
        )
        self.weight = marlin_q_w # modeling_xxx.py may use linear.weight
        self.marlin_q_w = marlin_q_w
        self.marlin_s = marlin_s
        self._device_obj = torch.device(device)
        self._marlin_s_cached = None
        self._marlin_s_cached_dtype = None
        self.marlin_q_w_shape = marlin_q_w.shape
        self.marlin_q_w_type = marlin_q_w.dtype
        self.marlin_s_shape = marlin_s.shape
        self.g_idx = g_idx
        self.sort_indices = sort_indices
        self.k = weight.shape[0]
        self.n = weight.shape[1]
        self.loaded = True

    def forward(self, x: torch.Tensor, all_w=None) -> torch.Tensor:
        # Only support input x as BF16 and FP16
        if all_w is not None:
            marlin_q_w = self.restore(all_w)
            marlin_q_w = marlin_q_w.type(self.marlin_q_w_type)
        else:
            marlin_q_w = self.marlin_q_w
        target_device = getattr(self, "_device_obj", None)
        if target_device is None:
            target_device = torch.device(self.device)
            self._device_obj = target_device
        if x.device.type != target_device.type or (
            target_device.index is not None and x.device.index != target_device.index
        ):
            x = x.to(self.device)
        orig_shape = list(x.shape)
        orig_dtype = x.dtype
        x = x.reshape(-1, orig_shape[-1])
        if self.padding:
            padding_input=torch.empty(x.shape[0], self.in_features, device=x.device, dtype=x.dtype)
            padding_input[:,:self.orin_in_features] = x
            x = padding_input
        if self.marlin_s.dtype == x.dtype:
            marlin_s = self.marlin_s
        elif getattr(self, "_marlin_s_cached_dtype", None) == x.dtype:
            marlin_s = self._marlin_s_cached
        else:
            marlin_s = self.marlin_s.to(x.dtype)
            self._marlin_s_cached = marlin_s
            self._marlin_s_cached_dtype = x.dtype
        x = KTransformersOps.gptq_marlin_gemm(
            x,
            marlin_q_w,
            marlin_s,
            self.g_idx,
            self.sort_indices,
            self.workspace.scratch,
            self.num_bits,
            x.shape[0],
            self.n,
            x.shape[-1],
            self.is_k_full,
        )
        if self.padding:
            x = x[:,:self.orin_out_features]
            orig_shape[-1] = self.orin_out_features
        else:
            orig_shape[-1] = self.out_features
        if self.has_bias:
            x = x + self.bias
        x = x.reshape(orig_shape)
        if x.dtype != orig_dtype:
            x = x.to(orig_dtype)
        return x

    def forward_packed_token(
        self,
        x: torch.Tensor,
        packed_q_w: torch.Tensor,
    ) -> torch.Tensor:
        """Run the common one-token, packed-weight expert path."""
        if (
            self.padding
            or self.has_bias
            or x.ndim != 2
            or x.shape[0] != 1
            or x.shape[-1] != self.in_features
        ):
            return self.forward(x, packed_q_w)

        marlin_q_w = packed_q_w.reshape(self.marlin_q_w_shape)
        if marlin_q_w.dtype != self.marlin_q_w_type:
            marlin_q_w = marlin_q_w.to(dtype=self.marlin_q_w_type)
        if self.marlin_s.dtype == x.dtype:
            marlin_s = self.marlin_s
        elif getattr(self, "_marlin_s_cached_dtype", None) == x.dtype:
            marlin_s = self._marlin_s_cached
        else:
            marlin_s = self.marlin_s.to(x.dtype)
            self._marlin_s_cached = marlin_s
            self._marlin_s_cached_dtype = x.dtype

        return KTransformersOps.gptq_marlin_gemm(
            x,
            marlin_q_w,
            marlin_s,
            self.g_idx,
            self.sort_indices,
            self.workspace.scratch,
            self.num_bits,
            1,
            self.n,
            self.k,
            self.is_k_full,
        )

    def make_packed_token_runner(self, packed_q_w: torch.Tensor):
        """Bind immutable Marlin arguments for a resident one-token weight."""
        if self.padding or self.has_bias:
            return lambda x: self.forward_packed_token(x, packed_q_w)

        marlin_q_w = packed_q_w.reshape(self.marlin_q_w_shape)
        if marlin_q_w.dtype != self.marlin_q_w_type:
            marlin_q_w = marlin_q_w.to(dtype=self.marlin_q_w_type)
        expected_dtype = self.dtype
        marlin_s = (
            self.marlin_s
            if self.marlin_s.dtype == expected_dtype
            else self.marlin_s.to(expected_dtype)
        )
        self._marlin_s_cached = marlin_s
        self._marlin_s_cached_dtype = expected_dtype

        gemm = KTransformersOps.gptq_marlin_gemm
        gemm_out = getattr(KTransformersOps, "gptq_marlin_gemm_out", None)
        g_idx = self.g_idx
        sort_indices = self.sort_indices
        scratch = self.workspace.scratch
        num_bits = self.num_bits
        n = self.n
        k = self.k
        is_k_full = self.is_k_full
        fallback = self.forward_packed_token
        output_buffer = None
        input_tmp_buffer = None
        if gemm_out is not None:
            output_buffer = torch.empty(
                (1, n), dtype=expected_dtype, device=marlin_q_w.device
            )
            input_tmp_buffer = torch.empty(
                (1, k), dtype=expected_dtype, device=marlin_q_w.device
            )

        def run(x: torch.Tensor) -> torch.Tensor:
            if (
                x.dtype != expected_dtype
                or x.device != marlin_q_w.device
                or x.ndim != 2
                or x.shape[0] != 1
                or x.shape[1] != k
                or not x.is_contiguous()
            ):
                return fallback(x, packed_q_w)
            if gemm_out is not None:
                return gemm_out(
                    x,
                    marlin_q_w,
                    marlin_s,
                    g_idx,
                    sort_indices,
                    scratch,
                    output_buffer,
                    input_tmp_buffer,
                    num_bits,
                    1,
                    n,
                    k,
                    is_k_full,
                )
            return gemm(
                x,
                marlin_q_w,
                marlin_s,
                g_idx,
                sort_indices,
                scratch,
                num_bits,
                1,
                n,
                k,
                is_k_full,
            )

        return run

    def make_packed_token_mlp_runner(
        self,
        gate_packed_q_w: torch.Tensor,
        up_proj,
        up_packed_q_w: torch.Tensor,
        down_proj,
        down_packed_q_w: torch.Tensor,
    ):
        """Bind a resident one-token SILU MLP to one extension call."""
        runner_type = getattr(KTransformersOps, "GptqMarlinTokenMlpRunner", None)
        if (
            runner_type is None
            or self.padding
            or self.has_bias
            or up_proj.padding
            or up_proj.has_bias
            or down_proj.padding
            or down_proj.has_bias
            or self.k != up_proj.k
            or self.n != up_proj.n
            or down_proj.k != self.n
        ):
            return None

        expected_dtype = self.dtype

        def bind_projection(proj, packed_q_w):
            marlin_q_w = packed_q_w.reshape(proj.marlin_q_w_shape)
            if marlin_q_w.dtype != proj.marlin_q_w_type:
                marlin_q_w = marlin_q_w.to(dtype=proj.marlin_q_w_type)
            marlin_s = (
                proj.marlin_s
                if proj.marlin_s.dtype == expected_dtype
                else proj.marlin_s.to(expected_dtype)
            )
            proj._marlin_s_cached = marlin_s
            proj._marlin_s_cached_dtype = expected_dtype
            return (
                marlin_q_w,
                marlin_s,
                proj.g_idx,
                proj.sort_indices,
                proj.workspace.scratch,
            )

        gate_args = bind_projection(self, gate_packed_q_w)
        up_args = bind_projection(up_proj, up_packed_q_w)
        down_args = bind_projection(down_proj, down_packed_q_w)
        runner = runner_type(
            [*gate_args, *up_args, *down_args],
            self.num_bits,
            up_proj.num_bits,
            down_proj.num_bits,
            self.k,
            self.n,
            down_proj.n,
            self.is_k_full,
            up_proj.is_k_full,
            down_proj.is_k_full,
        )
        expected_device = gate_args[0].device

        def run(x: torch.Tensor, route_weight: torch.Tensor | None = None):
            if (
                x.dtype != expected_dtype
                or x.device != expected_device
                or x.ndim != 2
                or x.shape[0] != 1
                or x.shape[1] != self.k
                or not x.is_contiguous()
            ):
                return None
            if (
                route_weight is not None
                and route_weight.dtype == expected_dtype
                and route_weight.device == expected_device
                and route_weight.numel() == 1
            ):
                return runner.run_scaled(x, route_weight)
            return runner(x)

        def run_pair_scaled(
            other_run,
            x: torch.Tensor,
            route_weight: torch.Tensor,
            other_route_weight: torch.Tensor,
        ):
            other_runner = getattr(other_run, "_marlin_mlp_runner", None)
            if (
                other_runner is None
                or x.dtype != expected_dtype
                or x.device != expected_device
                or x.ndim != 2
                or x.shape[0] != 1
                or x.shape[1] != self.k
                or not x.is_contiguous()
                or route_weight.dtype != expected_dtype
                or route_weight.device != expected_device
                or route_weight.numel() != 1
                or other_route_weight.dtype != expected_dtype
                or other_route_weight.device != expected_device
                or other_route_weight.numel() != 1
            ):
                return None
            return runner.run_pair_scaled(
                x,
                other_runner,
                route_weight,
                other_route_weight,
            )

        run._marlin_mlp_runner = runner
        run.run_pair_scaled = run_pair_scaled
        return run

    def make_packed_qkv_runner(self, key_proj, value_proj):
        """Bind three compatible Marlin projections to one extension call."""
        runner_type = getattr(KTransformersOps, "GptqMarlinTokenQkvRunner", None)
        projections = [self, key_proj, value_proj]
        if (
            runner_type is None
            or any(not proj.loaded or proj.padding or proj.has_bias for proj in projections)
            or any(proj.k != self.k for proj in projections)
            or any(proj.num_bits != self.num_bits for proj in projections)
            or any(proj.group_size != self.group_size for proj in projections)
            or any(proj.act_order != self.act_order for proj in projections)
            or any(proj.is_k_full != self.is_k_full for proj in projections)
            or any(proj.dtype != self.dtype for proj in projections)
        ):
            return None

        qweights = [proj.marlin_q_w for proj in projections]
        scales = [proj.marlin_s for proj in projections]
        if any(weight is None for weight in qweights) or any(
            scale is None for scale in scales
        ):
            return None
        device = qweights[0].device
        if any(weight.device != device for weight in qweights) or any(
            scale.device != device for scale in scales
        ):
            return None

        output_sizes = [proj.n for proj in projections]
        tensors = []
        for proj, qweight, scale in zip(projections, qweights, scales):
            tensors.extend(
                [
                    qweight,
                    scale,
                    proj.g_idx,
                    proj.sort_indices,
                    proj.workspace.scratch,
                ]
            )
        runner = runner_type(
            tensors,
            self.num_bits,
            key_proj.num_bits,
            value_proj.num_bits,
            self.k,
            self.n,
            key_proj.n,
            value_proj.n,
            self.is_k_full,
            key_proj.is_k_full,
            value_proj.is_k_full,
        )
        expected_dtype = self.dtype
        k = self.k

        def run(x: torch.Tensor):
            if (
                x.device != device
                or x.dtype != expected_dtype
                or x.shape[-1] != k
            ):
                return None
            original_shape = list(x.shape)
            flat_x = x.reshape(-1, k)
            if flat_x.shape[0] != 1 or not flat_x.is_contiguous():
                return None
            outputs = runner(flat_x)
            return tuple(
                output.reshape(*original_shape[:-1], output_size)
                for output, output_size in zip(outputs, output_sizes)
            )
        return run

    def unload(self):

        if self.has_bias:
            self.bias = None
        self.marlin_q_w = None
        self.marlin_s = None
        self._device_obj = None
        self._marlin_s_cached = None
        self._marlin_s_cached_dtype = None
        self.g_idx = None
        self.sort_indices = None
        self.workspace = None
        self.marlin_q_w_shape = None
        self.marlin_s_shape = None

    def move(self):
        marlin_q_w = self.marlin_q_w
        self.marlin_q_w = None
        return marlin_q_w

    def export_packed_state(self, qweight: torch.Tensor) -> Dict[str, object]:
        return {
            "qweight": qweight,
            "scales": self.marlin_s,
            "g_idx": self.g_idx,
            "sort_indices": self.sort_indices,
            "metadata": {
                "num_bits": int(self.num_bits),
                "group_size": int(self.group_size),
                "act_order": bool(self.act_order),
                "is_k_full": bool(self.is_k_full),
                "padding": bool(self.padding),
                "in_features": int(self.in_features),
                "out_features": int(self.out_features),
                "original_in_features": int(self.orin_in_features),
                "original_out_features": int(self.orin_out_features),
                "has_bias": bool(self.has_bias),
            },
        }

    def load_packed_state(
        self,
        state: Dict[str, object],
        device: str | None = None,
    ) -> torch.Tensor:
        if device is None:
            device = self.device
        metadata = state["metadata"]
        expected = {
            "num_bits": int(self.num_bits),
            "group_size": int(self.group_size),
            "act_order": bool(self.act_order),
            "is_k_full": bool(self.is_k_full),
            "in_features": int(self.in_features),
            "out_features": int(self.out_features),
        }
        mismatches = [
            key for key, value in expected.items()
            if metadata.get(key) != value
        ]
        if mismatches:
            details = ", ".join(
                f"{key}: expected={expected[key]} actual={metadata.get(key)}"
                for key in mismatches
            )
            raise ValueError(f"Incompatible packed Marlin linear: {details}")

        qweight = state["qweight"].contiguous()
        self.marlin_q_w = None
        self.weight = None
        self.marlin_s = state["scales"].to(device)
        self.g_idx = state["g_idx"].to(device)
        self.sort_indices = state["sort_indices"].to(device)
        self._device_obj = torch.device(device)
        self._marlin_s_cached = None
        self._marlin_s_cached_dtype = None
        self.marlin_q_w_shape = qweight.shape
        self.marlin_q_w_type = qweight.dtype
        self.marlin_s_shape = self.marlin_s.shape
        self.workspace = MarlinWorkspace(
            self.out_features,
            GPTQ_MARLIN_MIN_THREAD_N,
            GPTQ_MARLIN_MAX_PARALLEL,
            device,
        )
        self.has_bias = bool(metadata.get("has_bias", False))
        self.loaded = True
        return qweight

    def restore(self, all_w):
        if all_w is not None:
            marlin_q_w = all_w.reshape(self.marlin_q_w_shape)
        return marlin_q_w

class KLinearCPUInfer(KLinearBase):
    CPU_INFER = None
    def __init__(
        self,
        key: str,
        gguf_loader: GGUFLoader,
        config: PretrainedConfig,
        orig_module: nn.Module = None,
        device: str = "cpu",
        out_device: str = "cuda", # this device mean which device the output should on. TODO: support cpu.
        stride = 16,
        group_max_len = 1024,
        **kwargs,
    ):
        super().__init__(key, gguf_loader, config, orig_module, device, **kwargs)
        if KLinearCPUInfer.CPU_INFER is None:
            KLinearCPUInfer.CPU_INFER = CPUInfer(Config().cpu_infer)
        self.has_bias = False
        self.dtype = torch.get_default_dtype()
        self.w = None
        self.has_bias = False
        self.stride = stride
        self.group_max_len = group_max_len
        self.out_device = out_device

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        origin_shape = x.shape # [batch_size, q_len, hidden_size]
        if origin_shape[1] == 1 and torch.cuda.is_current_stream_capturing():
            out_device = x.device
            self.input_tensor_cpu.copy_(x, non_blocking=True)
            qlen = origin_shape[1]
            KLinearCPUInfer.CPU_INFER.submit_with_cuda_stream(
                torch.cuda.current_stream().cuda_stream,
                self.linear.forward(
                    qlen, 
                    self.input_tensor_cpu.data_ptr(), 
                    self.output_cpu.data_ptr()
                )
            )
            KLinearCPUInfer.CPU_INFER.sync_with_cuda_stream(torch.cuda.current_stream().cuda_stream)
            self.output_gpu.copy_(self.output_cpu, non_blocking=True)
            if self.has_bias:
                self.output_gpu += self.bias
            return self.output_gpu
        else:
            dtype = x.dtype
            out_device = x.device
            x = x.to(device=self.device)
            qlen = origin_shape[1]
            output_shape = (*origin_shape[:-1], self.out_features)
            output = torch.empty(output_shape, device=x.device, dtype=x.dtype)
            KLinearCPUInfer.CPU_INFER.submit(
                self.linear.forward(
                    qlen, 
                    x.data_ptr(), 
                    output.data_ptr()
                )
            )
            KLinearCPUInfer.CPU_INFER.sync()
            if self.has_bias:
                output = output + self.bias
            output = output.to(dtype=dtype, device=out_device)
            return output

    def load(self, w: dict | nn.Parameter | tuple | None = None, device: str|None = None, warmup:bool = True):
        print(f"loading {self.key} to {self.device} using CPUInfer")
        if device is None: device = self.device
        self.load_weights(w=w, device=device)
        if self.bias is not None:
            self.has_bias = True
            self.bias = self.bias.to(device)
            
        weight_ptr = ctypes.addressof(
            ctypes.cast(self.weight.ctypes.data, ctypes.POINTER(ctypes.c_uint64)).contents
        )
        config = cpuinfer_ext.linear.LinearConfig(self.in_features, self.out_features, self.stride, self.group_max_len, weight_ptr, self.weight_type, 30)
        self.linear = cpuinfer_ext.linear.Linear(config)
        
        if warmup:
            KLinearCPUInfer.CPU_INFER.submit(self.linear.warm_up())
            KLinearCPUInfer.CPU_INFER.sync()
        self.input_tensor_cpu = torch.zeros((1, 1, self.in_features), device="cpu", pin_memory=True)
        self.output_cpu = torch.zeros((1, 1, self.out_features), device="cpu", pin_memory=True, dtype=torch.bfloat16)
        self.output_gpu = torch.zeros((1, 1, self.out_features), device=self.out_device)

    def load_weights(self, w: dict | nn.Parameter | tuple | None = None, device: str = "cpu"):
        if self.key + ".weight" in self.gguf_loader.tensor_info:
            if self.key + ".bias" in self.gguf_loader.tensor_file_map:
                self.weight = self.gguf_loader.get_mmap_tensor(self.key + ".weight")
                self.weight_type = self.gguf_loader.tensor_info[self.key + ".weight"]["ggml_type"]
                self.bias = self.gguf_loader.load_gguf_tensor(self.key + ".bias", device=device)
            else:
                self.weight = self.gguf_loader.get_mmap_tensor(self.key + ".weight")
                self.weight_type = self.gguf_loader.tensor_info[self.key + ".weight"]["ggml_type"]
                self.bias = None
        else:
            raise ValueError(f"Linear {self.key} not found in gguf_loader")

    def unload(self):
        if self.w is not None:
            self.w = None
        if self.has_bias:
            self.bias = None        

LINEAR_MAP = {
    "KLinearMarlin": KLinearMarlin,
    "KLinearTorch": KLinearTorch,
    "KLinearCPUInfer": KLinearCPUInfer,
    "KLinearFP8": KLinearFP8,
    "KLinearQ8": KLinearQ8,
}

class KTransformersLinear(BaseInjectedModule, KLinearBase):
    def __init__(
        self,
        key: str,
        gguf_loader: GGUFLoader,
        config: PretrainedConfig,
        orig_module: nn.Module,
        generate_device: str = "cuda",
        generate_op: str| None = "KLinearMarlin",
        prefill_device: str = "cuda",
        prefill_op: str| None = "KLinearTorch",
        **kwargs,
    ):
        BaseInjectedModule.__init__(self, key, gguf_loader, config, orig_module, prefill_device, generate_device, **kwargs)
        KLinearBase.__init__(self, key, gguf_loader, config, orig_module, generate_device, **kwargs)
        # build all the linear operators
        if prefill_op is not None:
            assert prefill_op in LINEAR_MAP, f"linear_type {prefill_op} not supported"
            self.prefill_linear = LINEAR_MAP[prefill_op](key, gguf_loader, config, orig_module, prefill_device, **kwargs)
        else:
            self.prefill_linear = None

        if generate_op is not None:
            assert generate_op in LINEAR_MAP, f"linear_type {generate_op} not supported"
            self.generate_linear = LINEAR_MAP[generate_op](key, gguf_loader, config, orig_module, generate_device, **kwargs)
        else:
            self.generate_linear = None
        self.mode = InferenceState.UNLOAD

    def forward(self, x):
        if self.mode == InferenceState.PREFILL:
            assert self.prefill_linear is not None, "cpu linear is not initialized"
            y = self.prefill_linear.forward(x)
        else:
            assert self.generate_linear is not None, "gpu linear is not initialized"
            y = self.generate_linear.forward(x)
        return y

    def load(self, w: dict | nn.Parameter | tuple | None = None, mode: InferenceState = InferenceState.GENERATE):
        if not mode:
            mode = InferenceState.GENERATE
        # load to device
        if mode == InferenceState.PREFILL:
            self.generate_linear.unload()
            self.prefill_linear.load(w=w)
            self.device = self.prefill_linear.device
            self.weight = self.prefill_linear.weight # modeling_xxx.py may use linear.weight
        elif mode == InferenceState.GENERATE:
            self.prefill_linear.unload()
            self.generate_linear.load(w=w)
            self.device = self.generate_linear.device
            self.weight = self.generate_linear.weight # modeling_xxx.py may use linear.weight
        elif mode == InferenceState.UNLOAD:
            self.prefill_linear.unload()
            self.generate_linear.unload()
            self.device = "cpu"
        else:
            raise ValueError("mode must be either InferenceState.GENERATE, InferenceState.PREFILL or InferenceState.UNLOAD")
        self.mode = mode

    def unload(self):
        if self.prefill_linear is not None:
            self.prefill_linear.unload()
        if self.generate_linear is not None:
            self.generate_linear.unload()
        self.device = self.generate_linear.device

    def set_inference_mode(self, mode: InferenceState):
        if not mode: 
            mode = InferenceState.GENERATE
        if mode == InferenceState.GENERATE:
            self.load(mode=InferenceState.GENERATE)
        elif mode == InferenceState.PREFILL:
            self.load(mode=InferenceState.PREFILL)
        elif mode == InferenceState.UNLOAD:
            self.unload()
        else:
            raise ValueError("mode must be either InferenceState.GENERATE, InferenceState.PREFILL or InferenceState.UNLOAD")
