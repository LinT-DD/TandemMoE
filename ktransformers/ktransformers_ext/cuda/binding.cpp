/**
 * @Description  :
 * @Author       : Azure-Tang, Boxin Zhang
 * @Date         : 2024-07-25 13:38:30
 * @Version      : 0.2.2
 * @Copyright (c) 2024 by KVCache.AI, All Rights Reserved.
**/

#include "custom_gguf/ops.h"
#ifdef KTRANSFORMERS_USE_CUDA
#include "gptq_marlin/ops.h"
#endif
// Python bindings
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/library.h>
#include <torch/extension.h>
#include <torch/torch.h>
// namespace py = pybind11;

PYBIND11_MODULE(KTransformersOps, m) {

    m.def("dequantize_q8_0", [](const intptr_t data, int num_bytes, int blk_size, const int ele_per_blk, torch::Device device, py::object target_dtype) {
        torch::Dtype dtype = torch::python::detail::py_object_to_dtype(target_dtype);
        return dequantize_q8_0((int8_t*)data, num_bytes, blk_size, ele_per_blk, device, dtype);
        }, "Function to dequantize q8_0 data.",
        py::arg("data"), py::arg("num_bytes"), py::arg("blk_size"), py::arg("ele_per_blk"), py::arg("device"), py::arg("target_dtype"));

    m.def("dequantize_q6_k", [](const intptr_t data, int num_bytes, int blk_size, const int ele_per_blk, torch::Device device, py::object target_dtype) {
        torch::Dtype dtype = torch::python::detail::py_object_to_dtype(target_dtype);
        return dequantize_q6_k((int8_t*)data, num_bytes, blk_size, ele_per_blk, device, dtype);
        }, "Function to dequantize q6_k data.",
        py::arg("data"), py::arg("num_bytes"), py::arg("blk_size"), py::arg("ele_per_blk"), py::arg("device"), py::arg("target_dtype"));

    m.def("dequantize_q5_k", [](const intptr_t data, int num_bytes, int blk_size, const int ele_per_blk, torch::Device device, py::object target_dtype) {
        torch::Dtype dtype = torch::python::detail::py_object_to_dtype(target_dtype);
        return dequantize_q5_k((int8_t*)data, num_bytes, blk_size, ele_per_blk, device, dtype);
        }, "Function to dequantize q5_k data.",
        py::arg("data"), py::arg("num_bytes"), py::arg("blk_size"), py::arg("ele_per_blk"), py::arg("device"), py::arg("target_dtype"));

    m.def("dequantize_q4_k", [](const intptr_t data, int num_bytes, int blk_size, const int ele_per_blk, torch::Device device, py::object target_dtype) {
        torch::Dtype dtype = torch::python::detail::py_object_to_dtype(target_dtype);
        return dequantize_q4_k((int8_t*)data, num_bytes, blk_size, ele_per_blk, device, dtype);
        }, "Function to dequantize q4_k data.",
        py::arg("data"), py::arg("num_bytes"), py::arg("blk_size"), py::arg("ele_per_blk"), py::arg("device"), py::arg("target_dtype"));

    m.def("dequantize_q3_k", [](const intptr_t data, int num_bytes, int blk_size, const int ele_per_blk, torch::Device device, py::object target_dtype) {
        torch::Dtype dtype = torch::python::detail::py_object_to_dtype(target_dtype);
        return dequantize_q3_k((int8_t*)data, num_bytes, blk_size, ele_per_blk, device, dtype);
        }, "Function to dequantize q3_k data.",
        py::arg("data"), py::arg("num_bytes"), py::arg("blk_size"), py::arg("ele_per_blk"), py::arg("device"), py::arg("target_dtype"));

    m.def("dequantize_q2_k", [](const intptr_t data, int num_bytes, int blk_size, const int ele_per_blk, torch::Device device, py::object target_dtype) {
        torch::Dtype dtype = torch::python::detail::py_object_to_dtype(target_dtype);
        return dequantize_q2_k((int8_t*)data, num_bytes, blk_size, ele_per_blk, device, dtype);
        }, "Function to dequantize q2_k data.",
        py::arg("data"), py::arg("num_bytes"), py::arg("blk_size"), py::arg("ele_per_blk"), py::arg("device"), py::arg("target_dtype"));

    m.def("dequantize_iq4_xs", [](const intptr_t data, int num_bytes, int blk_size, const int ele_per_blk, torch::Device device, py::object target_dtype) {
        torch::Dtype dtype = torch::python::detail::py_object_to_dtype(target_dtype);
        return dequantize_iq4_xs((int8_t*)data, num_bytes, blk_size, ele_per_blk, device, dtype);
        }, "Function to dequantize iq4_xs data.",
        py::arg("data"), py::arg("num_bytes"), py::arg("blk_size"), py::arg("ele_per_blk"), py::arg("device"), py::arg("target_dtype"));

#ifdef KTRANSFORMERS_USE_CUDA
    m.def("gptq_marlin_gemm", &gptq_marlin_gemm, "Function to perform GEMM using Marlin quantization.",
        py::arg("a"), py::arg("b_q_weight"), py::arg("b_scales"), py::arg("g_idx"),
        py::arg("perm"), py::arg("workspace"), py::arg("num_bits"), py::arg("size_m"),
        py::arg("size_n"), py::arg("size_k"), py::arg("is_k_full"));
    m.def("gptq_marlin_gemm_out", &gptq_marlin_gemm_out,
        "Function to perform GEMM using Marlin quantization and caller-owned buffers.",
        py::arg("a"), py::arg("b_q_weight"), py::arg("b_scales"), py::arg("g_idx"),
        py::arg("perm"), py::arg("workspace"), py::arg("c"), py::arg("a_tmp"),
        py::arg("num_bits"), py::arg("size_m"), py::arg("size_n"),
        py::arg("size_k"), py::arg("is_k_full"));
    py::class_<GptqMarlinTokenQkvRunner>(m, "GptqMarlinTokenQkvRunner")
        .def(py::init<std::vector<torch::Tensor>, int64_t, int64_t, int64_t,
                      int64_t, int64_t, int64_t, int64_t, bool, bool, bool>(),
             py::arg("tensors"), py::arg("query_num_bits"),
             py::arg("key_num_bits"), py::arg("value_num_bits"),
             py::arg("input_size"), py::arg("query_size"),
             py::arg("key_size"), py::arg("value_size"),
             py::arg("query_is_k_full"), py::arg("key_is_k_full"),
             py::arg("value_is_k_full"))
        .def("__call__", &GptqMarlinTokenQkvRunner::run, py::arg("a"));
    py::class_<GptqMarlinTokenMlpRunner>(m, "GptqMarlinTokenMlpRunner")
        .def(py::init<std::vector<torch::Tensor>, int64_t, int64_t, int64_t,
                      int64_t, int64_t, int64_t, bool, bool, bool>(),
             py::arg("tensors"), py::arg("gate_num_bits"),
             py::arg("up_num_bits"), py::arg("down_num_bits"),
             py::arg("hidden_size"), py::arg("intermediate_size"),
             py::arg("output_size"), py::arg("gate_is_k_full"),
             py::arg("up_is_k_full"), py::arg("down_is_k_full"))
        .def("__call__", &GptqMarlinTokenMlpRunner::run, py::arg("a"))
        .def("run_scaled", &GptqMarlinTokenMlpRunner::run_scaled,
             py::arg("a"), py::arg("route_weight"))
        .def("run_pair_scaled", &GptqMarlinTokenMlpRunner::run_pair_scaled,
             py::arg("a"), py::arg("other"), py::arg("route_weight"),
             py::arg("other_route_weight"));
#endif
}
