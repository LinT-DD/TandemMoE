/**
 * @Description  :  
 * @Author       : Azure
 * @Date         : 2024-07-22 09:27:55
 * @Version      : 1.0.0
 * @LastEditors  : Azure 
 * @LastEditTime : 2024-07-26 08:35:00
 * @Copyright (c) 2024 by KVCache.AI, All Rights Reserved. 
**/
#pragma once

#include <torch/library.h>
#include <torch/extension.h>
#include <torch/torch.h>
#include <vector>

torch::Tensor gptq_marlin_gemm(torch::Tensor& a, torch::Tensor& b_q_weight,
                               torch::Tensor& b_scales, torch::Tensor& g_idx,
                               torch::Tensor& perm, torch::Tensor& workspace,
                               int64_t num_bits, int64_t size_m, int64_t size_n,
                               int64_t size_k, bool is_k_full);

torch::Tensor gptq_marlin_gemm_out(
    torch::Tensor& a, torch::Tensor& b_q_weight, torch::Tensor& b_scales,
    torch::Tensor& g_idx, torch::Tensor& perm, torch::Tensor& workspace,
    torch::Tensor& c, torch::Tensor& a_tmp, int64_t num_bits, int64_t size_m,
    int64_t size_n, int64_t size_k, bool is_k_full);

class GptqMarlinTokenQkvRunner {
 public:
  GptqMarlinTokenQkvRunner(
      std::vector<torch::Tensor> tensors, int64_t query_num_bits,
      int64_t key_num_bits, int64_t value_num_bits, int64_t input_size,
      int64_t query_size, int64_t key_size, int64_t value_size,
      bool query_is_k_full, bool key_is_k_full, bool value_is_k_full);

  std::vector<torch::Tensor> run(torch::Tensor a);

 private:
  std::vector<torch::Tensor> tensors_;
  torch::Tensor query_output_;
  torch::Tensor key_output_;
  torch::Tensor value_output_;
  torch::Tensor query_tmp_;
  torch::Tensor key_tmp_;
  torch::Tensor value_tmp_;
  int64_t query_num_bits_;
  int64_t key_num_bits_;
  int64_t value_num_bits_;
  int64_t input_size_;
  int64_t query_size_;
  int64_t key_size_;
  int64_t value_size_;
  bool query_is_k_full_;
  bool key_is_k_full_;
  bool value_is_k_full_;
};

class GptqMarlinTokenMlpRunner {
 public:
  GptqMarlinTokenMlpRunner(
      std::vector<torch::Tensor> tensors, int64_t gate_num_bits,
      int64_t up_num_bits, int64_t down_num_bits, int64_t hidden_size,
      int64_t intermediate_size, int64_t output_size, bool gate_is_k_full,
      bool up_is_k_full, bool down_is_k_full);

  torch::Tensor run(torch::Tensor a);
  torch::Tensor run_scaled(torch::Tensor a, torch::Tensor route_weight);
  torch::Tensor run_pair_scaled(
      torch::Tensor a, GptqMarlinTokenMlpRunner& other,
      torch::Tensor route_weight, torch::Tensor other_route_weight);

 private:
  std::vector<torch::Tensor> tensors_;
  torch::Tensor gate_output_;
  torch::Tensor up_output_;
  torch::Tensor output_;
  torch::Tensor input_tmp_;
  torch::Tensor down_tmp_;
  int64_t gate_num_bits_;
  int64_t up_num_bits_;
  int64_t down_num_bits_;
  int64_t hidden_size_;
  int64_t intermediate_size_;
  int64_t output_size_;
  bool gate_is_k_full_;
  bool up_is_k_full_;
  bool down_is_k_full_;
};

// torch::Tensor gptq_marlin_repack(torch::Tensor& b_q_weight, torch::Tensor& perm,
//                                  int64_t size_k, int64_t size_n,
//                                  int64_t num_bits);
