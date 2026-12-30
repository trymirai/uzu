// Auto-generated from gpu_types/moe - do not edit manually
#pragma once

#include <metal_stdlib>
using namespace metal;

namespace uzu::moe {
typedef struct {
  uint32_t code_offset_words;
  uint32_t bits;
  float center;
  float code_scale;
} MoeTailBitingExpert;

enum class MoeExpertFormat : uint32_t {
  MiraiM = 0,
  MiraiS = 1,
  Nvfp4 = 2,
};

enum class MoeRoutingMode : uint32_t {
  Softmax = 0,
  Sigmoid = 1,
  SigmoidBiasGating = 2,
  SigmoidBiasWeights = 3,
  SigmoidBiasBoth = 4,
};

typedef struct {
  const device bfloat* _Nonnull router_weights;
  const device bfloat* _Nullable router_bias;
  const device float* _Nullable expert_bias;
  const device bfloat* _Nullable gate_weights;
  const device uint8_t* _Nonnull routed_up_weights;
  const device uint8_t* _Nonnull routed_up_scales;
  const device uint8_t* _Nullable routed_up_zero_points;
  const device float* _Nullable routed_up_global_scales;
  const device uint8_t* _Nonnull routed_down_weights;
  const device uint8_t* _Nonnull routed_down_scales;
  const device uint8_t* _Nullable routed_down_zero_points;
  const device float* _Nullable routed_down_global_scales;
  const device uint8_t* _Nullable shared_up_weights;
  const device uint8_t* _Nullable shared_up_scales;
  const device uint8_t* _Nullable shared_up_zero_points;
  const device float* _Nullable shared_up_global_scales;
  const device uint8_t* _Nullable shared_down_weights;
  const device uint8_t* _Nullable shared_down_scales;
  const device uint8_t* _Nullable shared_down_zero_points;
  const device float* _Nullable shared_down_global_scales;
  const device uint32_t* _Nullable up_input_signs;
  const device uint32_t* _Nullable up_output_signs;
  const device uint32_t* _Nullable down_input_signs;
  const device uint32_t* _Nullable down_output_signs;
} MoeWeights;

typedef struct {
  // One row of logits per router split and token.
  coherent(device) device float* _Nonnull logits;
  // One projection per (token, slot). The weighted sum is computed in FP32.
  coherent(device) device bfloat* _Nonnull contributions;
  // One batch-sized row of (token, slot) pairs per routed expert, then the active expert IDs.
  coherent(device) device uint32_t* _Nonnull routes;
  coherent(device) device uint32_t* _Nonnull expert_ids;
  coherent(device) device float* _Nonnull expert_scores;
  // [batch, active experts, hidden dim] INT8 for MiraiS on MXU, BF16 otherwise.
  coherent(device) device void* _Nonnull hidden_output;
  coherent(device) device uint8_t* _Nullable rotated_input;
  coherent(device) device float* _Nullable input_scales;
  coherent(device) device float* _Nullable hidden_scales;
  coherent(device) device bfloat* _Nullable up_gate_tmp;
} MoeScratch;
} // namespace uzu::moe
