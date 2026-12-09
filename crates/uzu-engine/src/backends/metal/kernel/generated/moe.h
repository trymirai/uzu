// Auto-generated from gpu_types/moe - do not edit manually
#pragma once

#include <metal_stdlib>
using namespace metal;

namespace uzu::moe {
enum class MoeExpertFormat : uint32_t {
  MiraiM = 0,
  MiraiS = 1,
  Nvfp4 = 2,
  // Tail-biting trellis experts: `load_tail_biting_projection` in `encodable_block/mlp/moe.rs` has the buffers.
  TailBitingTrellis = 3,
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
  const device int32_t* _Nullable up_output_signs;
  const device int32_t* _Nullable down_input_signs;
  const device int32_t* _Nullable down_output_signs;
  const device int32_t* _Nullable input_signs;
  const device float* _Nullable codebooks;
} MoeWeights;

enum class MoeMatmul : uint32_t {
  Simd = 0,
  SimdMat8x8x8 = 1,
  Mxu16x16x16 = 2,
  Mxu8x16x16 = 3,
};

typedef struct {
  device atomic_float* _Nullable logits;
  device atomic_float* _Nonnull down_accum;
  coherent(device) device uint32_t* _Nullable routed_work;
  coherent(device) device uint32_t* _Nullable grouped_pairs;
  coherent(device) device uint32_t* _Nonnull expert_ids;
  coherent(device) device float* _Nonnull expert_scores;
  coherent(device) device bfloat* _Nonnull hidden_output;
  coherent(device) device bfloat* _Nullable rotated_input;
  coherent(device) device float* _Nullable rotated_input_sums;
  coherent(device) device float* _Nullable hidden_sums;
} MoeScratch;
} // namespace uzu::moe
