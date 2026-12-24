#include <metal_stdlib>
#include "../common/activation_quantization.h"
#include "../common/dsl.h"
#include "../common/gated_act_mul.h"
#include "../common/packed_half_activation.h"
#include "../common/thread_context.h"
#include "../generated/gated_act_mul.h"
#include "../hadamard_transform/hadamard_transform.h"

using namespace metal;
using namespace uzu::activation_type;
using namespace uzu::gated_act_mul;

#define NUM_SIMDGROUPS 4
#define NUM_THREADS NUM_SIMDGROUPS* METAL_SIMD_SIZE
#define TILE_ELEMENTS NUM_THREADS* HADAMARD_VECTOR_SIZE

#define QUANTIZED (ops == GatedActMulOp::Quantize || ops == GatedActMulOp::QuantizeWithGroupSums)
#define EMITS_GROUP_SUMS (ops == GatedActMulOp::QuantizeWithGroupSums)
#define PACKED_HALF (ops == GatedActMulOp::PackHalf)

template <typename T>
VARIANTS(T, float, bfloat)
REQUIRE(!(QUANTIZED || use_hadamard) || gated_dim % hadamard_size == 0)
REQUIRE(!QUANTIZED || gated_dim % activation_scale_group_size == 0)
REQUIRE(!PACKED_HALF || batch_dim <= 8)
REQUIRE(!(EMITS_GROUP_SUMS || PACKED_HALF) || gated_dim % sum_group_size == 0)
PUBLIC KERNEL(GatedActMul) (
    const device T* act_operand,
    const device T* value_operand OPTIONAL(!interleaved),
    device T* fp_out OPTIONAL(!QUANTIZED && !PACKED_HALF),
    device int8_t* q_out OPTIONAL(QUANTIZED),
    device float* scales_out OPTIONAL(QUANTIZED),
    device int32_t* group_sums_out OPTIONAL(EMITS_GROUP_SUMS),
    const device uint* hadamard_factors OPTIONAL(use_hadamard),
    const constant uint& gated_dim,
    const constant uint& batch_dim,
    const constant uint& value_offset,
    const constant uint& value_row_stride,
    const constant float& activation_alpha OPTIONAL(custom_activation_alpha),
    const constant float& gate_clip_min OPTIONAL(clip_gate),
    const constant float& gate_clip_max OPTIONAL(clip_gate),
    const constant float& value_clip_min OPTIONAL(clip_value),
    const constant float& value_clip_max OPTIONAL(clip_value),
    device uint* packed_half_out OPTIONAL(PACKED_HALF),
    const GatedActMulOp ops SPECIALIZE,
    const bool grouped_by_weight_nibble SPECIALIZE,
    const bool interleaved SPECIALIZE,
    const bool use_hadamard SPECIALIZE,
    const uint hadamard_size SPECIALIZE,
    const uint activation_scale_group_size SPECIALIZE,
    const uint sum_group_size SPECIALIZE,
    const uint weight_bits SPECIALIZE,
    const bool custom_activation_alpha SPECIALIZE,
    const bool clip_gate SPECIALIZE,
    const bool clip_value SPECIALIZE,
    const ActivationType act_type SPECIALIZE,
    uint activation_tile_index GROUPS(gated_dim.div_ceil(TILE_ELEMENTS)),
    uint batch_idx GROUPS(batch_dim),
    uint thread_index THREADS(NUM_THREADS),
    const ThreadContext thread_context
) {
  const uint first_index = activation_tile_index * TILE_ELEMENTS + thread_index * hadamard::VECTOR_SIZE;
  const ushort lane_index = thread_context.simd_lane_id;
  const uint valid_count =
      first_index < gated_dim ? min(static_cast<uint>(hadamard::VECTOR_SIZE), gated_dim - first_index) : 0u;
  const bool use_vector_io = valid_count == hadamard::VECTOR_SIZE;

  vec<T, hadamard::VECTOR_SIZE> value = static_cast<T>(0);
  vec<T, hadamard::VECTOR_SIZE> gate = static_cast<T>(0);
  {
    const device T* value_row;
    const device T* gate_row;
    if (interleaved) {
      value_row = act_operand + batch_idx * (2 * gated_dim);
      gate_row = value_row + gated_dim;
    } else {
      value_row = value_operand + batch_idx * value_row_stride + value_offset;
      gate_row = act_operand + batch_idx * gated_dim;
    }
    if (use_vector_io) {
      value = load_vec4(value_row + first_index);
      gate = load_vec4(gate_row + first_index);
    } else {
      for (uint index = 0; index < valid_count; ++index) {
        value[index] = value_row[first_index + index];
        gate[index] = gate_row[first_index + index];
      }
    }
  }
  if (clip_gate) {
    gate = vec<T, hadamard::VECTOR_SIZE>(clamp(float4(gate), gate_clip_min, gate_clip_max));
  }
  if (clip_value) {
    value = vec<T, hadamard::VECTOR_SIZE>(clamp(float4(value), value_clip_min, value_clip_max));
  }

  const bool hadamard = QUANTIZED || use_hadamard;
  const bool block_in_bounds = (first_index / hadamard_size + 1) * hadamard_size <= gated_dim;
  float4 results = 0.0f;
  METAL_PRAGMA_UNROLL
  for (uint index = 0; index < hadamard::VECTOR_SIZE; ++index) {
    if (index < valid_count && (!hadamard || block_in_bounds)) {
      const float alpha = custom_activation_alpha ? activation_alpha : 1.0f;
      results[index] = gated_act_mul(value[index], gate[index], act_type, alpha);
    }
  }
  if (hadamard) {
    if (block_in_bounds) {
      results = hadamard::apply_signs(results, hadamard_factors, first_index);
    }
    results = hadamard::simdgroup_transform_vector(lane_index, results, hadamard_size);
  }

  if (!QUANTIZED && !PACKED_HALF) {
    device T* out_row = fp_out + batch_idx * gated_dim;
    if (use_vector_io) {
      store_vec4(out_row + first_index, results);
    } else {
      for (uint index = 0; index < valid_count; ++index) {
        out_row[first_index + index] = static_cast<T>(results[index]);
      }
    }
    return;
  }

  if (PACKED_HALF) {
    if (valid_count > 0) {
      store_packed_half(results, lane_index, first_index, batch_idx, sum_group_size, weight_bits, packed_half_out);
    }
    return;
  }

  store_quantized_activation_vector(
      results,
      lane_index,
      valid_count > 0,
      first_index,
      gated_dim,
      batch_idx,
      activation_scale_group_size,
      grouped_by_weight_nibble,
      EMITS_GROUP_SUMS,
      sum_group_size,
      q_out,
      scales_out,
      group_sums_out
  );
}
