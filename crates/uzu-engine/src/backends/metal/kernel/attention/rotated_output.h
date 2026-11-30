#pragma once

#include "../common/sigmoid.h"
#include "../generated/attention.h"
#include "../hadamard_transform/hadamard_transform.h"
#include "kv_layout.h"

// Sink (per head when `sink_row_stride` is 0), single divide, inverse Hadamard + sign, gate, store.
template <typename T, ushort HEAD_DIM>
METAL_FUNC void store_output_row(
    const ushort lane,
    thread float* rotated,
    const float row_max,
    const float denominator,
    const device T* sinks,
    const uint sink_row_stride,
    const bool has_sinks,
    device T* output,
    const device T* gate,
    const constant uzu::attention::AttnParams& params,
    const uint kv_head_index,
    const uint grouped_row,
    const uint gate_row_stride,
    const bool has_gate
) {
  constexpr ushort VALUES_PER_LANE = HEAD_DIM / METAL_SIMD_SIZE;
  const uint head_in_group = grouped_row / params.q_len;
  const uint query_position = grouped_row - head_in_group * params.q_len;
  const uint q_head_index = kv_head_index * params.gqa_factor + head_in_group;
  device T* output_row =
      output + size_t(q_head_index) * params.o_strides[1] + size_t(query_position) * params.o_strides[2];
  const device T* gate_row = gate + query_position * gate_row_stride + q_head_index * HEAD_DIM;
  const float sink_term =
      has_sinks ? fast::exp2(float(sinks[query_position * sink_row_stride + q_head_index]) * M_LOG2E_F - row_max)
                : 0.0f;
  const float inverse_denominator = denominator > 0.0f ? 1.0f / (denominator + sink_term) : 0.0f;
  METAL_PRAGMA_UNROLL
  for (ushort value_index = 0; value_index < VALUES_PER_LANE; ++value_index) {
    rotated[value_index] *= inverse_denominator;
  }
  hadamard::simdgroup_transform<VALUES_PER_LANE, METAL_SIMD_SIZE>(lane, rotated);
  METAL_PRAGMA_UNROLL
  for (ushort value_index = 0; value_index < VALUES_PER_LANE; ++value_index) {
    const uint channel = value_index * METAL_SIMD_SIZE + lane;
    T result = static_cast<T>(rotated[value_index] * uzu::kv_layout::rotation_sign(channel));
    if (has_gate) {
      result = static_cast<T>(sigmoid_gate(float(result), float(gate_row[channel])));
    }
    output_row[channel] = result;
  }
}
