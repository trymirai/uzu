#pragma once

#include "../common/sigmoid.h"
#include "../generated/attention.h"
#include "../hadamard_transform/hadamard_transform.h"
#include "kv_layout.h"

// Sink, single divide, inverse Hadamard + sign, gate, store.
template <typename T, ushort HEAD_DIM>
METAL_FUNC void store_output_row(
    const ushort lane,
    thread float* rotated,
    const float row_max,
    const float denominator,
    const device T* sinks,
    const bool has_sinks,
    device T* output,
    const device T* gate,
    const constant uzu::attention::AttnParams& params,
    const uint kv_head_index,
    const uint grouped_row,
    const uint gate_row_stride,
    const bool has_gate,
    thread const float* gate_values = nullptr
) {
  constexpr ushort VALUES_PER_LANE = HEAD_DIM / METAL_SIMD_SIZE;
  const uint head_in_group = grouped_row / params.q_len;
  const uint query_position = grouped_row - head_in_group * params.q_len;
  const uint q_head_index = kv_head_index * params.gqa_factor + head_in_group;
  device T* output_row =
      output + size_t(q_head_index) * params.o_strides[1] + size_t(query_position) * params.o_strides[2];
  const device T* gate_row = gate + query_position * gate_row_stride + q_head_index * HEAD_DIM;
  const float sink_term = has_sinks ? fast::exp2(float(sinks[q_head_index]) * M_LOG2E_F - row_max) : 0.0f;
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
      result = static_cast<T>(
          sigmoid_gate(float(result), gate_values ? gate_values[value_index] : float(gate_row[channel]))
      );
    }
    output_row[channel] = result;
  }
}

// The gate values of the lanes that store an output row (the first simdgroup), loaded ahead of the row's data.
template <typename T, uint BD>
METAL_FUNC void load_gate_values(
    const device T* gate,
    const constant uzu::attention::AttnParams& params,
    const uint gate_row_stride,
    const uint kv_head_idx,
    const uint grouped_row_idx,
    const uint thread_index,
    thread float* gate_values
) {
  const uint head_in_group = grouped_row_idx / params.q_len;
  const device T* gate_row = gate + (grouped_row_idx - head_in_group * params.q_len) * gate_row_stride +
                             (kv_head_idx * params.gqa_factor + head_in_group) * BD;
  if (thread_index < METAL_SIMD_SIZE) {
    METAL_PRAGMA_UNROLL
    for (ushort value_index = 0; value_index < BD / METAL_SIMD_SIZE; ++value_index) {
      gate_values[value_index] = float(gate_row[value_index * METAL_SIMD_SIZE + thread_index]);
    }
  }
}

// Every split's statistics and values are loaded in one round. A lane owns the split of its index and broadcasts its
// weight, so the only threadgroup barrier left hands the numerators to the first simdgroup.
template <typename T, uint BD, uint THREADS, typename Values, typename Statistics>
METAL_FUNC void combine_row_splits(
    Values partials,
    Statistics partial_maxs,
    Statistics partial_sums,
    device T* output,
    const device T* sinks,
    const constant uzu::attention::AttnParams& params,
    const uint padded_rows,
    const uint kv_heads,
    const uint num_splits,
    const bool has_gate,
    const bool has_sinks,
    threadgroup float* rotation,
    const uint grouped_row_idx,
    const uint kv_head_idx,
    const uint thread_index,
    thread const float* gate_values
) {
  const size_t row = size_t(kv_head_idx) * padded_rows + grouped_row_idx;
  const uint split_rows = kv_heads * padded_rows;
  const uint q_head_idx = kv_head_idx * params.gqa_factor + grouped_row_idx / params.q_len;
  const uint lane = thread_index % METAL_SIMD_SIZE;
  const uint pair_stride = split_rows * (BD / 2);
  const coherent(device) device bfloat2* pair_row =
      reinterpret_cast<const coherent(device) device bfloat2*>(partials + row * BD) + thread_index;
  bfloat2 loaded[uzu::attention::SPARSE_LAYER_MAX_SPLITS];
  METAL_PRAGMA_UNROLL
  for (uint split = 0; split < uzu::attention::SPARSE_LAYER_MAX_SPLITS; ++split) {
    loaded[split] = pair_row[metal::min(split, num_splits - 1) * pair_stride];
  }
  constexpr ushort VALUES_PER_LANE = BD / METAL_SIMD_SIZE;
  float split_max = -INFINITY;
  float split_sum = 0.0f;
  if (lane < num_splits) {
    split_max = partial_maxs[row + lane * split_rows];
    split_sum = partial_sums[row + lane * split_rows];
  }
  const bool valid = split_sum > 0.0f;
  const float sink = has_sinks ? float(sinks[q_head_idx]) * M_LOG2E_F : -INFINITY;
  const float global_max = metal::max(sink, simd_max(valid ? split_max : -INFINITY));
  const float weight = valid ? fast::exp2(split_max - global_max) : 0.0f;
  const float scaled_denominator = valid ? weight * split_sum : 0.0f;
  float denominator = 0.0f;
  float numerator[2] = {};
  METAL_PRAGMA_UNROLL
  for (uint split = 0; split < uzu::attention::SPARSE_LAYER_MAX_SPLITS; ++split) {
    const float split_weight = simd_broadcast(weight, ushort(split));
    denominator += simd_broadcast(scaled_denominator, ushort(split));
    numerator[0] += split_weight * float(loaded[split].x);
    numerator[1] += split_weight * float(loaded[split].y);
  }
  rotation[2 * thread_index] = numerator[0];
  rotation[2 * thread_index + 1] = numerator[1];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (thread_index >= METAL_SIMD_SIZE) {
    return;
  }
  float rotated[VALUES_PER_LANE];
  METAL_PRAGMA_UNROLL
  for (ushort value_index = 0; value_index < VALUES_PER_LANE; ++value_index) {
    rotated[value_index] = rotation[value_index * METAL_SIMD_SIZE + thread_index];
  }
  store_output_row<T, BD>(
      ushort(thread_index),
      rotated,
      global_max,
      denominator,
      sinks,
      has_sinks,
      output,
      nullptr,
      params,
      kv_head_idx,
      grouped_row_idx,
      0,
      has_gate,
      gate_values
  );
}
