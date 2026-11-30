#include <metal_stdlib>
#include "../common/dsl.h"
#include "../common/thread_context.h"
#include "../generated/attention.h"
#include "rotated_output.h"

using namespace metal;

#define SIMDGROUPS_PER_GROUP 4
#define ROWS_SHARED_BY_SIMDGROUPS 512

template <typename T, uint BD>
VARIANTS(T, bfloat, float)
VARIANTS(BD, 64, 128, 256, 512)
KERNEL(AttentionMatrixCombine)(
    const device bfloat* partials,
    const device float* partial_maxs,
    const device float* partial_sums,
    device T* output,
    const device T* gate OPTIONAL(has_gate),
    const device T* sinks OPTIONAL(has_sinks),
    const device T* token_sinks OPTIONAL(has_token_sinks),
    const constant uzu::attention::AttnParams& params,
    const constant uint& grouped_rows,
    const constant uint& padded_rows,
    const constant uint& kv_heads,
    const constant uint& num_splits,
    const constant uint& gate_row_stride OPTIONAL(has_gate),
    const constant uint& sink_row_stride OPTIONAL(has_token_sinks),
    const bool has_gate SPECIALIZE,
    const bool has_sinks SPECIALIZE,
    const bool has_token_sinks SPECIALIZE,
    threadgroup float row_partials[SIMDGROUPS_PER_GROUP * BD + SIMDGROUPS_PER_GROUP],
    const uint grouped_row_group GROUPS(
        grouped_rows.div_ceil(if grouped_rows < ROWS_SHARED_BY_SIMDGROUPS { 1 } else { SIMDGROUPS_PER_GROUP })
    ),
    const ThreadContext thread_context,
    const uint kv_head_idx GROUPS(kv_heads),
    const uint thread_index THREADS(SIMDGROUPS_PER_GROUP * METAL_SIMD_SIZE)
) {
  // fill the GPU
  const ushort simdgroups_per_row = grouped_rows < ROWS_SHARED_BY_SIMDGROUPS ? SIMDGROUPS_PER_GROUP : 1;
  const ushort simdgroup = thread_context.simdgroup_index;
  const ushort lane = thread_context.simd_lane_id;
  const uint grouped_row_idx =
      grouped_row_group * (SIMDGROUPS_PER_GROUP / simdgroups_per_row) + simdgroup / simdgroups_per_row;
  if (grouped_row_idx >= grouped_rows) {
    return;
  }
  const uint row = kv_head_idx * padded_rows + grouped_row_idx;
  const uint split_rows = kv_heads * padded_rows;
  const uint q_head_idx = kv_head_idx * params.gqa_factor + grouped_row_idx / params.q_len;

  constexpr ushort VALUES_PER_LANE = BD / METAL_SIMD_SIZE;
  constexpr ushort SPLITS_LOADED_TOGETHER = METAL_SIMD_SIZE / VALUES_PER_LANE;
  float rotated[VALUES_PER_LANE] = {};
  float denominator = 0.0f;
  const device T* sink_source = has_token_sinks ? token_sinks : sinks;
  const uint sink_stride = has_token_sinks ? sink_row_stride : 0u;
  const bool has_any_sinks = has_sinks || has_token_sinks;
  const uint query_position = grouped_row_idx % params.q_len;
  const float sink =
      has_any_sinks ? float(sink_source[query_position * sink_stride + q_head_idx]) * M_LOG2E_F : -INFINITY;
  float global_max = sink;
  for (uint split = lane; split < num_splits; split += METAL_SIMD_SIZE) {
    const uint split_row = split * split_rows + row;
    if (partial_sums[split_row] > 0.0f) {
      global_max = metal::max(global_max, partial_maxs[split_row]);
    }
  }
  global_max = simd_max(global_max);

  const uint simdgroup_split_stride = simdgroups_per_row * split_rows * BD;
  for (uint first_split = simdgroup % simdgroups_per_row; first_split < num_splits;
       first_split += METAL_SIMD_SIZE * simdgroups_per_row) {
    const uint lane_split = first_split + lane * simdgroups_per_row;
    const uint lane_split_row = lane_split * split_rows + row;
    const bool has_keys = lane_split < num_splits && partial_sums[lane_split_row] > 0.0f;
    const float weight = has_keys ? fast::exp2(partial_maxs[lane_split_row] - global_max) : 0.0f;
    const float scaled_sum = has_keys ? weight * partial_sums[lane_split_row] : 0.0f;
    const uint chunk_splits = metal::min(
        (num_splits - first_split + simdgroups_per_row - 1) >> ctz(simdgroups_per_row),
        uint(METAL_SIMD_SIZE)
    );
    const device bfloat* first_split_values = partials + (first_split * split_rows + row) * BD + lane;
    // unrolled by hand: the compiler won't unroll it
    for (uint i = 0; i < chunk_splits; i += SPLITS_LOADED_TOGETHER) {
      float values[SPLITS_LOADED_TOGETHER][VALUES_PER_LANE];
      METAL_PRAGMA_UNROLL
      for (ushort offset = 0; offset < SPLITS_LOADED_TOGETHER; ++offset) {
        // lanes past the chunk: weight 0, load clamped
        const device bfloat* split_values =
            first_split_values + metal::min(i + offset, chunk_splits - 1) * simdgroup_split_stride;
        METAL_PRAGMA_UNROLL
        for (ushort value_index = 0; value_index < VALUES_PER_LANE; ++value_index) {
          values[offset][value_index] = float(split_values[value_index * METAL_SIMD_SIZE]);
        }
      }
      METAL_PRAGMA_UNROLL
      for (ushort offset = 0; offset < SPLITS_LOADED_TOGETHER; ++offset) {
        const float split_weight = simd_broadcast(weight, i + offset);
        denominator += simd_broadcast(scaled_sum, i + offset);
        METAL_PRAGMA_UNROLL
        for (ushort value_index = 0; value_index < VALUES_PER_LANE; ++value_index) {
          rotated[value_index] += split_weight * values[offset][value_index];
        }
      }
    }
  }

  if (simdgroups_per_row > 1) {
    METAL_PRAGMA_UNROLL
    for (ushort value_index = 0; value_index < VALUES_PER_LANE; ++value_index) {
      row_partials[simdgroup * BD + value_index * METAL_SIMD_SIZE + lane] = rotated[value_index];
    }
    row_partials[SIMDGROUPS_PER_GROUP * BD + simdgroup] = denominator;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdgroup != 0) {
      return;
    }
    for (ushort other = 1; other < simdgroups_per_row; ++other) {
      METAL_PRAGMA_UNROLL
      for (ushort value_index = 0; value_index < VALUES_PER_LANE; ++value_index) {
        rotated[value_index] += row_partials[other * BD + value_index * METAL_SIMD_SIZE + lane];
      }
      denominator += row_partials[SIMDGROUPS_PER_GROUP * BD + other];
    }
  }
  store_output_row<T, BD>(
      lane,
      rotated,
      global_max,
      denominator,
      sink_source,
      sink_stride,
      has_any_sinks,
      output,
      gate,
      params,
      kv_head_idx,
      grouped_row_idx,
      gate_row_stride,
      has_gate
  );
}
