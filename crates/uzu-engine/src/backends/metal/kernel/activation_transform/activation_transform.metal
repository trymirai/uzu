#include <metal_stdlib>
#include "../common/activation_quantization.h"
#include "../common/defines.h"
#include "../common/packed_half_activation.h"
#include "../common/conversion.h"
#include "../common/dsl.h"
#include "../common/thread_context.h"
#include "../generated/activation_transform.h"
#include "../hadamard_transform/hadamard_transform.h"

using namespace metal;
using namespace uzu::activation_transform;

#define NUM_SIMDGROUPS 4
#define NUM_THREADS NUM_SIMDGROUPS* METAL_SIMD_SIZE
#define TILE_ELEMENTS NUM_THREADS* HADAMARD_VECTOR_SIZE

#define QUANTIZED (ops == ActivationTransformOp::Quantize || ops == ActivationTransformOp::QuantizeWithGroupSums)
#define EMITS_GROUP_SUMS (ops == ActivationTransformOp::QuantizeWithGroupSums)
#define PACKED_HALF (ops == ActivationTransformOp::PackHalf)
#define PAIRED_ROWS (ops == ActivationTransformOp::PairRows)

template <typename T, typename BiasT>
VARIANTS(T, float, bfloat)
VARIANTS(BiasT, float, bfloat)
REQUIRE(element_count % HADAMARD_VECTOR_SIZE == 0)
REQUIRE(hadamard_size == 0 || element_count % hadamard_size == 0)
REQUIRE(!QUANTIZED || element_count % activation_scale_group_size == 0)
REQUIRE(!PACKED_HALF || batch_size <= 8)
REQUIRE(!(EMITS_GROUP_SUMS || PACKED_HALF) || element_count % sum_group_size == 0)
PUBLIC KERNEL(ActivationTransform)(
    const device T* input OPTIONAL(!in_place),
    device T* fp_out OPTIONAL(!QUANTIZED && !PACKED_HALF),
    const device BiasT* bias OPTIONAL(has_bias),
    device int8_t* q_out OPTIONAL(QUANTIZED),
    device float* scales_out OPTIONAL(QUANTIZED),
    device int32_t* group_sums_out OPTIONAL(EMITS_GROUP_SUMS),
    const device uint* rht_factors OPTIONAL(hadamard_size != 0),
    constant uint& batch_size,
    constant uint& element_count,
    constant uint& row_stride,
    device uint* packed_half_out OPTIONAL(PACKED_HALF),
    const ActivationTransformOp ops SPECIALIZE,
    const uint hadamard_size SPECIALIZE,
    const bool grouped_by_weight_nibble SPECIALIZE,
    const bool in_place SPECIALIZE,
    const uint activation_scale_group_size SPECIALIZE,
    const uint sum_group_size SPECIALIZE,
    const uint weight_bits SPECIALIZE,
    const bool has_bias SPECIALIZE,
    threadgroup float maxima[NUM_SIMDGROUPS],
    threadgroup int sums[NUM_SIMDGROUPS],
    uint activation_tile_index GROUPS(element_count.div_ceil(activation_scale_group_size.max(TILE_ELEMENTS))),
    uint batch_index GROUPS(batch_size),
    uint thread_index THREADS(NUM_THREADS),
    const ThreadContext thread_context
) {
  if (in_place) {
    input = reinterpret_cast<const device T*>(fp_out);
  }

  const ushort lane_index = thread_context.simd_lane_id;
  const auto transform = [&](uint first) {
    const auto x = load_vec4(input + batch_index * row_stride + first);
    if (hadamard_size == 0)
      return float4(x);
    if (ops == ActivationTransformOp::OutputRht) {
      const float4 values = hadamard::simdgroup_transform_vector(lane_index, float4(x), hadamard_size);
      return float4(hadamard::apply_signs(vec<T, 4>(values), rht_factors, first));
    }
    const float4 values = PACKED_HALF ? hadamard::apply_signs(float4(x), rht_factors, first)
                                      : float4(hadamard::apply_signs(x, rht_factors, first));
    return hadamard::simdgroup_transform_vector(lane_index, values, hadamard_size);
  };

  const uint start = thread_index * hadamard::VECTOR_SIZE;
  if (activation_scale_group_size > METAL_SIMD_SIZE * hadamard::VECTOR_SIZE) {
    constexpr uint TILE = TILE_ELEMENTS;
    const uint tiles = activation_scale_group_size / TILE;
    float scale;
    int sum = 0;
    if (activation_scale_group_size <= 4096) {
      float4 row[4096 / TILE];
      float4 peak = 0;
      for (uint i = 0; i < tiles; ++i) {
        row[i] = transform(start + i * TILE_ELEMENTS);
        peak = max(peak, abs(row[i]));
      }
      const float maximum = reduce_activation_quantization_row_maximum<NUM_SIMDGROUPS>(
          max(max(peak.x, peak.y), max(peak.z, peak.w)),
          maxima,
          thread_context
      );
      scale = isfinite(maximum) && maximum > 0.0f ? maximum / ACTIVATION_QUANT_INT8_MAX : 1.0f;
      for (uint i = 0; i < tiles; ++i) {
        const char4 q = quantize_activation_int8(row[i], scale);
        sum += int(q.x) + q.y + q.z + q.w;
        *reinterpret_cast<device packed_char4*>(
            q_out + size_t(batch_index) * element_count + start + i * TILE_ELEMENTS
        ) = packed_char4(q);
      }
    } else {
      float4 peak = 0;
      for (uint i = 0; i < tiles; ++i) {
        peak = max(peak, abs(transform(start + i * TILE_ELEMENTS)));
      }
      const float maximum = reduce_activation_quantization_row_maximum<NUM_SIMDGROUPS>(
          max(max(peak.x, peak.y), max(peak.z, peak.w)),
          maxima,
          thread_context
      );
      scale = isfinite(maximum) && maximum > 0.0f ? maximum / ACTIVATION_QUANT_INT8_MAX : 1.0f;
      for (uint i = 0; i < tiles; ++i) {
        const char4 q = quantize_activation_int8(transform(start + i * TILE_ELEMENTS), scale);
        sum += int(q.x) + q.y + q.z + q.w;
        *reinterpret_cast<device packed_char4*>(
            q_out + size_t(batch_index) * element_count + start + i * TILE_ELEMENTS
        ) = packed_char4(q);
      }
    }
    const int partial = simd_sum(sum);
    if (lane_index == 0) {
      sums[thread_context.simdgroup_index] = partial;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (thread_index == 0) {
      int total = 0;
      for (uint i = 0; i < NUM_SIMDGROUPS; ++i) {
        total += sums[i];
      }
      scales_out[batch_index] = scale;
      group_sums_out[batch_index] = total;
    }
    return;
  }

  const uint first_index = activation_tile_index * TILE_ELEMENTS + start;
  const bool in_bounds = first_index < element_count;
  const uint element_index = batch_index * row_stride + first_index;
  float4 values = in_bounds ? transform(first_index) : float4(0);
  if (PAIRED_ROWS) {
    static_assert(TILE_ELEMENTS == PAIRED_ROWS_SUM_COLUMNS, "one sum per threadgroup");
    const vec<T, 4> rounded = vec<T, 4>(values);
    if (in_bounds) {
      METAL_PRAGMA_UNROLL
      for (uint i = 0; i < hadamard::VECTOR_SIZE; ++i)
        fp_out[(batch_index / 2 * element_count + first_index + i) * 2 + batch_index % 2] = rounded[i];
    }
    const float partial = simd_sum(dot(float4(rounded), 1.0f));
    if (lane_index == 0)
      maxima[thread_context.simdgroup_index] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (thread_index == 0) {
      const uint tiles = (element_count + PAIRED_ROWS_SUM_COLUMNS - 1) / PAIRED_ROWS_SUM_COLUMNS;
      device float* row_sums = reinterpret_cast<device float*>(fp_out + (batch_size + batch_size % 2) * element_count);
      row_sums[batch_index * tiles + activation_tile_index] = maxima[0] + maxima[1] + maxima[2] + maxima[3];
    }
    return;
  }
  if (!QUANTIZED && !PACKED_HALF) {
    if (in_bounds) {
      if (has_bias) {
        if constexpr (metal::is_same_v<T, bfloat>) {
          values = uzu::bfloat_to_float(vec<bfloat, hadamard::VECTOR_SIZE>(values));
        }
        values += float4(load_vec4(bias + first_index));
      }
      store_vec4(fp_out + element_index, values);
    }
    return;
  }

  if (PACKED_HALF) {
    if (in_bounds) {
      store_packed_half(values, lane_index, first_index, batch_index, sum_group_size, weight_bits, packed_half_out);
    }
    return;
  }

  store_quantized_activation_vector(
      values,
      lane_index,
      in_bounds,
      first_index,
      element_count,
      batch_index,
      activation_scale_group_size,
      grouped_by_weight_nibble,
      EMITS_GROUP_SUMS,
      sum_group_size,
      q_out,
      scales_out,
      group_sums_out
  );
}
