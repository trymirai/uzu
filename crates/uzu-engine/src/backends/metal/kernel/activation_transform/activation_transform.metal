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

#define MAX_ROW_ELEMENTS 32768
#define NUM_THREADS (NUM_SIMDGROUPS * METAL_SIMD_SIZE)
#define TILE_ELEMENTS NUM_THREADS* HADAMARD_VECTOR_SIZE

#define QUANTIZED (ops == ActivationTransformOp::Quantize || ops == ActivationTransformOp::QuantizeWithGroupSums)
#define EMITS_GROUP_SUMS (ops == ActivationTransformOp::QuantizeWithGroupSums)
#define PACKED_HALF (ops == ActivationTransformOp::PackHalf)
#define PAIRED_ROWS (ops == ActivationTransformOp::PairRows)

template <typename T, typename BiasT, uint NUM_SIMDGROUPS>
VARIANTS(T, float, bfloat)
VARIANTS(BiasT, float, bfloat)
AUTOVARIANTS(NUM_SIMDGROUPS, if activation_scale_group_size > 128 { 32 } else { 4 }, 4, 32)
REQUIRE(element_count % HADAMARD_VECTOR_SIZE == 0)
REQUIRE(hadamard_size == 0 || element_count % hadamard_size == 0)
REQUIRE(!QUANTIZED || element_count % activation_scale_group_size == 0)
REQUIRE(NUM_SIMDGROUPS == 4 || (EMITS_GROUP_SUMS && element_count == activation_scale_group_size &&
                                element_count <= MAX_ROW_ELEMENTS && element_count % 512 == 0))
REQUIRE(!PACKED_HALF || batch_size <= 8)
REQUIRE(!PAIRED_ROWS || element_count % 16 == 0)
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
  if constexpr (NUM_SIMDGROUPS == METAL_SIMD_SIZE) {
    // One threadgroup owns a row. Keep the transformed values until the row
    // scale is known, with at most eight vectors per thread at the widest K.
    constexpr uint TILES = MAX_ROW_ELEMENTS / (TILE_ELEMENTS);
    float4 row[TILES];
    float4 peak = 0;
    METAL_PRAGMA_UNROLL
    for (uint i = 0; i < TILES; ++i) {
      const uint first = start + i * TILE_ELEMENTS;
      if (first >= activation_scale_group_size)
        continue;
      row[i] = transform(first);
      peak = max(peak, abs(row[i]));
    }
    const float maximum = reduce_activation_quantization_row_maximum<NUM_SIMDGROUPS>(
        max(max(peak.x, peak.y), max(peak.z, peak.w)),
        maxima,
        thread_context
    );
    const float scale = isfinite(maximum) && maximum > 0.0f ? maximum / ACTIVATION_QUANT_INT8_MAX : 1.0f;
    int sum = 0;
    METAL_PRAGMA_UNROLL
    for (uint i = 0; i < TILES; ++i) {
      const uint first = start + i * TILE_ELEMENTS;
      if (first >= activation_scale_group_size)
        continue;
      const char4 q = quantize_activation_int8(row[i], scale);
      sum += int(q.x) + q.y + q.z + q.w;
      *reinterpret_cast<device packed_char4*>(q_out + size_t(batch_index) * element_count + first) = packed_char4(q);
    }
    const int partial = simd_sum(sum);
    if (lane_index == 0)
      sums[thread_context.simdgroup_index] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (thread_context.simdgroup_index == 0) {
      const int total = simd_sum(sums[lane_index]);
      if (lane_index == 0) {
        scales_out[batch_index] = scale;
        group_sums_out[batch_index] = total;
      }
    }
    return;
  }

  const uint first_index = activation_tile_index * TILE_ELEMENTS + start;
  const bool in_bounds = first_index < element_count;
  const uint element_index = batch_index * row_stride + first_index;
  float4 values = in_bounds ? transform(first_index) : float4(0);
  if (PAIRED_ROWS) {
    static_assert(
        NUM_SIMDGROUPS == METAL_SIMD_SIZE || TILE_ELEMENTS == PAIRED_ROWS_SUM_COLUMNS,
        "one sum per threadgroup"
    );
    const vec<T, 4> rounded = vec<T, 4>(values);
    if (in_bounds) {
      // GemmTailBitingDecode consumes byte pairs (0, 2) and (1, 3) straight
      // from each decoded word. Put those columns eight places apart in a
      // 16-column tile, so two lanes can load their halves contiguously.
      const uint tile = first_index / 16 * 16;
      const uint offset = (first_index % 16) / 2;
      METAL_PRAGMA_UNROLL
      for (uint i = 0; i < hadamard::VECTOR_SIZE; ++i) {
        const uint column = tile + offset + (i / 2) * 8 + i % 2;
        fp_out[(batch_index / 2 * element_count + column) * 2 + batch_index % 2] = rounded[i];
      }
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
