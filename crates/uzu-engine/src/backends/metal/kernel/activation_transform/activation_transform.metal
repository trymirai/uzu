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
#define MAX_LARGE_HADAMARD_SIZE 4096

// Values a threadgroup transforms at once when blocks are wider than 128: one block, or four blocks of 256.
#define LARGE_TILE(size) (size == 256 ? 1024 : size)

// Hadamard blocks of 256 to 4096 values: four simdgroups each transform `runs` runs of 128 and mix them in registers.
// That completes a block of 256; wider ones are then mixed across simdgroups through `shared`. A thread keeps one float4
// per run.
template <typename Load>
static METAL_FUNC void transform_large_block(
    const uint size,
    threadgroup float4* shared,
    const thread ThreadContext& thread_context,
    Load load,
    thread float4* values
) {
  const uint runs = LARGE_TILE(size) / (TILE_ELEMENTS);
  const uint lane = thread_context.simd_lane_id;
  const uint simdgroup = thread_context.simdgroup_index;
  for (uint run = 0; run < runs; ++run) {
    const uint first = (simdgroup * runs + run) * 128 + lane * hadamard::VECTOR_SIZE;
    values[run] = hadamard::simdgroup_transform_vector(ushort(lane), load(first), 128);
  }
  for (uint stride = 1; stride < runs; stride <<= 1) {
    for (uint run = 0; run < runs; ++run) {
      if (!(run & stride)) {
        const float4 value = values[run];
        values[run] = value + values[run + stride];
        values[run + stride] = value - values[run + stride];
      }
    }
  }
  if (size == 256) {
    values[0] *= M_SQRT1_2_F;
    values[1] *= M_SQRT1_2_F;
    return;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint run = 0; run < runs; ++run) {
    shared[(simdgroup * runs + run) * METAL_SIMD_SIZE + lane] = values[run];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float normalization = rsqrt(float(NUM_SIMDGROUPS * runs));
  for (uint run = 0; run < runs; ++run) {
    float4 value = 0.0f;
    for (uint other = 0; other < NUM_SIMDGROUPS; ++other) {
      const float4 partner = shared[(other * runs + run) * METAL_SIMD_SIZE + lane];
      value += popcount(simdgroup & other) & 1 ? -partner : partner;
    }
    values[run] = value * normalization;
  }
}

template <typename T, typename BiasT>
VARIANTS(T, float, bfloat)
VARIANTS(BiasT, float, bfloat)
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
    threadgroup float4* mixing THREADGROUP(if hadamard_size > 128 { hadamard_size / 4 } else { 1 }),
    uint activation_tile_index
        GROUPS(element_count.div_ceil(
            activation_scale_group_size.max(if hadamard_size == 256 { 1024 } else { hadamard_size }).max(TILE_ELEMENTS)
        )),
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

  float4 row[MAX_LARGE_HADAMARD_SIZE / (TILE_ELEMENTS)];
  if (hadamard_size > 128) {
    const uint tile = LARGE_TILE(hadamard_size);
    const uint runs = tile / (TILE_ELEMENTS);
    const uint first_run = thread_context.simdgroup_index * runs;
    const auto load = [&](uint block) {
      return [=](uint first) {
        const uint element = block * tile + first;
        if (element >= element_count) {
          return float4(0.0f);
        }
        return float4(hadamard::apply_signs(load_vec4(input + batch_index * row_stride + element), rht_factors, element));
      };
    };
    const auto element_of = [&](uint block, uint run) {
      return block * tile + (first_run + run) * 128 + lane_index * hadamard::VECTOR_SIZE;
    };
    if (!QUANTIZED) {
      transform_large_block(hadamard_size, mixing, thread_context, load(activation_tile_index), row);
      for (uint run = 0; run < runs; ++run) {
        const uint element = element_of(activation_tile_index, run);
        if (element < element_count) {
          store_vec4(fp_out + batch_index * row_stride + element, row[run]);
        }
      }
      return;
    }
    // One scale and one code sum per row. A row wider than `row` is transformed a second time to quantize it.
    const uint blocks = (element_count + tile - 1) / tile;
    const bool row_fits = blocks * runs <= MAX_LARGE_HADAMARD_SIZE / (TILE_ELEMENTS);
    float4 peak = 0;
    for (uint block = 0; block < blocks; ++block) {
      thread float4* values = row_fits ? row + block * runs : row;
      transform_large_block(hadamard_size, mixing, thread_context, load(block), values);
      for (uint run = 0; run < runs; ++run) {
        peak = max(peak, abs(values[run]));
      }
    }
    const float maximum = reduce_activation_quantization_row_maximum<NUM_SIMDGROUPS>(
        max(max(peak.x, peak.y), max(peak.z, peak.w)),
        maxima,
        thread_context
    );
    const float scale = isfinite(maximum) && maximum > 0.0f ? maximum / ACTIVATION_QUANT_INT8_MAX : 1.0f;
    int sum = 0;
    for (uint block = 0; block < blocks; ++block) {
      thread float4* values = row_fits ? row + block * runs : row;
      if (!row_fits) {
        transform_large_block(hadamard_size, mixing, thread_context, load(block), values);
      }
      for (uint run = 0; run < runs; ++run) {
        const char4 q = quantize_activation_int8(values[run], scale);
        sum += int(q.x) + q.y + q.z + q.w;
        const uint element = element_of(block, run);
        if (element < element_count) {
          *reinterpret_cast<device packed_char4*>(q_out + size_t(batch_index) * element_count + element) = packed_char4(q);
        }
      }
    }
    const int partial = simd_sum(sum);
    if (lane_index == 0) {
      sums[thread_context.simdgroup_index] = partial;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (thread_index == 0) {
      scales_out[batch_index] = scale;
      group_sums_out[batch_index] = sums[0] + sums[1] + sums[2] + sums[3];
    }
    return;
  }

  const uint start = thread_index * hadamard::VECTOR_SIZE;
  if (activation_scale_group_size > METAL_SIMD_SIZE * hadamard::VECTOR_SIZE) {
    constexpr uint TILE = TILE_ELEMENTS;
    const uint tiles = activation_scale_group_size / TILE;
    float scale;
    int sum = 0;
    if (activation_scale_group_size <= 4096) {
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
