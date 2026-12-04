#include <metal_stdlib>
#include "../common/activation_quantization.h"
#include "../common/dsl.h"
#include "../common/sigmoid.h"
#include "../common/thread_context.h"
#include "../generated/activation_transform.h"
#include "../hadamard_transform/hadamard_transform.h"

using namespace metal;
using namespace uzu::activation_transform;

#define LOW_RANK_THREADS 128
#define LOW_RANK_TILE_ELEMENTS LOW_RANK_THREADS* HADAMARD_VECTOR_SIZE
#define QUANTIZED (ops == ActivationTransformOp::Quantize || ops == ActivationTransformOp::QuantizeWithGroupSums)

template <typename T>
VARIANTS(T, bfloat)
PUBLIC KERNEL(GatedResidualExpand)(
    const device T* input,
    device T* output,
    constant uint& model_dim,
    constant uint& stream_count,
    constant uint& length,
    const uint position AXIS(length, 256)
) {
  const uint row = position / (stream_count * model_dim);
  const uint channel = position % model_dim;
  output[position] = input[row * model_dim + channel];
}

// The down projection's output (or its summed split-K partials), activated and written as the up projection's input.
template <typename T>
VARIANTS(T, bfloat)
PUBLIC KERNEL(GatedResidualLowRankActivation)(
    device T* values,
    const device float* partial_sums OPTIONAL(sums_partials),
    constant uint& partition_count OPTIONAL(sums_partials),
    device int8_t* codes OPTIONAL(QUANTIZED),
    device float* scales OPTIONAL(QUANTIZED),
    device int32_t* group_sums OPTIONAL(ops == ActivationTransformOp::QuantizeWithGroupSums),
    const device int32_t* hadamard_factors OPTIONAL(hadamard_size != 0),
    constant uint& stream_count,
    constant uint& element_count,
    constant uint& length,
    const ActivationTransformOp ops SPECIALIZE,
    const uint hadamard_size SPECIALIZE,
    const bool grouped_by_weight_nibble SPECIALIZE,
    const uint sum_group_size SPECIALIZE,
    const bool sums_partials SPECIALIZE,
    const ThreadContext thread_context,
    const uint tile GROUPS(length.div_ceil(LOW_RANK_TILE_ELEMENTS)),
    const uint thread_index THREADS(LOW_RANK_THREADS)
) {
  const uint position = tile * LOW_RANK_TILE_ELEMENTS + thread_index * hadamard::VECTOR_SIZE;
  // Rows are whole simdgroups when rotating or quantizing, so a simdgroup leaves as a whole.
  if (position >= length) {
    return;
  }
  const uint row = position / element_count;
  const uint column = position % element_count;
  float4 down = 0.0f;
  if (sums_partials) {
    UZU_UNROLL(8)
    for (uint partition = 0; partition < partition_count; ++partition) {
      down += load_vec4(partial_sums + partition * length + position);
    }
    down = float4(vec<T, hadamard::VECTOR_SIZE>(down));
  } else {
    down = float4(load_vec4(values + position));
  }
  const float4 x = down / float(stream_count);
  float4 activated;
  for (uint i = 0; i < hadamard::VECTOR_SIZE; ++i) {
    activated[i] = float(T(sigmoid_gate(x[i], x[i])));
  }
  if (hadamard_size != 0) {
    activated *= float4(load_vec4(hadamard_factors + column));
    activated = hadamard::simdgroup_transform_vector(thread_context.simd_lane_id, activated, hadamard_size);
  }
  if (QUANTIZED) {
    store_quantized_activation_vector(
        activated,
        thread_context.simd_lane_id,
        true,
        column,
        element_count,
        row,
        METAL_SIMD_SIZE * hadamard::VECTOR_SIZE,
        grouped_by_weight_nibble,
        ops == ActivationTransformOp::QuantizeWithGroupSums,
        sum_group_size,
        codes,
        scales,
        group_sums
    );
  } else {
    store_vec4(values + position, vec<T, hadamard::VECTOR_SIZE>(activated));
  }
}

template <typename Sum, typename T>
static METAL_FUNC Sum
mix_gated_streams(const device T* streams, const device T* logits, uint row_offset, uint model_dim, uint stream_count) {
  Sum sum = 0.0f;
  for (uint stream = 0; stream < stream_count; ++stream) {
    const uint index = row_offset + stream * model_dim;
    if constexpr (metal::is_same_v<Sum, float>) {
      sum += sigmoid_gate(float(streams[index]), float(logits[index]));
    } else {
      const float4 value = float4(load_vec4(streams + index));
      const float4 logit = float4(load_vec4(logits + index));
      for (uint lane = 0; lane < hadamard::VECTOR_SIZE; ++lane) {
        sum[lane] += sigmoid_gate(value[lane], logit[lane]);
      }
    }
  }
  return sum / float(stream_count);
}

template <typename T>
VARIANTS(T, bfloat)
PUBLIC KERNEL(GatedResidualMix)(
    const device T* streams,
    const device T* logits,
    const device int* rht_factors OPTIONAL(hadamard_size != 0),
    device T* output,
    constant uint& model_dim,
    constant uint& stream_count,
    constant uint& length,
    const uint hadamard_size SPECIALIZE,
    const uint position AXIS(if hadamard_size != 0 { length / HADAMARD_VECTOR_SIZE } else { length }, 256)
) {
  const uint first = hadamard_size == 0 ? position : position * hadamard::VECTOR_SIZE;
  const uint row = first / model_dim;
  const uint channel = first % model_dim;
  const uint row_offset = row * stream_count * model_dim + channel;

  if (hadamard_size == 0) {
    output[first] = T(mix_gated_streams<float>(streams, logits, row_offset, model_dim, stream_count));
    return;
  }
  const float4 mixed = mix_gated_streams<float4>(streams, logits, row_offset, model_dim, stream_count) *
                       float4(load_vec4(rht_factors + channel));
  store_vec4(output + first, hadamard::simdgroup_transform_vector(position % METAL_SIMD_SIZE, mixed, hadamard_size));
}

template <typename T>
VARIANTS(T, bfloat)
PUBLIC KERNEL(GatedResidualUpdate)(
    const device T* streams,
    const device T* injection_logits,
    const device T* update,
    device T* output,
    constant uint& model_dim,
    constant uint& stream_count,
    constant uint& length,
    const uint position AXIS(length, 256)
) {
  const uint row_stream = position / model_dim;
  const uint row = row_stream / stream_count;
  const uint channel = position % model_dim;
  const float injection_logit = float(injection_logits[row_stream]) / float(stream_count);
  const float weight = 2.0f / (1.0f + exp(-injection_logit));
  output[position] = T(float(streams[position]) + weight * float(update[row * model_dim + channel]));
}
