#include <metal_stdlib>
#include "../common/dsl.h"
#include "../common/sigmoid_gate.h"
#include "../hadamard_transform/hadamard_transform.h"

using namespace metal;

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

template <typename T>
VARIANTS(T, bfloat)
PUBLIC KERNEL(GatedResidualLowRankActivation)(
    device T* values,
    constant uint& stream_count,
    constant uint& length,
    const uint position AXIS(length, 256)
) {
  const float x = float(values[position]) / float(stream_count);
  values[position] = T(uzu::apply_sigmoid_gate(x, x));
}

template <typename Sum, typename T>
static METAL_FUNC Sum
mix_gated_streams(const device T* streams, const device T* logits, uint row_offset, uint model_dim, uint stream_count) {
  Sum sum = 0.0f;
  for (uint stream = 0; stream < stream_count; ++stream) {
    const uint index = row_offset + stream * model_dim;
    if constexpr (metal::is_same_v<Sum, float>) {
      sum += uzu::apply_sigmoid_gate(float(streams[index]), float(logits[index]));
    } else {
      const float4 value = float4(load_vec4(streams + index));
      const float4 logit = float4(load_vec4(logits + index));
      for (uint lane = 0; lane < hadamard::VECTOR_SIZE; ++lane) {
        sum[lane] += uzu::apply_sigmoid_gate(value[lane], logit[lane]);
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
