#include "../common/dsl.h"
#include "../common/activation_quantization.h"
#include "../common/threadgroup_reduce.h"
#include "../hadamard_transform/hadamard_transform.h"

using namespace metal;

KERNEL(GatedNormalizationPrepare)(
    const device bfloat* update,
    const device float* gains,
    const device int32_t* signs,
    device bfloat* normalized,
    device int8_t* codes,
    device float* scales,
    device bfloat* shortcut,
    const device bfloat* injection_logits,
    constant const float& epsilon,
    constant const float& scale_offset,
    constant const uint& stream_rows,
    threadgroup float partials[METAL_SIMD_SIZE],
    const ThreadContext context,
    const uint stream_row GROUPS(stream_rows),
    const uint thread_id THREADS(512)
) {
  constexpr uint width = 2048;
  constexpr uint streams = 4;
  constexpr uint threads = 512;
  const ushort lane = context.simd_lane_id;
  const uint first = thread_id * 4;
  const uint row_offset = stream_row * width;
  const uint stream_offset = (stream_row % streams) * width;
  const bool active = first < width;

  const float gate = 2.0f / (1.0f + exp(-(float(injection_logits[stream_row]) / float(streams))));
  vec<bfloat, 4> updated = 0;
  float sum = 0.0f;
  if (active) {
    const auto previous = load_vec4(shortcut + row_offset + first);
    const auto new_value = load_vec4(update + (stream_row / streams) * width + first);
    updated = vec<bfloat, 4>(float4(previous) + gate * float4(new_value));
    store_vec4(shortcut + row_offset + first, updated);
    METAL_PRAGMA_UNROLL
    for (uint i = 0; i < 4; ++i) {
      const float value = static_cast<float>(updated[i]);
      sum += value * value;
    }
  }

  const float total = threadgroup_cooperative_reduce<SimdReduceSum<float>, threads>(sum, partials, context);
  const float inverse_rms = rsqrt(total / float(width) + epsilon);

  float4 values = 0.0f;
  if (active) {
    const float4 affine = load_vec4(gains + stream_offset + first) + scale_offset;
    const float4 scaled = (float4(updated) * inverse_rms) * affine;
    vec<bfloat, 4> rounded;
    METAL_PRAGMA_UNROLL
    for (uint i = 0; i < 4; ++i) {
      rounded[i] = static_cast<bfloat>(scaled[i]);
    }
    store_vec4(normalized + row_offset + first, rounded);
    values = float4(rounded) * float4(load_vec4(signs + stream_offset + first));
  }

  values = hadamard::simdgroup_transform_vector(lane, values, 32);
  store_quantized_activation_vector(
      values,
      lane,
      active,
      first,
      width,
      stream_row,
      128,
      false,
      false,
      0,
      codes,
      scales,
      nullptr
  );
}
