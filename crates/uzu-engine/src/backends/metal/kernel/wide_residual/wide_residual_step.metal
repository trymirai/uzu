#include <metal_stdlib>
#include "../common/defines.h"
#include "../common/dsl.h"
#include "../common/thread_context.h"
#include "../common/threadgroup_reduce.h"

using namespace metal;

#define STEP_THREADS 256
#define MAX_VECTORS_PER_THREAD 4

// One threadgroup per token: applies the previous sublayer's pending update to every stream, mixes the streams into the
// next sublayer's input, and RMS-normalizes it.
PUBLIC KERNEL(WideResidualStep)(
    device float* stream,
    const device bfloat* update OPTIONAL(has_update),
    const device float* keep OPTIONAL(has_update),
    const device float* gain OPTIONAL(has_update),
    const device float* read,
    const device float* norm_scales OPTIONAL(has_norm),
    device bfloat* mixed,
    constant float& norm_epsilon,
    constant uint& batch_dim,
    const uint model_dim SPECIALIZE,
    const uint stream_count SPECIALIZE,
    const bool has_update SPECIALIZE,
    const bool has_norm SPECIALIZE,
    threadgroup float shared_sums[METAL_SIMD_SIZE],
    const ThreadContext thread_context,
    const uint row GROUPS(batch_dim),
    const uint tid THREADS(STEP_THREADS)
) {
  const uint vectors = model_dim / (4 * STEP_THREADS);
  const size_t row_start = size_t(row) * model_dim;
  float4 values[MAX_VECTORS_PER_THREAD];
  float sum_of_squares = 0.0f;
  for (uint i = 0; i < vectors; ++i) {
    const uint channel = (i * STEP_THREADS + tid) * 4;
    const float4 delta =
        has_update ? float4(*reinterpret_cast<const device bfloat4*>(update + row_start + channel)) : float4(0.0f);
    float4 value = 0.0f;
    for (uint s = 0; s < stream_count; ++s) {
      device float4* cell = reinterpret_cast<device float4*>(stream + (row_start * stream_count) + s * model_dim + channel);
      float4 current = *cell;
      if (has_update) {
        current = fma(delta, gain[s], current * keep[s]);
        *cell = current;
      }
      value = fma(current, read[s], value);
    }
    values[i] = value;
    sum_of_squares += dot(value, value);
  }

  float inverse_rms = 1.0f;
  if (has_norm) {
    const float total =
        threadgroup_cooperative_reduce<SimdReduceSum<float>, STEP_THREADS>(sum_of_squares, shared_sums, thread_context);
    inverse_rms = rsqrt(total / float(model_dim) + norm_epsilon);
  }
  for (uint i = 0; i < vectors; ++i) {
    const uint channel = (i * STEP_THREADS + tid) * 4;
    float4 value = values[i] * inverse_rms;
    if (has_norm) {
      value *= *reinterpret_cast<const device float4*>(norm_scales + channel);
    }
    *reinterpret_cast<device bfloat4*>(mixed + row_start + channel) = bfloat4(value);
  }
}
