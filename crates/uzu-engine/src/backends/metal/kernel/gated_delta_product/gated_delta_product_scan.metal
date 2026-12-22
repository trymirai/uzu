#include <metal_stdlib>
#include "../activation/activations.h"
#include "../common/defines.h"
#include "../common/dsl.h"

using namespace metal;

#define HEAD_DIM 128
#define VALUE_HEAD_DIM 64
#define ROWS_PER_SIMDGROUP 4

// Runs a sequence of tokens through the per-head state [VALUE_HEAD_DIM, HEAD_DIM]. Every token decays the state once,
// applies `steps` delta-rule updates with their own key, value and strength, then reads it with one query.
//
// projected row: q [heads, HEAD_DIM], k [heads, steps, HEAD_DIM], v [heads, steps, VALUE_HEAD_DIM],
//                gate [heads, VALUE_HEAD_DIM], strength [heads, steps], decay [heads]
//
// A simdgroup owns 4 value rows; its lanes cover HEAD_DIM in float4s.
PUBLIC KERNEL(GatedDeltaProductScan)(
    const device bfloat* projected,
    const device float* a_log,
    const device float* dt_bias,
    device float* state,
    device float* output,
    constant uint& num_heads,
    constant uint& row_stride,
    constant uint& token_count,
    const uint steps SPECIALIZE,
    const uint head GROUPS(num_heads),
    const uint lane THREADS(METAL_SIMD_SIZE),
    const uint row_group THREADS(VALUE_HEAD_DIM / ROWS_PER_SIMDGROUP)
) {
  static_assert(HEAD_DIM == 4 * METAL_SIMD_SIZE, "lanes cover the head dimension in float4s");
  const uint first_value = row_group * ROWS_PER_SIMDGROUP;
  const uint keys = num_heads * HEAD_DIM + head * steps * HEAD_DIM + lane * 4;
  const uint values = num_heads * HEAD_DIM * (1 + steps) + head * steps * VALUE_HEAD_DIM + first_value;
  const uint strengths = num_heads * (HEAD_DIM * (1 + steps) + VALUE_HEAD_DIM * (steps + 1));
  const uint decays = strengths + num_heads * steps;
  const float rate = fast::exp(a_log[head]);

  device float4* state_rows =
      reinterpret_cast<device float4*>(state + (head * VALUE_HEAD_DIM + first_value) * HEAD_DIM + lane * 4);
  float4 s0 = state_rows[0 * METAL_SIMD_SIZE];
  float4 s1 = state_rows[1 * METAL_SIMD_SIZE];
  float4 s2 = state_rows[2 * METAL_SIMD_SIZE];
  float4 s3 = state_rows[3 * METAL_SIMD_SIZE];

  for (uint token = 0; token < token_count; ++token) {
    const device bfloat* row = projected + size_t(token) * row_stride;
    const float decay = fast::exp(-rate * activate_softplus(float(row[decays + head]) + dt_bias[head]));
    s0 *= decay;
    s1 *= decay;
    s2 *= decay;
    s3 *= decay;

    for (uint step = 0; step < steps; ++step) {
      float4 k = float4(*reinterpret_cast<const device bfloat4*>(row + keys + step * HEAD_DIM));
      k *= rsqrt(simd_sum(dot(k, k)) + 1e-6f);
      const float4 v = float4(*reinterpret_cast<const device bfloat4*>(row + values + step * VALUE_HEAD_DIM));
      const float strength = activate_sigmoid(float(row[strengths + head * steps + step]));
      const float4 recalled = simd_sum(float4(dot(s0, k), dot(s1, k), dot(s2, k), dot(s3, k)));
      const float4 delta = strength * (v - recalled);
      s0 = fma(k, delta.x, s0);
      s1 = fma(k, delta.y, s1);
      s2 = fma(k, delta.z, s2);
      s3 = fma(k, delta.w, s3);
    }

    float4 q = float4(*reinterpret_cast<const device bfloat4*>(row + head * HEAD_DIM + lane * 4));
    q *= rsqrt((simd_sum(dot(q, q)) + 1e-6f) * float(HEAD_DIM));
    const float4 result = simd_sum(float4(dot(s0, q), dot(s1, q), dot(s2, q), dot(s3, q)));
    if (lane == 0) {
      *reinterpret_cast<device float4*>(
          output + size_t(token) * num_heads * VALUE_HEAD_DIM + head * VALUE_HEAD_DIM + first_value
      ) = result;
    }
  }

  state_rows[0 * METAL_SIMD_SIZE] = s0;
  state_rows[1 * METAL_SIMD_SIZE] = s1;
  state_rows[2 * METAL_SIMD_SIZE] = s2;
  state_rows[3 * METAL_SIMD_SIZE] = s3;
}
