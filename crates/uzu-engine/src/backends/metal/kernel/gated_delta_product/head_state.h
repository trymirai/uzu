#pragma once

#include <metal_stdlib>
#include "../activation/activations.h"
#include "../common/defines.h"

using namespace metal;

#define HEAD_DIM 128
#define VALUE_HEAD_DIM 64
#define ROWS_PER_SIMDGROUP 4

// Four value rows of one head's state [VALUE_HEAD_DIM, HEAD_DIM], whose lanes cover HEAD_DIM in float4s. Every token
// decays the state once, applies `steps` delta-rule updates with their own key, value and strength, then reads it with
// one query.
//
// projected row: q [heads, HEAD_DIM], k [heads, steps, HEAD_DIM], v [heads, steps, VALUE_HEAD_DIM],
//                gate [heads, VALUE_HEAD_DIM], strength [heads, steps], decay [heads]
struct HeadState {
  static_assert(HEAD_DIM == 4 * METAL_SIMD_SIZE, "lanes cover the head dimension in float4s");

  uint steps, query, keys, values, strengths, decay;
  float rate, decay_bias;
  size_t rows;
  float4 s0, s1, s2, s3;

  static METAL_FUNC HeadState load(
      const device float* state,
      const device float* a_log,
      const device float* dt_bias,
      uint num_heads,
      uint steps,
      uint head,
      uint row_group,
      uint lane
  ) {
    HeadState h;
    const uint first_value = row_group * ROWS_PER_SIMDGROUP;
    const uint strengths = num_heads * (HEAD_DIM * (1 + steps) + VALUE_HEAD_DIM * (steps + 1));
    h.steps = steps;
    h.query = head * HEAD_DIM + lane * 4;
    h.keys = num_heads * HEAD_DIM + head * steps * HEAD_DIM + lane * 4;
    h.values = num_heads * HEAD_DIM * (1 + steps) + head * steps * VALUE_HEAD_DIM + first_value;
    h.strengths = strengths + head * steps;
    h.decay = strengths + num_heads * steps + head;
    h.rate = fast::exp(a_log[head]);
    h.decay_bias = dt_bias[head];
    h.rows = size_t(head * VALUE_HEAD_DIM + first_value) * HEAD_DIM + lane * 4;
    const device float4* source = reinterpret_cast<const device float4*>(state + h.rows);
    h.s0 = source[0 * METAL_SIMD_SIZE];
    h.s1 = source[1 * METAL_SIMD_SIZE];
    h.s2 = source[2 * METAL_SIMD_SIZE];
    h.s3 = source[3 * METAL_SIMD_SIZE];
    return h;
  }

  METAL_FUNC void store(device float* state) const {
    device float4* destination = reinterpret_cast<device float4*>(state + rows);
    destination[0 * METAL_SIMD_SIZE] = s0;
    destination[1 * METAL_SIMD_SIZE] = s1;
    destination[2 * METAL_SIMD_SIZE] = s2;
    destination[3 * METAL_SIMD_SIZE] = s3;
  }

  METAL_FUNC void advance(const device bfloat* row) {
    const float kept = fast::exp(-rate * activate_softplus(float(row[decay]) + decay_bias));
    s0 *= kept;
    s1 *= kept;
    s2 *= kept;
    s3 *= kept;
    for (uint step = 0; step < steps; ++step) {
      float4 k = float4(*reinterpret_cast<const device bfloat4*>(row + keys + step * HEAD_DIM));
      k *= rsqrt(simd_sum(dot(k, k)) + 1e-6f);
      const float4 v = float4(*reinterpret_cast<const device bfloat4*>(row + values + step * VALUE_HEAD_DIM));
      const float4 recalled = simd_sum(float4(dot(s0, k), dot(s1, k), dot(s2, k), dot(s3, k)));
      const float4 delta = activate_sigmoid(float(row[strengths + step])) * (v - recalled);
      s0 = fma(k, delta.x, s0);
      s1 = fma(k, delta.y, s1);
      s2 = fma(k, delta.z, s2);
      s3 = fma(k, delta.w, s3);
    }
  }

  METAL_FUNC float4 read(const device bfloat* row) const {
    float4 q = float4(*reinterpret_cast<const device bfloat4*>(row + query));
    q *= rsqrt((simd_sum(dot(q, q)) + 1e-6f) * float(HEAD_DIM));
    return simd_sum(float4(dot(s0, q), dot(s1, q), dot(s2, q), dot(s3, q)));
  }
};
