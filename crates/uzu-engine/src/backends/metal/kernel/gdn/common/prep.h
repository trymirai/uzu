#pragma once

#include <metal_stdlib>
#include "../../activation/activations.h"
#include "../../common/defines.h"

using namespace metal;

METAL_FUNC float qk_inv_norm(const float square_sum) { return rsqrt(square_sum + 1e-6f); }

template <uint HEAD_DIM, typename T>
METAL_FUNC void normalize_qk(
    thread vec<T, HEAD_DIM / METAL_SIMD_SIZE>& q,
    thread vec<T, HEAD_DIM / METAL_SIMD_SIZE>& k
) {
  constexpr uint CHANNELS_PER_LANE = HEAD_DIM / METAL_SIMD_SIZE;
  float q_sq = 0.0f;
  float k_sq = 0.0f;
  METAL_PRAGMA_UNROLL
  for (uint i = 0; i < CHANNELS_PER_LANE; ++i) {
    q_sq += float(q[i]) * float(q[i]);
    k_sq += float(k[i]) * float(k[i]);
  }
  const float q_inv_norm = qk_inv_norm(simd_sum(q_sq));
  const float k_inv_norm = qk_inv_norm(simd_sum(k_sq));
  METAL_PRAGMA_UNROLL
  for (uint i = 0; i < CHANNELS_PER_LANE; ++i) {
    q[i] = static_cast<T>(float(q[i]) * q_inv_norm * rsqrt(float(HEAD_DIM)));
    k[i] = static_cast<T>(float(k[i]) * k_inv_norm);
  }
}

METAL_FUNC float gdn_beta(const float beta_raw) { return 1.0f / (1.0f + fast::exp(-beta_raw)); }

METAL_FUNC float gdn_log_decay(const float a_log, const float dt_bias, const float a_raw) {
  return -fast::exp(a_log) * activate_softplus(a_raw + dt_bias);
}
