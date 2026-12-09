#include <metal_stdlib>
#include "../common/defines.h"
#include "../common/dsl.h"
#include "common/prep.h"

using namespace metal;

template <typename T, typename QKT, uint HEAD_K_DIM>
VARIANTS(T, float, bfloat)
VARIANTS(QKT, float, bfloat)
VARIANTS(HEAD_K_DIM, 128)
PUBLIC KERNEL(DeltaNetPrefillPrep)(
    device const T* in_proj,
    device const float* a_log,
    device const float* dt_bias,
    device QKT* q_norm_out,
    device QKT* k_norm_out,
    device float* beta_out,
    device float* decay_out,
    constant const uint& num_v_heads,
    constant const uint& num_k_heads,
    constant const uint& key_dim,
    constant const uint& value_dim,
    constant const uint& suffix_len,
    const uint token_idx GROUPS(suffix_len),
    const uint hk_idx GROUPS(num_k_heads),
    const bool write_log_decay SPECIALIZE,
    const uint lane THREADS(METAL_SIMD_SIZE)
) {
  static_assert(HEAD_K_DIM % METAL_SIMD_SIZE == 0, "HEAD_K_DIM must be a multiple of METAL_SIMD_SIZE");
  constexpr uint elems_per_thread = HEAD_K_DIM / METAL_SIMD_SIZE;

  const uint conv_dim = 2 * key_dim + value_dim;
  const uint total_proj_dim = conv_dim + value_dim + num_v_heads + num_v_heads;
  const uint groups_per_head = num_v_heads / num_k_heads;

  const uint tok_offset = token_idx * total_proj_dim;
  const uint q_base = tok_offset + hk_idx * HEAD_K_DIM;
  const uint k_base = tok_offset + key_dim + hk_idx * HEAD_K_DIM;

  vec<float, elems_per_thread> q_vals;
  vec<float, elems_per_thread> k_vals;

  for (uint i = 0; i < elems_per_thread; ++i) {
    const uint idx = lane + i * METAL_SIMD_SIZE;
    q_vals[i] = float(in_proj[q_base + idx]);
    k_vals[i] = float(in_proj[k_base + idx]);
  }

  normalize_qk<HEAD_K_DIM>(q_vals, k_vals);

  const uint out_base = token_idx * key_dim + hk_idx * HEAD_K_DIM;
  for (uint i = 0; i < elems_per_thread; ++i) {
    const uint idx = lane + i * METAL_SIMD_SIZE;
    q_norm_out[out_base + idx] = static_cast<QKT>(q_vals[i]);
    k_norm_out[out_base + idx] = static_cast<QKT>(k_vals[i]);
  }

  for (uint group = lane; group < groups_per_head; group += METAL_SIMD_SIZE) {
    const uint hv = hk_idx * groups_per_head + group;
    const float beta_raw = float(in_proj[tok_offset + conv_dim + value_dim + hv]);
    const float a_raw = float(in_proj[tok_offset + conv_dim + value_dim + num_v_heads + hv]);
    const float log_decay = gdn_log_decay(a_log[hv], dt_bias[hv], a_raw);

    beta_out[token_idx * num_v_heads + hv] = gdn_beta(beta_raw);
    if (write_log_decay) {
      decay_out[token_idx * num_v_heads + hv] = log_decay;
    } else {
      decay_out[token_idx * num_v_heads + hv] = fast::exp(log_decay);
    }
  }
}
