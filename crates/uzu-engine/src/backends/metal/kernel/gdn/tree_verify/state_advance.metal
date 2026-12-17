#include <metal_stdlib>
#include "../../common/defines.h"
#include "../../common/dsl.h"
#include "../../common/thread_context.h"
#include "../../generated/gdn_conv.h"

using namespace metal;

using uzu::gdn_conv::CONV_STATE_TAPS;

// Commits both GDN states (recurrent and conv) for the accepted path.
#define STATE_ADVANCE_THREADS 128
#define DV_PER_SIMDGROUP 4
#define STATE_ADVANCE_DV_GROUPS 8

// Keeps the latest raw inputs after accept.
template <typename T>
METAL_FUNC void advance_conv_state(
    device const T* in_proj,
    device const uint* accepted_indices,
    device float* conv_state,
    const uint accepted_len,
    const uint total_proj_dim,
    const uint conv_dim,
    const uint first_channel,
    const uint channel_stride
) {
  for (uint channel = first_channel; channel < conv_dim; channel += channel_stride) {
    float old_state[CONV_STATE_TAPS];
    METAL_PRAGMA_UNROLL
    for (uint tap = 0; tap < CONV_STATE_TAPS; ++tap) {
      old_state[tap] = conv_state[channel * CONV_STATE_TAPS + tap];
    }
    METAL_PRAGMA_UNROLL
    for (uint tap = 0; tap < CONV_STATE_TAPS; ++tap) {
      const uint position = accepted_len + tap;
      conv_state[channel * CONV_STATE_TAPS + tap] =
          position < CONV_STATE_TAPS
              ? old_state[position]
              : float(in_proj[accepted_indices[position - CONV_STATE_TAPS] * total_proj_dim + channel]);
    }
  }
}

template <typename T, uint HEAD_K_DIM>
VARIANTS(T, float, bfloat)
VARIANTS(HEAD_K_DIM, 128)
PUBLIC KERNEL(StateAdvance)(
    // [tree_size, num_k_heads, HEAD_K_DIM]
    device const T* k_norm,
    // [tree_size, num_v_heads, HEAD_K_DIM]
    device const T* v,
    // [tree_size, num_v_heads]
    device const float* log_decay_buf,
    // [tree_size, num_v_heads]
    device const float* beta_buf,
    // [accepted_len]
    device const uint* accepted_indices,
    // [num_v_heads, HEAD_K_DIM, HEAD_K_DIM], input/output
    device float* state,
    // [tree_size, total_proj_dim]
    device const T* in_proj,
    // [conv_dim, CONV_STATE_TAPS], input/output
    device float* conv_state,
    constant const uint& accepted_len,
    constant const uint& total_proj_dim,
    constant const uint& conv_dim,
    const uint num_v_heads SPECIALIZE,
    const uint num_k_heads SPECIALIZE,
    const ThreadContext thread_context,
    const uint hv_idx GROUPS(num_v_heads),
    const uint dv_group_idx GROUPS(STATE_ADVANCE_DV_GROUPS),
    const uint thread_idx THREADS(STATE_ADVANCE_THREADS)
) {
  constexpr uint ELEMS = HEAD_K_DIM / METAL_SIMD_SIZE;
  constexpr uint NUM_SG = STATE_ADVANCE_THREADS / METAL_SIMD_SIZE;
  constexpr uint HEAD_V_DIM = HEAD_K_DIM;
  static_assert(ELEMS == 4, "float4 state advance requires ELEMS == 4");

  const uint lane = thread_context.simd_lane_id;
  const uint simdgroup_idx = thread_context.simdgroup_index;
  const uint dv_base = (dv_group_idx * NUM_SG + simdgroup_idx) * DV_PER_SIMDGROUP;
  const uint dk_base = lane * ELEMS;
  const uint hk_idx = hv_idx / (num_v_heads / num_k_heads);
  const uint key_dim = num_k_heads * HEAD_K_DIM;
  const uint value_dim = num_v_heads * HEAD_V_DIM;

  device float* state_tile = state + (hv_idx * HEAD_V_DIM + dv_base) * HEAD_K_DIM + dk_base;
  float4 state_rows[DV_PER_SIMDGROUP];
  state_rows[0] = *reinterpret_cast<device const float4*>(state_tile + 0 * HEAD_K_DIM);
  state_rows[1] = *reinterpret_cast<device const float4*>(state_tile + 1 * HEAD_K_DIM);
  state_rows[2] = *reinterpret_cast<device const float4*>(state_tile + 2 * HEAD_K_DIM);
  state_rows[3] = *reinterpret_cast<device const float4*>(state_tile + 3 * HEAD_K_DIM);

  for (uint accepted_idx = 0; accepted_idx < accepted_len; ++accepted_idx) {
    const uint tree_idx = accepted_indices[accepted_idx];
    const uint tree_head_offset = tree_idx * num_v_heads + hv_idx;
    const float decay = fast::exp(log_decay_buf[tree_head_offset]);
    const float beta = beta_buf[tree_head_offset];
    const uint k_offset = tree_idx * key_dim + hk_idx * HEAD_K_DIM + dk_base;
    const float4 k = float4(*reinterpret_cast<const device vec<T, 4>*>(k_norm + k_offset));

    state_rows[0] *= decay;
    state_rows[1] *= decay;
    state_rows[2] *= decay;
    state_rows[3] *= decay;
    float4 kv_mem = float4(dot(state_rows[0], k), dot(state_rows[1], k), dot(state_rows[2], k), dot(state_rows[3], k));
    kv_mem = simd_sum(kv_mem);

    const device T* v_row = v + tree_idx * value_dim + hv_idx * HEAD_V_DIM + dv_base;
    const float4 v_value = float4(float(v_row[0]), float(v_row[1]), float(v_row[2]), float(v_row[3]));
    const float4 delta = beta * (v_value - kv_mem);
    state_rows[0] += k * delta[0];
    state_rows[1] += k * delta[1];
    state_rows[2] += k * delta[2];
    state_rows[3] += k * delta[3];
  }

  *reinterpret_cast<device float4*>(state_tile + 0 * HEAD_K_DIM) = state_rows[0];
  *reinterpret_cast<device float4*>(state_tile + 1 * HEAD_K_DIM) = state_rows[1];
  *reinterpret_cast<device float4*>(state_tile + 2 * HEAD_K_DIM) = state_rows[2];
  *reinterpret_cast<device float4*>(state_tile + 3 * HEAD_K_DIM) = state_rows[3];

  advance_conv_state(
      in_proj,
      accepted_indices,
      conv_state,
      accepted_len,
      total_proj_dim,
      conv_dim,
      (hv_idx * STATE_ADVANCE_DV_GROUPS + dv_group_idx) * STATE_ADVANCE_THREADS + thread_idx,
      num_v_heads * STATE_ADVANCE_DV_GROUPS * STATE_ADVANCE_THREADS
  );
}
