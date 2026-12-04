#include <metal_stdlib>
#include "../../activation/activations.h"
#include "../../common/activation_quantization.h"
#include "../../common/defines.h"
#include "../../common/dsl.h"
#include "../../common/thread_context.h"
#include "../../generated/gdn_conv.h"
#include "../../generated/trie.h"
#include "../../hadamard_transform/hadamard_transform.h"
#include "../../matmul/common/fragment.h"
#include "../../matmul/common/simdgroup_fragment_ops.h"
#include "../common/conv.h"
#include "../common/prep.h"
#include "../common/tri_inv.h"

using namespace metal;
using namespace uzu::matmul;
using namespace uzu::trie;
using uzu::gdn_conv::CONV_KERNEL_SIZE;
using uzu::gdn_conv::CONV_STATE_TAPS;

#define HEAD_V_DIM 128u
#define HEAD_K_DIM 128u
#define VALUE_SIMDGROUPS 8u
#define SIMDGROUPS (1u + VALUE_SIMDGROUPS)
#define VALUE_COLS (HEAD_V_DIM / VALUE_SIMDGROUPS)
#define OUT_STRIDE (HEAD_V_DIM + 1u)
#define QK_STRIDE (HEAD_K_DIM + 8u)

constant constexpr uint KEY_CHANNELS_PER_LANE = HEAD_K_DIM / METAL_SIMD_SIZE;
constant constexpr uint VALUE_CHANNELS_PER_LANE = HEAD_V_DIM / METAL_SIMD_SIZE;
using ConvRows = metal::array<int, CONV_KERNEL_SIZE>;

// Rows -1, -2, and -3 read committed inputs from newest to oldest.
struct ConvAncestors {
  int ancestors[CONV_STATE_TAPS];

  METAL_FUNC explicit ConvAncestors(int parent) {
    ancestors[0] = parent;
    METAL_PRAGMA_UNROLL
    for (uint tap = 1; tap < CONV_STATE_TAPS; ++tap) {
      const int row = ancestors[tap - 1];
      const int next_parent = simd_shuffle(parent, ushort(max(row, 0)));
      ancestors[tap] = row >= 0 ? next_parent : row - 1;
    }
  }

  METAL_FUNC ConvRows input_rows(ushort token) const {
    ConvRows rows;
    rows[CONV_STATE_TAPS] = token;
    METAL_PRAGMA_UNROLL
    for (uint tap = 0; tap < CONV_STATE_TAPS; ++tap) {
      rows[CONV_STATE_TAPS - 1 - tap] = simd_shuffle(ancestors[tap], token);
    }
    return rows;
  }
};

template <typename T>
struct TreeConvolution {
  device const T* projection;
  device const float* weight;
  device const float* bias;
  device const float* state;
  uint stride;
  bool has_bias;

  template <uint CHANNELS, typename Output>
  METAL_FUNC void apply(uint channel, const thread ConvRows& rows, thread Output& out) const {
    float window[CONV_KERNEL_SIZE][CHANNELS];
    METAL_PRAGMA_UNROLL
    for (uint tap = CONV_KERNEL_SIZE; tap-- > 0;) {
      const int row = rows[tap];
      if (row < 0) {
        for (uint i = 0; i < CHANNELS; ++i) {
          window[tap][i] = state[(channel + i) * CONV_STATE_TAPS + uint(int(CONV_STATE_TAPS) + row)];
        }
      } else {
        const device T* source = projection + uint(row) * stride + channel;
        for (uint i = 0; i < CHANNELS; ++i) {
          window[tap][i] = float(source[i]);
        }
      }
    }
    METAL_PRAGMA_UNROLL
    for (uint i = 0; i < CHANNELS; ++i) {
      const uint weight_row = (channel + i) * CONV_KERNEL_SIZE;
      out[i] = static_cast<T>(causal_conv_silu(weight + weight_row, has_bias ? bias[channel + i] : 0.0f, window, i));
    }
  }
  using KeyChannels = vec<T, KEY_CHANNELS_PER_LANE>;

  METAL_FUNC void prepare_qk(
      uint channel,
      uint key_dim,
      const thread ConvRows& rows,
      thread KeyChannels& q,
      thread KeyChannels& k
  ) const {
    apply<KEY_CHANNELS_PER_LANE>(channel, rows, q);
    apply<KEY_CHANNELS_PER_LANE>(key_dim + channel, rows, k);
    normalize_qk<HEAD_K_DIM>(q, k);
  }

  METAL_FUNC T value(uint channel, const thread ConvRows& rows) const {
    T v[1];
    apply<1>(channel, rows, v);
    return v[0];
  }
};

template <typename T, uint TOKENS>
VARIANTS(T, bfloat)
VARIANTS(TOKENS, 8, 16)
PUBLIC KERNEL(TreeVerify)(
    const device T* in_proj,
    const device float* conv_weight,
    const device float* bias OPTIONAL(has_bias),
    const device float* base_state,
    const device float* a_log,
    const device float* dt_bias,
    const device TrieNode* trie,
    const device float* h0,
    const device float* norm_weight,
    device T* o,
    device T* k_out,
    device T* v_out,
    device float* beta_out,
    device float* log_decay_out,
    device int8_t* q_out OPTIONAL(hadamard_size != 0),
    device float* scales_out OPTIONAL(hadamard_size != 0),
    const device int32_t* rht_factors OPTIONAL(hadamard_size != 0),
    constant const float& norm_epsilon,
    constant const float& activation_alpha,
    constant const uint& tree_size,
    constant const uint& num_k_heads,
    constant const uint& num_v_heads,
    constant const uint& head_v_dim,
    const bool has_bias SPECIALIZE,
    const ActivationType act_type SPECIALIZE,
    const uint hadamard_size SPECIALIZE,
    const bool grouped_by_weight_nibble SPECIALIZE,
    threadgroup T q_tile[TOKENS * QK_STRIDE],
    threadgroup T k_tile[TOKENS * QK_STRIDE],
    threadgroup float a_tile[TOKENS * TOKENS],
    threadgroup float qkd_tile[TOKENS * TOKENS],
    threadgroup float a_inverse[TOKENS * TOKENS],
    threadgroup float row_prefix[TOKENS],
    threadgroup float row_beta[TOKENS],
    threadgroup float row_decay[TOKENS],
    threadgroup uint trie_start[TOKENS],
    threadgroup uint trie_end[TOKENS],
    const ThreadContext thread_context,
    const uint hv_idx GROUPS(num_v_heads),
    const uint thread_idx THREADS(SIMDGROUPS * METAL_SIMD_SIZE)
) {
  using Ops = SimdgroupFragmentOps;
  using KeyChannels = typename TreeConvolution<T>::KeyChannels;
  using ValueChannels = vec<T, VALUE_CHANNELS_PER_LANE>;
  constexpr uint PREFETCH_STEPS = 40 / TOKENS;
  constexpr ushort TOKEN_FRAGMENTS = TOKENS / Ops::FRAGMENT_COLS;
  using GramAccFragment = Fragment<float, TOKEN_FRAGMENTS, TOKEN_FRAGMENTS, Ops>;
  using ValueFragment = Fragment<float, VALUE_COLS / Ops::FRAGMENT_ROWS, TOKEN_FRAGMENTS, Ops>;
  using StateFragment = OperandFragment<float, VALUE_COLS / Ops::FRAGMENT_ROWS, 1, Ops>;
  using BlockRightFragment = OperandFragment<float, TOKEN_FRAGMENTS, TOKEN_FRAGMENTS, Ops, ReadTranspose>;

  const ushort lane = thread_context.simd_lane_id;
  const uint simdgroup_idx = thread_context.simdgroup_index;
  const bool is_value_simdgroup = simdgroup_idx != 0;
  const uint groups_per_head = num_v_heads / num_k_heads;
  const uint hk_idx = hv_idx / groups_per_head;
  const uint key_dim = num_k_heads * HEAD_K_DIM;
  const uint value_dim = num_v_heads * head_v_dim;
  const uint conv_dim = 2 * key_dim + value_dim;
  const uint total_proj_dim = conv_dim + value_dim + 2 * num_v_heads;
  const uint value_base = hv_idx * head_v_dim;
  const uint dv_base = (simdgroup_idx - 1) * VALUE_COLS;
  const short valid_tokens = short(tree_size);
  const TreeConvolution<T> conv{in_proj, conv_weight, bias, base_state, total_proj_dim, has_bias};
  const auto load_qk_fragment = [&](thread auto& frag, auto base)
                                    UZU_ALWAYS_INLINE { frag.load_from(lane, fragment_source(base, int(QK_STRIDE))); };

  const bool lane_valid = lane < tree_size;
  const TrieNode node = lane_valid ? trie[lane] : TrieNode{.trie_start = 1, .trie_end = 0, .parent = -1};
  const ConvAncestors ancestors(node.parent);

  ValueFragment v_frag;
  if (is_value_simdgroup) {
    v_frag.map_coords(lane, [&](short value_col, short token, float) UZU_ALWAYS_INLINE {
      const ConvRows rows = ancestors.input_rows(token);
      if (token >= valid_tokens) {
        return 0.0f;
      }
      const uint dv = dv_base + value_col;
      const T value = conv.value(2 * key_dim + value_base + dv, rows);
      v_out[value_base + token * value_dim + dv] = value;
      return float(value);
    });
  }

  const uint key_col = lane * KEY_CHANNELS_PER_LANE;
  const uint key_channel = hk_idx * HEAD_K_DIM + key_col;
  const bool writes_key = hv_idx % groups_per_head == 0;
  for (uint token = simdgroup_idx; token < TOKENS; token += SIMDGROUPS) {
    KeyChannels q(0), k(0);
    if (token < tree_size) {
      conv.prepare_qk(key_channel, key_dim, ancestors.input_rows(token), q, k);
      if (writes_key) {
        *reinterpret_cast<device KeyChannels*>(k_out + token * key_dim + key_channel) = k;
      }
    }
    const uint offset = token * QK_STRIDE + key_col;
    *reinterpret_cast<threadgroup KeyChannels*>(q_tile + offset) = q;
    *reinterpret_cast<threadgroup KeyChannels*>(k_tile + offset) = k;
  }

  const device float* h0_rows = h0 + (value_base + dv_base) * HEAD_K_DIM;
  StateFragment prefetched_h0[PREFETCH_STEPS];
  if (is_value_simdgroup) {
    METAL_PRAGMA_UNROLL
    for (ushort step = 0; step < PREFETCH_STEPS; ++step) {
      prefetched_h0[step].load_from(lane, fragment_source(h0_rows + step * Ops::FRAGMENT_ROWS, int(HEAD_K_DIM)));
    }
  }

  {
    const device T* gate_row = in_proj + lane * total_proj_dim + conv_dim + value_dim;
    const float lane_beta = lane_valid ? gdn_beta(float(gate_row[hv_idx])) : 0.0f;
    const float lane_log_decay =
        lane_valid ? gdn_log_decay(a_log[hv_idx], dt_bias[hv_idx], float(gate_row[num_v_heads + hv_idx])) : 0.0f;
    if (simdgroup_idx == 0) {
      if (lane < TOKENS) {
        trie_start[lane] = node.trie_start;
        trie_end[lane] = node.trie_end;
      }
      if (lane_valid) {
        beta_out[lane * num_v_heads + hv_idx] = lane_beta;
        log_decay_out[lane * num_v_heads + hv_idx] = lane_log_decay;
      }
    }
    for (uint row = simdgroup_idx; row < TOKENS; row += SIMDGROUPS) {
      const float sum = simd_sum((row >= node.trie_start && row <= node.trie_end) ? lane_log_decay : 0.0f);
      const float beta = simd_shuffle(lane_beta, ushort(row));
      if (lane == 0) {
        const bool row_valid = row < tree_size;
        row_prefix[row] = row_valid ? sum : 0.0f;
        row_decay[row] = row_valid ? exp(sum) : 1.0f;
        row_beta[row] = row_valid ? beta : 0.0f;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  ValueFragment kh0;
  ValueFragment qh0;
  kh0.clear();
  qh0.clear();
  if (!is_value_simdgroup) {
    using GramLeftFragment = OperandFragment<float, TOKEN_FRAGMENTS, 1, Ops>;
    using GramRightFragment = OperandFragment<float, 1, TOKEN_FRAGMENTS, Ops, ReadTranspose>;
    GramAccFragment kk, qk;
    kk.clear();
    qk.clear();
    _Pragma("clang loop unroll_count(2)") for (ushort step = 0; step < HEAD_K_DIM / Ops::FRAGMENT_ROWS; ++step) {
      const uint kb = step * Ops::FRAGMENT_ROWS;
      GramLeftFragment k_left, q_left;
      GramRightFragment k_right;
      load_qk_fragment(k_left, k_tile + kb);
      load_qk_fragment(q_left, q_tile + kb);
      load_qk_fragment(k_right, k_tile + kb);
      fragment_mma(kk, k_left, k_right);
      fragment_mma(qk, q_left, k_right);
    }
    GramAccFragment::zip_for_each_coord(
        lane,
        [&](ushort row, ushort col, thread float& kk_value, thread float& qk_value) UZU_ALWAYS_INLINE {
          const bool in_subtree = row >= trie_start[col] && row <= trie_end[col];
          const float decay = exp(row_prefix[row] - row_prefix[col]);
          kk_value = in_subtree && row != col ? row_beta[row] * decay * kk_value : 0.0f;
          qk_value = in_subtree ? decay * qk_value : 0.0f;
        },
        kk,
        qk
    );
    kk.store(lane, a_tile, int(TOKENS));
    qk.store(lane, qkd_tile, int(TOKENS));
    simdgroup_barrier(mem_flags::mem_threadgroup);
    invert_lower_triangular_block<TOKENS>(a_inverse, a_tile, tree_size, lane);
  } else {
    using TokenRightFragment = OperandFragment<float, 1, TOKEN_FRAGMENTS, Ops, ReadTranspose>;
    METAL_PRAGMA_UNROLL
    for (ushort step = 0; step < HEAD_K_DIM / Ops::FRAGMENT_ROWS; ++step) {
      const uint kb = step * Ops::FRAGMENT_ROWS;
      StateFragment h0_frag;
      TokenRightFragment k_right;
      TokenRightFragment q_right;
      if (step < PREFETCH_STEPS) {
        h0_frag = prefetched_h0[step];
      } else {
        h0_frag.load_from(lane, fragment_source(h0_rows + kb, int(HEAD_K_DIM)));
      }
      load_qk_fragment(k_right, k_tile + kb);
      load_qk_fragment(q_right, q_tile + kb);
      fragment_mma(kh0, h0_frag, k_right);
      fragment_mma(qh0, h0_frag, q_right);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (is_value_simdgroup) {
    ValueFragment::zip_for_each_coord(
        lane,
        [&](ushort, ushort token, thread float& kh0_value, thread float& v_value)
            UZU_ALWAYS_INLINE { kh0_value = row_beta[token] * (v_value - row_decay[token] * kh0_value); },
        kh0,
        v_frag
    );
    BlockRightFragment ainv_right;
    ainv_right.load_from(lane, fragment_source(a_inverse, int(TOKENS)));
    ValueFragment u;
    u.clear();
    fragment_mma(u, kh0, ainv_right);

    qh0.map_coords(lane, [&](short, short token, float value) UZU_ALWAYS_INLINE { return value * row_decay[token]; });
    BlockRightFragment qkd_right;
    qkd_right.load_from(lane, fragment_source(qkd_tile, int(TOKENS)));
    fragment_mma(qh0, u, qkd_right);
    // Reuse the Q tile and round before RMS normalization.
    qh0.map_coords(lane, [&](short value_col, short token, float value) UZU_ALWAYS_INLINE {
      q_tile[token * OUT_STRIDE + dv_base + value_col] = static_cast<T>(value);
      return value;
    });
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint dv = lane * VALUE_CHANNELS_PER_LANE;
  for (uint token = simdgroup_idx; token < tree_size; token += SIMDGROUPS) {
    float values[VALUE_CHANNELS_PER_LANE];
    float square_sum = 0.0f;
    METAL_PRAGMA_UNROLL
    for (uint j = 0; j < VALUE_CHANNELS_PER_LANE; ++j) {
      values[j] = float(q_tile[token * OUT_STRIDE + dv + j]);
      square_sum += values[j] * values[j];
    }
    const float inv_rms = rsqrt(simd_sum(square_sum) / float(head_v_dim) + norm_epsilon);
    const device T* z_row = in_proj + token * total_proj_dim + conv_dim + value_base + dv;
    ValueChannels result;
    METAL_PRAGMA_UNROLL
    for (uint j = 0; j < VALUE_CHANNELS_PER_LANE; ++j) {
      const float z_i = float(z_row[j]);
      const float z_gate = activate(z_i, act_type, activation_alpha);
      result[j] = static_cast<T>(values[j] * inv_rms * norm_weight[dv + j] * z_gate);
    }
    *reinterpret_cast<device ValueChannels*>(o + value_base + token * value_dim + dv) = result;
    // The out projection's ActivationTransform on the rounded output; one simdgroup holds one head, one scale group.
    if (hadamard_size != 0) {
      const float4 signed_values = float4(result) * float4(load_vec4(rht_factors + value_base + dv));
      store_quantized_activation_vector(
          hadamard::simdgroup_transform_vector(lane, signed_values, hadamard_size),
          lane,
          true,
          value_base + dv,
          value_dim,
          token,
          HEAD_V_DIM,
          grouped_by_weight_nibble,
          false,
          HEAD_V_DIM,
          q_out,
          scales_out,
          nullptr
      );
    }
  }
}
