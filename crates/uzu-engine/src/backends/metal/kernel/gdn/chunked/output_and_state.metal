#include <metal_stdlib>
#include "../../common/defines.h"
#include "../../common/dsl.h"
#include "../../common/thread_context.h"
#include "../../matmul/common/fragment.h"
#include "../../matmul/common/mxu_fragment/ops.h"
#include "../../matmul/common/simdgroup_fragment_ops.h"

using namespace metal;
using namespace uzu::matmul;

#define OUTPUT_STATE_THREADS 128
#define OUTPUT_STATE_NUM_SIMDGROUPS (OUTPUT_STATE_THREADS / METAL_SIMD_SIZE)
#define OUTPUT_STATE_CHUNK 64
#define OUTPUT_STATE_KEY_TILE (HEAD_K_DIM / OUTPUT_STATE_NUM_SIMDGROUPS)

// in_proj:      [suffix_len, total_proj_dim]; raw (not normalized) q at 0, raw k at key_dim, V at 2*key_dim.
// token_scales: [num_v_heads, suffix_len] float4 from Precompute: beta, exp(g) / |k|, exp(g) / (|q| sqrt(HEAD_K_DIM)),
//               exp(g_last - g) / |k|. The inverse norms are folded into them.
// qk_scaled:    [chunks, num_v_heads, CHUNK, CHUNK] from Precompute.
// t_mat:        [chunks, num_v_heads, CHUNK, CHUNK] dense causal inverse, bf16.
// state:        [num_v_heads, head_v_dim, HEAD_K_DIM], f32 input/output.
// out:          [suffix_len, value_dim].
// ScratchT:     R/Vnew threadgroup storage precision.
//
// One threadgroup owns one (v-head, value-slice). It loads the state slice as
// S^T in threadgroup memory, then scans chunks (K and Q are the raw rows of in_proj):
// 1. R = beta * (V - (exp(g) / |k|) * K * S^T).
// 2. Vnew = T * R.
// 3. out = exp(g) / (|q| sqrt(d)) * Q * S^T + qk_scaled * Vnew.
// 4. S^T = exp(g_last) * S^T + K^T * ((exp(g_last - g) / |k|) * Vnew), the decay scaling the columns of Vnew.
template <typename T, typename O, typename ScratchT, uint HEAD_K_DIM, uint VT, bool USE_MXU>
VARIANTS(T, float, bfloat)
VARIANTS(O, float, bfloat)
VARIANTS(ScratchT, float, bfloat)
VARIANTS(HEAD_K_DIM, 128)
VARIANTS(VT, 32)
VARIANTS(USE_MXU, false, true)
KERNEL(DeltaNetChunkedOutputAndState)(
    device const T* in_proj,
    device const float4* token_scales,
    device const float* qk_scaled,
    device const bfloat* t_mat,
    device float* state,
    device O* out,
    constant const uint& num_v_heads,
    constant const uint& num_k_heads,
    constant const uint& head_v_dim,
    constant const uint& key_dim,
    constant const uint& value_dim,
    constant const uint& suffix_len,
    threadgroup float transposed_state_tile[HEAD_K_DIM * VT],
    threadgroup ScratchT residual_new_value_tile[OUTPUT_STATE_CHUNK * VT],
    const ThreadContext thread_context,
    const uint hv_idx GROUPS(num_v_heads),
    const uint value_tile_idx GROUPS(head_v_dim.div_ceil(VT)),
    const uint thread_idx THREADS(OUTPUT_STATE_THREADS)
) {
  using Ops = metal::conditional_t<USE_MXU, MxuFragmentOps<>, SimdgroupFragmentOps>;
  constexpr ushort FR = Ops::FRAGMENT_ROWS;
  constexpr ushort FC = Ops::FRAGMENT_COLS;
  static_assert(HEAD_K_DIM % FR == 0, "HEAD_K_DIM must be a multiple of fragment rows");
  static_assert(OUTPUT_STATE_CHUNK % FR == 0, "chunk size must be a multiple of fragment rows");
  static_assert(VT % FC == 0, "VT must be a multiple of fragment columns");
  static_assert(OUTPUT_STATE_KEY_TILE % FC == 0, "key tile must be a multiple of fragment columns");

  constexpr uint TOKEN_TILE = (VT >= 32) ? 16u : 32u;
  constexpr ushort TOKEN_FRAGMENTS = TOKEN_TILE / FR;
  constexpr ushort VALUE_FRAGMENTS = VT / FC;
  constexpr ushort KEY_FRAGMENTS = OUTPUT_STATE_KEY_TILE / FC;
  // Per-row terms are hoisted into row_* arrays: a lane owns rows lane_row + slot * ROW_STRIDE.
  constexpr ushort ROW_STRIDE = Ops::THREAD_ELEMENT_ROW_STRIDE;
  constexpr ushort ROW_SLOTS = Ops::THREAD_ELEMENT_ROWS;
  constexpr ushort TOKEN_ROW_SLOTS = TOKEN_FRAGMENTS * ROW_SLOTS;
  constexpr ushort QK_LOADS_IN_FLIGHT = 2;

  using TokenValueFragment = Fragment<float, TOKEN_FRAGMENTS, VALUE_FRAGMENTS, Ops>;
  using TokenTokenFragment = OperandFragment<float, TOKEN_FRAGMENTS, 1, Ops>;
  using TokenKeyFragment = OperandFragment<T, TOKEN_FRAGMENTS, 1, Ops>;
  using KeyValueFragment = OperandFragment<float, 1, VALUE_FRAGMENTS, Ops>;
  using ScratchKeyValueFragment = OperandFragment<ScratchT, 1, VALUE_FRAGMENTS, Ops>;
  using ValueKeyFragment = Fragment<float, VALUE_FRAGMENTS, KEY_FRAGMENTS, Ops>;
  using ValueTokenFragment = OperandFragment<float, VALUE_FRAGMENTS, 1, Ops>;
  using TokenKeyTileFragment = OperandFragment<T, 1, KEY_FRAGMENTS, Ops>;

  const uint lane = thread_context.simd_lane_id;
  const uint simdgroup_idx = thread_context.simdgroup_index;
  const uint value_base = value_tile_idx * VT;
  if (value_base >= head_v_dim) {
    return;
  }
  const short lane_row = Ops::get_position(ushort(lane)).y;
  const uint hk_idx = hv_idx / (num_v_heads / num_k_heads);
  const uint num_chunks = (suffix_len + OUTPUT_STATE_CHUNK - 1) / OUTPUT_STATE_CHUNK;
  const uint conv_dim = 2 * key_dim + value_dim;
  const uint total_proj_dim = conv_dim + value_dim + num_v_heads + num_v_heads;
  const device float4* token_scales_head = token_scales + hv_idx * suffix_len;

  // Load the initial state slice transposed into threadgroup memory:
  //   transposed_state_tile[key * VT + value] = state[(hv, value_base + value, key)]
  static_assert(VT * HEAD_K_DIM % OUTPUT_STATE_THREADS == 0, "every thread moves the same number of state values");
  for (uint idx = thread_idx; idx < VT * HEAD_K_DIM + thread_idx; idx += OUTPUT_STATE_THREADS) {
    const uint local_value_idx = idx / HEAD_K_DIM;
    const uint local_key_idx = idx - local_value_idx * HEAD_K_DIM;
    transposed_state_tile[local_key_idx * VT + local_value_idx] =
        state[(hv_idx * head_v_dim + value_base + local_value_idx) * HEAD_K_DIM + local_key_idx];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint token_tile_base = simdgroup_idx * TOKEN_TILE;
  for (uint chunk_idx = 0; chunk_idx < num_chunks; ++chunk_idx) {
    const uint token_base = chunk_idx * OUTPUT_STATE_CHUNK;
    const uint valid_tokens = token_base < suffix_len ? min(uint(OUTPUT_STATE_CHUNK), suffix_len - token_base) : 0u;
    const uint chunk_head_base = (chunk_idx * num_v_heads + hv_idx);
    const bool full_chunk = valid_tokens == OUTPUT_STATE_CHUNK;
    const uint valid_token_rows =
        token_tile_base < valid_tokens ? min(uint(TOKEN_TILE), valid_tokens - token_tile_base) : 0u;
    auto chunk_source = [&](auto source, const short rows, const short cols) {
      return full_chunk ? source : source.bounded(rows, cols);
    };

    TokenValueFragment output_acc;
    float row_beta[TOKEN_ROW_SLOTS];
    float row_q_scale[TOKEN_ROW_SLOTS];
    // -- R phase: R = beta (.) (V - e^g/|k| (.) (K . S^T)) into residual_new_value_tile ----------
    {
      TokenValueFragment residual_acc;
      residual_acc.clear();
      const device T* query_tile = in_proj + (token_base + token_tile_base) * total_proj_dim + hk_idx * HEAD_K_DIM;
      const device T* k_tile = query_tile + key_dim;
      output_acc.clear();
      for (uint key_block_start = 0; key_block_start < HEAD_K_DIM; key_block_start += FR) {
        TokenKeyFragment key_frag;
        TokenKeyFragment query_frag;
        KeyValueFragment state_frag;
        key_frag.load_from(
            lane,
            chunk_source(fragment_source(k_tile + key_block_start, int(total_proj_dim)), valid_token_rows, FR)
        );
        state_frag.load_from(lane, fragment_source(transposed_state_tile + key_block_start * VT, int(VT), 1));
        query_frag.load_from(
            lane,
            chunk_source(fragment_source(query_tile + key_block_start, int(total_proj_dim)), valid_token_rows, FR)
        );
        fragment_mma(residual_acc, key_frag, state_frag);
        fragment_mma(output_acc, query_frag, state_frag);
      }

      const device T* value_input_tile =
          in_proj + (token_base + token_tile_base) * total_proj_dim + 2 * key_dim + hv_idx * head_v_dim + value_base;
      // Load the BF16 V tile ahead of the row scales. A full FP32 tile adds register spills.
      constexpr bool LOAD_VALUE_FRAGMENT = USE_MXU && metal::is_same_v<T, bfloat>;
      Fragment<T, TOKEN_FRAGMENTS, VALUE_FRAGMENTS, Ops> values;
      if constexpr (LOAD_VALUE_FRAGMENT) {
        values.load_from(
            lane,
            chunk_source(fragment_source(value_input_tile, int(total_proj_dim)), valid_token_rows, VT)
        );
      }

      float row_k_scale[TOKEN_ROW_SLOTS];
      METAL_PRAGMA_UNROLL
      for (ushort slot = 0; slot < TOKEN_ROW_SLOTS; ++slot) {
        const uint row = uint(lane_row + slot * ROW_STRIDE);
        const uint token = token_base + token_tile_base + row;
        const bool valid = row < valid_token_rows;
        const float4 scales = valid ? token_scales_head[token] : float4(0.0f);
        row_beta[slot] = scales.x;
        row_k_scale[slot] = scales.y;
        row_q_scale[slot] = scales.z;
      }

      if constexpr (LOAD_VALUE_FRAGMENT) {
        TokenValueFragment::zip_for_each_coord(
            lane,
            [&](short row, short, thread float& sum, thread T& value) {
              const ushort slot = row / ROW_STRIDE;
              sum = uint(row) < valid_token_rows ? row_beta[slot] * (float(value) - row_k_scale[slot] * sum) : 0.0f;
            },
            residual_acc,
            values
        );
      } else {
        residual_acc.map_coords(lane, [&](short row, short col, float state_projection) {
          if (uint(row) >= valid_token_rows) {
            return 0.0f;
          }
          const float value_input = float(value_input_tile[uint(row) * total_proj_dim + uint(col)]);
          return row_beta[row / ROW_STRIDE] * (value_input - row_k_scale[row / ROW_STRIDE] * state_projection);
        });
      }
      residual_acc.store(lane, residual_new_value_tile + token_tile_base * VT, int(VT));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // -- Vnew phase: Vnew = T . R (dense bf16 T streamed from device) --------
    TokenValueFragment new_value_acc;
    {
      new_value_acc.clear();
      const device bfloat* causal_inv_rows =
          t_mat + chunk_head_base * OUTPUT_STATE_CHUNK * OUTPUT_STATE_CHUNK + token_tile_base * OUTPUT_STATE_CHUNK;
      // Skip fully upper-causal T tiles.
      const uint causal_col_end = min(uint(OUTPUT_STATE_CHUNK), token_tile_base + TOKEN_TILE);
      for (uint source_token_block_start = 0; source_token_block_start < causal_col_end;
           source_token_block_start += FR) {
        TokenTokenFragment causal_inv_frag;
        ScratchKeyValueFragment residual_frag;
        causal_inv_frag.load_from(
            lane,
            chunk_source(
                fragment_source(causal_inv_rows + source_token_block_start, int(OUTPUT_STATE_CHUNK)),
                valid_token_rows,
                FR
            )
        );
        residual_frag.load_from(
            lane,
            fragment_source(residual_new_value_tile + source_token_block_start * VT, int(VT), 1)
        );
        fragment_mma(new_value_acc, causal_inv_frag, residual_frag);
      }
    }
    // Barrier before overwriting residual_new_value_tile (R) with Vnew: all simdgroups must be
    // done reading R above.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    new_value_acc.store(lane, residual_new_value_tile + token_tile_base * VT, int(VT));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // -- Y phase: Y = e^g/(|q| sqrt(d)) (.) (Q . S^T) + A . Vnew ; cast+store to out -------
    {
      output_acc.map_coords(lane, [&](short row, short, float value) { return value * row_q_scale[row / ROW_STRIDE]; });

      const uint qk_tile_base =
          chunk_head_base * OUTPUT_STATE_CHUNK * OUTPUT_STATE_CHUNK + token_tile_base * OUTPUT_STATE_CHUNK;
      auto qk_source = [&](uint source_token_block_start) {
        return chunk_source(
            fragment_source(qk_scaled + qk_tile_base + source_token_block_start, int(OUTPUT_STATE_CHUNK)),
            valid_token_rows,
            FR
        );
      };
      // Skip fully upper-causal qk tiles.
      const uint causal_col_end = min(uint(OUTPUT_STATE_CHUNK), token_tile_base + TOKEN_TILE);
      // Load the qk fragments of a step together, ahead of the products that use them.
      for (uint step_start = 0; step_start < causal_col_end; step_start += QK_LOADS_IN_FLIGHT * FR) {
        TokenTokenFragment qk_frags[QK_LOADS_IN_FLIGHT];
        METAL_PRAGMA_UNROLL
        for (ushort slot = 0; slot < QK_LOADS_IN_FLIGHT; ++slot) {
          const uint source_token_block_start = step_start + slot * FR;
          if (source_token_block_start < causal_col_end) {
            qk_frags[slot].load_from(lane, qk_source(source_token_block_start));
          }
        }
        METAL_PRAGMA_UNROLL
        for (ushort slot = 0; slot < QK_LOADS_IN_FLIGHT; ++slot) {
          const uint source_token_block_start = step_start + slot * FR;
          if (source_token_block_start < causal_col_end) {
            ScratchKeyValueFragment new_value_frag;
            new_value_frag.load_from(
                lane,
                fragment_source(residual_new_value_tile + source_token_block_start * VT, int(VT), 1)
            );
            fragment_mma(output_acc, qk_frags[slot], new_value_frag);
          }
        }
      }

      const uint output_tile_base = (token_base + token_tile_base) * value_dim + hv_idx * head_v_dim + value_base;
      output_acc.store_maybe_bounded(
          lane,
          out + output_tile_base,
          int(value_dim),
          full_chunk,
          short2(short(VT), short(valid_token_rows))
      );
    }

    // No barrier before the update phase: it reads only Vnew and writes S^T, which Q . S^T no longer needs.
    // -- Update phase: S^T <- exp(g_last) . S^T + K^T . (decay_scale (.) Vnew) -----
    {
      const uint key_tile_base = simdgroup_idx * OUTPUT_STATE_KEY_TILE;

      ValueKeyFragment state_update_acc;
      state_update_acc.clear();
      for (uint source_token_block_start = 0; source_token_block_start < OUTPUT_STATE_CHUNK;
           source_token_block_start += FR) {
        const uint valid_source_tokens =
            source_token_block_start < valid_tokens ? min(uint(FR), valid_tokens - source_token_block_start) : 0u;
        ValueTokenFragment new_value_frag;
        TokenKeyTileFragment key_frag;
        new_value_frag.load_from(
            lane,
            chunk_source(
                fragment_source(residual_new_value_tile + source_token_block_start * VT, 1, int(VT)),
                short(VT),
                short(valid_source_tokens)
            )
        );
        const device T* k_tile = in_proj + (token_base + source_token_block_start) * total_proj_dim + key_dim +
                                 hk_idx * HEAD_K_DIM + key_tile_base;
        key_frag.load_from(
            lane,
            chunk_source(
                fragment_source(k_tile, int(total_proj_dim)),
                short(valid_source_tokens),
                short(OUTPUT_STATE_KEY_TILE)
            )
        );
        // beta is already folded into Vnew through R.
        new_value_frag.map_coords(lane, [&](short, short col, float value) {
          const uint token = token_base + source_token_block_start + uint(col);
          return uint(col) < valid_source_tokens ? value * token_scales_head[token].w : 0.0f;
        });
        fragment_mma(state_update_acc, new_value_frag, key_frag);
      }

      const float4 last_scales = token_scales_head[token_base + valid_tokens - 1];
      const float state_decay = last_scales.y / last_scales.w;
      state_update_acc.map_coords(lane, [&](short row, short col, float value) {
        return state_decay * transposed_state_tile[(key_tile_base + uint(col)) * VT + uint(row)] + value;
      });
      state_update_acc.store(lane, transposed_state_tile + key_tile_base * VT, 1, int(VT));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Write the final state slice back to device, transposing [K, VT] -> [V, K].
  for (uint idx = thread_idx; idx < VT * HEAD_K_DIM + thread_idx; idx += OUTPUT_STATE_THREADS) {
    const uint local_value_idx = idx / HEAD_K_DIM;
    const uint local_key_idx = idx - local_value_idx * HEAD_K_DIM;
    state[(hv_idx * head_v_dim + value_base + local_value_idx) * HEAD_K_DIM + local_key_idx] =
        transposed_state_tile[local_key_idx * VT + local_value_idx];
  }
}
