#include <metal_stdlib>
#include "../../common/defines.h"
#include "../../common/dsl.h"
#include "../../common/thread_context.h"
#include "../../matmul/common/fragment.h"
#include "../../matmul/common/mxu_fragment/ops.h"
#include "../../matmul/common/simdgroup_fragment_ops.h"
#include "../common/prep.h"
#include "../common/tri_inv.h"

using namespace metal;
using namespace uzu::matmul;

#define BLOCK_SIZE 16u
#define COL_TILE 32u
#define MAX_BLOCKS 4u
#define A_TILE_COUNT 6u
#define MAX_GROUPS 4u
#define PRECOMPUTE_THREADS 128

// in_proj:          [suffix_len, total_proj_dim]; raw q at 0, raw k at key_dim, gates at 2 * key_dim + 2 * value_dim.
// token_scales_out: [num_v_heads, suffix_len] float4 for OutputAndState: beta, exp(g) / |k|,
//                   exp(g) / (|q| sqrt(HEAD_K_DIM)), exp(g_chunk_end - g) / |k|; g is the chunk-local log decay sum.
// qk_scaled_out:    [chunks, num_v_heads, CHUNK, CHUNK] decay-scaled causal Q K^T.
// t_out:            [chunks, num_v_heads, CHUNK, CHUNK] dense T = (I + A)^-1, bf16.
//
// One threadgroup owns one (chunk, k-head); simdgroup b owns block row b. Raw q and k are exact matrix operands; the
// inverse norms scale the products. Per grouped v-head:
// 1. g = prefix sum of log_decay.
// 2. qk_scaled = exp(g_r - g_c) * iq_r * ik_c * Q K^T for c <= r.
// 3. A = beta_r * exp(g_r - g_c) * ik_r * ik_c * K K^T for c < r.
// 4. T = (I + A)^-1 by block forward substitution.
template <typename T, uint HEAD_K_DIM, uint CHUNK_SIZE>
VARIANTS(T, float, bfloat)
VARIANTS(HEAD_K_DIM, 128)
VARIANTS(CHUNK_SIZE, 64)
KERNEL(DeltaNetChunkedPrecompute)(
    device const T* in_proj,
    device const float* a_log,
    device const float* dt_bias,
    device float4* token_scales_out,
    device float* qk_scaled_out,
    device bfloat* t_out,
    constant const uint& num_v_heads,
    constant const uint& num_k_heads,
    constant const uint& key_dim,
    constant const uint& value_dim,
    constant const uint& suffix_len,
    threadgroup float a_tiles[A_TILE_COUNT * BLOCK_SIZE * COL_TILE],
    threadgroup float diag_inverses[MAX_BLOCKS * BLOCK_SIZE * BLOCK_SIZE],
    threadgroup float g_tiles[MAX_GROUPS * CHUNK_SIZE],
    threadgroup float beta_tiles[MAX_GROUPS * CHUNK_SIZE],
    threadgroup float k_inv_norm_tile[CHUNK_SIZE],
    threadgroup float q_inv_norm_tile[CHUNK_SIZE],
    const ThreadContext thread_context,
    const uint chunk_idx GROUPS(suffix_len.div_ceil(CHUNK_SIZE)),
    const uint hk_idx GROUPS(num_k_heads),
    const uint thread_idx THREADS(PRECOMPUTE_THREADS)
) {
  using Ops = SimdgroupFragmentOps;
  using GramOps = MxuFragmentOps<>;
  constexpr ushort ROW_FRAGMENTS = BLOCK_SIZE / Ops::FRAGMENT_ROWS;
  constexpr ushort GRAM_ROW_FRAGMENTS = BLOCK_SIZE / GramOps::FRAGMENT_ROWS;
  constexpr ushort GRAM_COL_FRAGMENTS = COL_TILE / GramOps::FRAGMENT_COLS;
  constexpr ushort GRAM_ROW_SLOTS = GRAM_ROW_FRAGMENTS * GramOps::THREAD_ELEMENT_ROWS;
  using GramAccFragment = Fragment<float, GRAM_ROW_FRAGMENTS, GRAM_COL_FRAGMENTS, GramOps>;
  using GramLeftFragment = OperandFragment<T, GRAM_ROW_FRAGMENTS, 1, GramOps>;
  using GramRightFragment = OperandFragment<T, 1, GRAM_COL_FRAGMENTS, GramOps>;
  using GramRowFragment = Fragment<float, GRAM_ROW_FRAGMENTS, 1, GramOps>;

  using TileFragment = Fragment<float, ROW_FRAGMENTS, ROW_FRAGMENTS, Ops>;

  static_assert(HEAD_K_DIM % GramOps::FRAGMENT_ROWS == 0, "HEAD_K_DIM must align to fragment K");
  constexpr uint num_blocks = CHUNK_SIZE / BLOCK_SIZE;
  static_assert(num_blocks == MAX_BLOCKS, "one simdgroup per block row");

  const uint lane = thread_context.simd_lane_id;
  const uint block_idx = thread_context.simdgroup_index;
  // First A tile of block row b in threadgroup memory: rows hold b / 2 + 1 tiles.
  auto tile_base = [](uint b) UZU_ALWAYS_INLINE { return b < 2 ? b : 2 * b - 2; };

  const uint chunk_token_base = chunk_idx * CHUNK_SIZE;
  const uint valid_tokens = min(uint(CHUNK_SIZE), suffix_len - chunk_token_base);
  const uint groups_per_head = num_v_heads / num_k_heads;
  const uint row_base = block_idx * BLOCK_SIZE;
  const uint row_token_base = chunk_token_base + row_base;
  const uint valid_rows = valid_tokens > row_base ? min(BLOCK_SIZE, valid_tokens - row_base) : 0u;
  const uint num_col_tiles = block_idx / 2 + 1;

  const uint conv_dim = 2 * key_dim + value_dim;
  const uint total_proj_dim = conv_dim + value_dim + 2 * num_v_heads;

  // Simdgroup b loads the gates of grouped v-head b ahead of the MMA loop.
  constexpr uint decay_passes = CHUNK_SIZE / METAL_SIMD_SIZE;
  const bool has_group = block_idx < groups_per_head;
  const uint group_hv_idx = hk_idx * groups_per_head + block_idx;
  float decay_values[decay_passes];
  float beta_values[decay_passes];
  METAL_PRAGMA_UNROLL
  for (uint pass = 0; pass < decay_passes; ++pass) {
    const uint local = pass * METAL_SIMD_SIZE + lane;
    const bool valid = has_group && local < valid_tokens;
    const device T* gates = in_proj + (chunk_token_base + local) * total_proj_dim + conv_dim + value_dim + group_hv_idx;
    beta_values[pass] = valid ? gdn_beta(float(gates[0])) : 0.0f;
    decay_values[pass] =
        valid ? gdn_log_decay(a_log[group_hv_idx], dt_bias[group_hv_idx], float(gates[num_v_heads])) : 0.0f;
  }

  // K K^T and Q K^T of this block row up to the diagonal; tail tiles stay zero.
  GramAccFragment kk_acc[2];
  GramAccFragment qk_acc[2];
  GramRowFragment q_square;
  q_square.clear();
  METAL_PRAGMA_UNROLL
  for (uint c = 0; c < 2; ++c) {
    kk_acc[c].clear();
    qk_acc[c].clear();
  }
  if (valid_rows != 0) {
    const device T* q_rows = in_proj + row_token_base * total_proj_dim + hk_idx * HEAD_K_DIM;
    const device T* k_rows = q_rows + key_dim;
    for (uint k_block_start = 0; k_block_start < HEAD_K_DIM; k_block_start += GramOps::FRAGMENT_ROWS) {
      GramLeftFragment k_left;
      GramLeftFragment q_left;
      auto load_rows = [&](thread GramLeftFragment& operand, const device T* rows) UZU_ALWAYS_INLINE {
        operand.load_maybe_bounded(
            lane,
            rows + k_block_start,
            int(total_proj_dim),
            valid_rows == BLOCK_SIZE,
            valid_rows,
            GramOps::FRAGMENT_ROWS
        );
      };
      load_rows(k_left, k_rows);
      load_rows(q_left, q_rows);
      METAL_PRAGMA_UNROLL
      for (ushort i = 0; i < GramRowFragment::ELEMENTS_PER_FRAGMENT; ++i) {
        const float q_value = float(q_left.elements()[i]);
        q_square.elements()[i] += q_value * q_value;
      }
      METAL_PRAGMA_UNROLL
      for (uint c = 0; c < 2; ++c) {
        const uint col_base = c * COL_TILE;
        const uint tile_cols = min(uint(COL_TILE), uint(CHUNK_SIZE - col_base));
        const uint valid_cols = valid_tokens > col_base ? min(tile_cols, valid_tokens - col_base) : 0u;
        if (c < num_col_tiles && valid_cols != 0) {
          GramRightFragment k_right;
          const device T* k_cols =
              in_proj + (chunk_token_base + col_base) * total_proj_dim + key_dim + hk_idx * HEAD_K_DIM + k_block_start;
          auto k_source = fragment_source(k_cols, 1, int(total_proj_dim));
          k_right.load_from(
              lane,
              valid_cols == tile_cols ? k_source : k_source.bounded(GramOps::FRAGMENT_ROWS, valid_cols)
          );
          fragment_mma(kk_acc[c], k_left, k_right);
          fragment_mma(qk_acc[c], q_left, k_right);
        }
      }
    }
  }

  float q_inv_norm[GRAM_ROW_SLOTS];
  // K K^T has the squared norms of k on its diagonal; q's squared norms are summed from the Gram operands.
  METAL_PRAGMA_UNROLL
  for (uint c = 0; c < 2; ++c) {
    if (c < num_col_tiles) {
      kk_acc[c].map_coords(lane, [&](short r, short col_in_tile, float value) UZU_ALWAYS_INLINE {
        const uint row = row_base + uint(r);
        if (row == c * COL_TILE + uint(col_in_tile)) {
          k_inv_norm_tile[row] = row < valid_tokens ? qk_inv_norm(value) : 0.0f;
        }
        return value;
      });
    }
  }
  q_square.row_reduce(q_inv_norm, 0.0f, [](float a, float b) { return a + b; });
  const short2 gram_position = GramOps::get_position(ushort(lane));
  METAL_PRAGMA_UNROLL
  for (ushort slot = 0; slot < GRAM_ROW_SLOTS; ++slot) {
    q_inv_norm[slot] = qk_inv_norm(q_inv_norm[slot]) * rsqrt(float(HEAD_K_DIM));
    const uint row = row_base + uint(gram_position.y + slot * GramOps::THREAD_ELEMENT_ROW_STRIDE);
    if (gram_position.x == 0 && row < valid_tokens) {
      q_inv_norm_tile[row] = q_inv_norm[slot];
    }
  }

  if (has_group) {
    float carry = 0.0f;
    METAL_PRAGMA_UNROLL
    for (uint pass = 0; pass < decay_passes; ++pass) {
      const uint local = pass * METAL_SIMD_SIZE + lane;
      const float prefix = carry + simd_prefix_inclusive_sum(decay_values[pass]);
      g_tiles[block_idx * CHUNK_SIZE + local] = prefix;
      beta_tiles[block_idx * CHUNK_SIZE + local] = beta_values[pass];
      carry += simd_sum(decay_values[pass]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint item = thread_idx; item < groups_per_head * CHUNK_SIZE; item += PRECOMPUTE_THREADS) {
    const uint group = item / CHUNK_SIZE;
    const uint local = item % CHUNK_SIZE;
    if (local < valid_tokens) {
      const float g_token = g_tiles[item];
      const float g_last = g_tiles[group * CHUNK_SIZE + valid_tokens - 1];
      const float exp_g = fast::exp(g_token);
      token_scales_out[(hk_idx * groups_per_head + group) * suffix_len + chunk_token_base + local] = float4(
          beta_tiles[item],
          exp_g * k_inv_norm_tile[local],
          exp_g * q_inv_norm_tile[local],
          fast::exp(g_last - g_token) * k_inv_norm_tile[local]
      );
    }
  }
  float k_inv_norm_rows[GRAM_ROW_SLOTS];
  METAL_PRAGMA_UNROLL
  for (ushort slot = 0; slot < GRAM_ROW_SLOTS; ++slot) {
    k_inv_norm_rows[slot] =
        k_inv_norm_tile[row_base + uint(gram_position.y + slot * GramOps::THREAD_ELEMENT_ROW_STRIDE)];
  }

  threadgroup float* own_tiles = a_tiles + tile_base(block_idx) * (BLOCK_SIZE * COL_TILE);

  for (uint group = 0; group < groups_per_head; ++group) {
    const threadgroup float* g_tile = g_tiles + group * CHUNK_SIZE;
    const uint head_base = chunk_idx * num_v_heads + hk_idx * groups_per_head + group;
    METAL_PRAGMA_UNROLL
    for (uint c = 0; c < 2; ++c) {
      if (c < num_col_tiles) {
        const uint col_base = c * COL_TILE;
        const short2 tile_dims = short2(min(uint(COL_TILE), uint(CHUNK_SIZE - col_base)), BLOCK_SIZE);
        GramAccFragment scaled = qk_acc[c];
        scaled.map_coords(lane, [&](short r, short col_in_tile, float value) UZU_ALWAYS_INLINE {
          const uint row = row_base + uint(r);
          const uint col = col_base + uint(col_in_tile);
          if (row >= valid_tokens || col >= valid_tokens || col > row) {
            return 0.0f;
          }
          return value * fast::exp(g_tile[row] - g_tile[col]) * k_inv_norm_tile[col];
        });
        scaled.map_rows(q_inv_norm, [](float value, float row_scale) { return value * row_scale; });
        scaled.store_safe(
            lane,
            qk_scaled_out + head_base * CHUNK_SIZE * CHUNK_SIZE + row_base * CHUNK_SIZE + col_base,
            CHUNK_SIZE,
            tile_dims
        );
      }
    }
  }

  for (uint group = 0; group < groups_per_head; ++group) {
    const threadgroup float* g_tile = g_tiles + group * CHUNK_SIZE;
    const threadgroup float* beta_tile = beta_tiles + group * CHUNK_SIZE;
    const uint head_base = chunk_idx * num_v_heads + hk_idx * groups_per_head + group;

    METAL_PRAGMA_UNROLL
    for (uint c = 0; c < 2; ++c) {
      if (c < num_col_tiles) {
        const uint col_base = c * COL_TILE;
        GramAccFragment a = kk_acc[c];
        a.map_coords(lane, [&](short r, short col_in_tile, float value) UZU_ALWAYS_INLINE {
          const uint row = row_base + uint(r);
          const uint col = col_base + uint(col_in_tile);
          if (row >= valid_tokens || col >= valid_tokens || col >= row) {
            return 0.0f;
          }
          return beta_tile[row] * fast::exp(g_tile[row] - g_tile[col]) * k_inv_norm_tile[col] * value;
        });
        a.map_rows(k_inv_norm_rows, [](float value, float row_scale) { return value * row_scale; });
        a.store(lane, own_tiles + c * (BLOCK_SIZE * COL_TILE), COL_TILE);
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    invert_lower_triangular_block<BLOCK_SIZE, COL_TILE>(
        diag_inverses + block_idx * (BLOCK_SIZE * BLOCK_SIZE),
        own_tiles + (block_idx / 2) * (BLOCK_SIZE * COL_TILE) + (block_idx % 2) * BLOCK_SIZE,
        valid_rows,
        lane
    );

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Solve this simdgroup's 16-column slice of T; blocks above the slice are zero, solved blocks stay in registers.
    device bfloat* t_head = t_out + head_base * CHUNK_SIZE * CHUNK_SIZE + block_idx * BLOCK_SIZE;
    solve_lower_triangular_slice<BLOCK_SIZE, num_blocks, bfloat>(
        [&](uint b) UZU_ALWAYS_INLINE {
          return static_cast<const threadgroup float*>(a_tiles + tile_base(b) * (BLOCK_SIZE * COL_TILE));
        },
        [](const threadgroup float* row, uint m)
            UZU_ALWAYS_INLINE { return row + (m / 2) * (BLOCK_SIZE * COL_TILE) + (m % 2) * BLOCK_SIZE; },
        COL_TILE,
        diag_inverses,
        [&](uint b, thread TileFragment& t_block)
            UZU_ALWAYS_INLINE { t_block.store(lane, t_head + b * BLOCK_SIZE * CHUNK_SIZE, CHUNK_SIZE); },
        block_idx,
        lane
    );

    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
