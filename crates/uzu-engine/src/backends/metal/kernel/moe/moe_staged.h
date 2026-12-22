#pragma once

#include "../common/mega.h"
#include "../generated/matmul.h"
#include "moe_common.h"

using uzu::matmul::MetalMatmul;

constexpr bool staged_is_mxu(MetalMatmul matmul) {
  return matmul == MetalMatmul::Mxu16x16x16 || matmul == MetalMatmul::Mxu8x16x16;
}

struct StagedChunk {
  uint expert, pair_start, count;
};

struct StagedSync {
  alignas(64) atomic_uint chunk_count;
  alignas(64) atomic_uint gate_up_queue;
  alignas(64) atomic_uint down_queue;
};
static_assert(sizeof(StagedSync) == 3 * 64);

template <uint N>
METAL_FUNC void store_accum(
    device atomic_float* accum,
    bool grouped,
    uint2 pair,
    uint h_row,
    uint model_dim,
    uint col,
    vec<float, N> v
) {
  auto dst = accum + size_t(grouped ? pair.x : h_row) * model_dim + col;
  UZU_UNROLL(full)
  for (uint j = 0; j < N; ++j) {
    if (grouped)
      atomic_fetch_add_explicit(dst + j, v[j], memory_order_relaxed);
    else
      atomic_store_explicit(dst + j, v[j], memory_order_relaxed);
  }
}

METAL_FUNC WorkChunk decode_staged_chunk(
    uint b,
    uint blocks,
    const device uint* routes,
    const device StagedChunk* chunks,
    uint num_shared,
    uint num_active,
    uint batch_dim,
    uint chunk_size,
    bool grouped
) {
  if (!grouped) {
    uint work = b / blocks;
    return WorkChunk{routes[work], b % blocks, ((work / num_active) << 8) | (work % num_active), 1, false};
  }
  uint shared_chunks = div_ceil(batch_dim, chunk_size);
  uint shared_blocks = num_shared * shared_chunks * blocks;
  if (b < shared_blocks) {
    uint ec = b / blocks;
    uint tok = (ec % shared_chunks) * chunk_size;
    uint expert = ec / shared_chunks;
    return WorkChunk{expert, b % blocks, (tok << 8) | expert, min(chunk_size, batch_dim - tok), false};
  }
  uint rel = b - shared_blocks;
  StagedChunk chunk = chunks[rel / blocks];
  return WorkChunk{chunk.expert, rel % blocks, chunk.pair_start, chunk.count, true};
}

template <bool MXU, typename StageT, typename InputRow>
METAL_FUNC void project_mirai_s_to_tgm(
    uint batch_dim,
    WorkChunk w,
    const device uint* routes,
    TailBitingSlice mat,
    const device uint4* input,
    const device float2* input_scales,
    uint row0,
    uint lane,
    InputRow input_row,
    threadgroup StageT* dst,
    uint row_stride,
    uint col_base
) {
  if constexpr (MXU) {
    const bool cache_l2 = !w.grouped && batch_dim > 32u;
    auto store = [&](uint i, uint col, float4 v) {
      *reinterpret_cast<threadgroup vec<StageT, 4>*>(dst + i * row_stride + col_base + col) = vec<StageT, 4>(v);
    };
    if (w.chunk_m > 16u)
      project_mirai_s_nax_int8<2, false>(routes, w, mat, input, input_scales, row0, cache_l2, lane, input_row, store);
    else
      project_mirai_s_nax_int8<1, false>(routes, w, mat, input, input_scales, row0, cache_l2, lane, input_row, store);
  } else {
    project_mirai_s_simd(routes, w, mat, input, row0, 0u, w.chunk_m, lane, input_row, [&](uint t, uint col, float v) {
      dst[t * row_stride + col_base + col] = StageT(v);
    });
  }
}
