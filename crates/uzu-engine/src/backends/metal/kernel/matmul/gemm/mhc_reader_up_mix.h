#pragma once

#include "../../common/dsl.h"
#include "../../common/defines.h"
#include "../../common/sigmoid.h"
#include "../../common/thread_context.h"
#include "../../hadamard_transform/hadamard_transform.h"
#include "../generated/gemm.h"

#include "common/gemm_tiling.h"
#include "common/mxu_mma_core.h"

using namespace metal;
using namespace uzu::gemm;

namespace {

UZU_CONST uint MODEL_DIM = 2048;
UZU_CONST uint STREAM_COUNT = 4;
UZU_CONST uint TILE_ROWS = 32;
UZU_CONST uint TILE_COLS = 32;
UZU_CONST ushort ROWS_PER_HADAMARD_PASS = METAL_SIMD_SIZE / hadamard::LANES_PER_BLOCK;

static METAL_FUNC void rotate_logit_tile(
    threadgroup bfloat* tile,
    const device int32_t* rht_factors,
    const uint simd_lane_id
) {
  const ushort lane_row = ushort(simd_lane_id / hadamard::LANES_PER_BLOCK);
  const ushort lane_column = ushort(simd_lane_id % hadamard::LANES_PER_BLOCK) * hadamard::VECTOR_SIZE;
  METAL_PRAGMA_NO_UNROLL
  for (ushort first_row = 0; first_row < TILE_ROWS; first_row += ROWS_PER_HADAMARD_PASS) {
    const ushort row = first_row + lane_row;
    const uint offset = uint(row) * TILE_COLS + lane_column;
    const float4 values = float4(load_vec4(tile + offset));
    const float4 rotated = hadamard::simdgroup_transform_vector(ushort(simd_lane_id), values, TILE_COLS);
    const float4 signs = float4(load_vec4(rht_factors + lane_column));
    const vec<bfloat, 4> result = vec<bfloat, 4>(rotated * signs);
    *reinterpret_cast<threadgroup packed_vec<bfloat, 4>*>(tile + offset) = result;
  }
}

template <bool APPLY_OUTPUT_H32, bool BOUNDED_TAIL = false>
static METAL_FUNC void reader_up_mix(
    const device bfloat* b,
    const device bfloat* b_scales,
    bool signed_codes,
    const device int8_t* a_int8,
    const device float* a_scales,
    const device int32_t* up_rht_factors,
    const device bfloat* streams,
    const device int32_t* mix_rht_factors,
    device bfloat* output,
    const constant uzu::matmul::GemmParams* params,
    threadgroup bfloat* logits_shared,
    uint group_x,
    uint group_y,
    const ThreadContext thread_context
) {
  using LeftOperand = operands::LeftOperandFor<GemmAPrologueKind::Int8Symmetric, bfloat, 128, false>;
  using RightOperand = operands::RightOperandFor<GemmBPrologueKind::ScaleSymmetricDequant, 8, 64, bfloat>;
  using Core = MxuMmaCore<bfloat, GemmTiling::Tile64x64x256_Simdgroups2x2, true, LeftOperand, RightOperand>;
  static_assert(Core::SIMDGROUPS_PER_ROW == 2 && Core::SIMDGROUPS_PER_COLUMN == 2);
  static_assert(Core::SIMDGROUPS_PER_K == 1 && Core::SIMDGROUP_BLOCK_M == TILE_ROWS);
  static_assert(Core::SIMDGROUP_BLOCK_N == TILE_COLS && Core::THREADGROUP_BLOCK_K == 64);

  const uint stream = thread_context.simdgroup_index;
  const uint channel_start = group_x * TILE_COLS;
  const uint nominal_row_start = group_y * TILE_ROWS;
  const uint row_start = BOUNDED_TAIL ? min(nominal_row_start, params->M - TILE_ROWS) : nominal_row_start;
  const size_t absolute_column = size_t(stream) * MODEL_DIM + channel_start;
  const schedules::TileContext tile_context{
      .simdgroup_limit_m = short(TILE_ROWS),
      .simdgroup_limit_n = short(TILE_COLS),
      .block_col = absolute_column,
      .tile_col_offset = 0,
      .tile_block_cols = ushort(TILE_COLS),
      .k_offset = 0,
      .abs_row_base = row_start,
  };
  const GemmAlignment alignment(GemmAlignment::M | GemmAlignment::N | GemmAlignment::K);
  const auto left = operands::pack_left<LeftOperand, bfloat>(nullptr, a_int8, a_scales, nullptr, nullptr);
  const auto right = operands::pack_right<RightOperand, bfloat>(
      b,
      b_scales,
      nullptr,
      nullptr,
      signed_codes,
      false,
      GemmBLayout::MxuTiled
  );

  auto accumulator = Core::Schedule::template launch<Core, true, true>(
      left,
      right,
      logits_shared,
      params,
      tile_context,
      alignment,
      thread_context
  );
  if (!accumulator
           .template reduce_k_slices<1, 1>(reinterpret_cast<threadgroup float*>(logits_shared), thread_context)) {
    return;
  }

  threadgroup bfloat* stream_logits = logits_shared + stream * TILE_ROWS * TILE_COLS;
  accumulator.template store_safe<true, true>(
      thread_context.simd_lane_id,
      stream_logits,
      int(TILE_COLS),
      short2(TILE_COLS, TILE_ROWS)
  );
  threadgroup_barrier(mem_flags::mem_threadgroup);

  rotate_logit_tile(stream_logits, up_rht_factors + absolute_column, thread_context.simd_lane_id);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const ushort lane_row = ushort(thread_context.simd_lane_id / hadamard::LANES_PER_BLOCK);
  const ushort lane_column = ushort(thread_context.simd_lane_id % hadamard::LANES_PER_BLOCK) * hadamard::VECTOR_SIZE;
  const uint simdgroup_row_start = row_start + stream * 8;
  METAL_PRAGMA_UNROLL
  for (ushort row_pass = 0; row_pass < 8; row_pass += ROWS_PER_HADAMARD_PASS) {
    const uint row = simdgroup_row_start + row_pass + lane_row;
    const uint channel = channel_start + lane_column;
    const uint stream_row_offset = row * STREAM_COUNT * MODEL_DIM;
    float4 sum = 0.0f;
    METAL_PRAGMA_UNROLL
    for (uint source_stream = 0; source_stream < STREAM_COUNT; ++source_stream) {
      const uint stream_index = stream_row_offset + source_stream * MODEL_DIM + channel;
      const uint logits_index = source_stream * TILE_ROWS * TILE_COLS + (row - row_start) * TILE_COLS + lane_column;
      const float4 values = float4(load_vec4(streams + stream_index));
      const float4 logits = float4(load_vec4(logits_shared + logits_index));
      METAL_PRAGMA_UNROLL
      for (ushort element = 0; element < hadamard::VECTOR_SIZE; ++element) {
        sum[element] += sigmoid_gate(values[element], logits[element]);
      }
    }
    const float4 mixed = sum / float(STREAM_COUNT);
    if constexpr (APPLY_OUTPUT_H32) {
      const float4 signed_mixed = mixed * float4(load_vec4(mix_rht_factors + channel));
      const float4 rotated =
          hadamard::simdgroup_transform_vector(ushort(thread_context.simd_lane_id), signed_mixed, TILE_COLS);
      if (!BOUNDED_TAIL || row >= nominal_row_start) {
        store_vec4(output + row * MODEL_DIM + channel, rotated);
      }
    } else {
      if (!BOUNDED_TAIL || row >= nominal_row_start) {
        store_vec4(output + row * MODEL_DIM + channel, mixed);
      }
    }
  }
}

} // namespace
