#pragma once

#include "../../../common/integral_constant.h"
#include "../../../common/thread_context.h"
#include "../../../hadamard_transform/hadamard_transform.h"
#include "../../common/fragment.h"
#include "gemm_rht.h"
#include "../../common/mxu_fragment/ops.h"
#include "../../../generated/matmul.h"
#include "../generated/gemm.h"
#include "block_geometry.h"
#include "gemm_tiling.h"
#include "operands.h"
#include "schedules/dense.h"
#include "schedules/integer.h"
#include "schedules/staged.h"
#include "schedules/tile_context.h"

using namespace metal;

namespace uzu {
namespace gemm {

template <
    typename OutputElementType_,
    GemmTiling GEMM_TILING,
    bool TRANSPOSE_B,
    typename LeftOperand,
    typename RightOperand_>
struct MxuMmaCore {
  using OutputElementType = OutputElementType_;
  using RightOperand = RightOperand_;
  using Left = LeftOperand;
  using Right = RightOperand;
  using LeftElementType = typename Left::ElementType;
  using RightElementType = typename Right::ElementType;
  using RightStageType = RightElementType;
  using RightComputeType = float;
  using LeftStorage = operands::LeftStorage<Left>;
  using RightStorage = operands::RightStorage<Right>;
  using FragmentOps = uzu::matmul::MxuFragmentOps<>;
  using Schedule = metal::conditional_t<
      !Left::QUANTIZED,
      metal::conditional_t<!Right::QUANTIZED, schedules::DenseSchedule, schedules::StagedSchedule>,
      schedules::IntegerSchedule<Left, Right>>;
  UZU_CONST GemmTiling TILING = GEMM_TILING;
  UZU_CONST ushort THREADGROUP_BLOCK_M = gemm_tiling_block_m(GEMM_TILING);
  UZU_CONST ushort THREADGROUP_BLOCK_N = gemm_tiling_block_n(GEMM_TILING);
  UZU_CONST ushort SIMDGROUPS_PER_ROW = gemm_tiling_simdgroups_per_row(GEMM_TILING);
  UZU_CONST ushort SIMDGROUPS_PER_COLUMN = gemm_tiling_simdgroups_per_column(GEMM_TILING);
  UZU_CONST ushort SIMDGROUPS_PER_K = gemm_tiling_simdgroups_per_k(GEMM_TILING);
  static_assert(SIMDGROUPS_PER_K == 1 || SIMDGROUPS_PER_ROW * SIMDGROUPS_PER_COLUMN == 1, "K slices share one tile");
  UZU_CONST ushort SIMDGROUP_BLOCK_M = THREADGROUP_BLOCK_M / SIMDGROUPS_PER_ROW;
  UZU_CONST ushort SIMDGROUP_BLOCK_N = THREADGROUP_BLOCK_N / SIMDGROUPS_PER_COLUMN;
  UZU_CONST ushort SIMDGROUP_BLOCK_K = Right::MMA_BLOCK_K;
  UZU_CONST bool TRANSPOSE_RIGHT = TRANSPOSE_B;
  UZU_CONST ushort THREADGROUP_BLOCK_K_FP = gemm_tiling_block_k(GEMM_TILING);
  static_assert(
      THREADGROUP_BLOCK_K_FP % SIMDGROUP_BLOCK_K == 0,
      "FP THREADGROUP_BLOCK_K must be a multiple of SIMDGROUP_BLOCK_K"
  );
  UZU_CONST ushort TILES_M = SIMDGROUP_BLOCK_M / uzu::matmul::MxuFragmentOps<>::FRAGMENT_ROWS;
  UZU_CONST ushort TILES_N = SIMDGROUP_BLOCK_N / uzu::matmul::MxuFragmentOps<>::FRAGMENT_COLS;
  UZU_CONST ushort TILES_K = SIMDGROUP_BLOCK_K / uzu::matmul::MxuFragmentOps<>::FRAGMENT_ROWS;

  UZU_CONST ushort THREADGROUP_BLOCK_K = Right::template outer_block_k<THREADGROUP_BLOCK_K_FP>();
  UZU_CONST ushort SHARED_STRIDE_B = THREADGROUP_BLOCK_K + 16 / sizeof(RightElementType);
  UZU_CONST ushort THREADGROUP_THREADS = SIMDGROUPS_PER_ROW * SIMDGROUPS_PER_COLUMN * METAL_SIMD_SIZE;

  using AccumulatorType = float;

  using AccumFragment = uzu::matmul::Fragment<AccumulatorType, TILES_M, TILES_N, FragmentOps>;

  static METAL_FUNC void run(
      LeftStorage left,
      RightStorage right,
      device OutputElementType* d,
      const constant uzu::matmul::GemmParams* params,
      GemmAlignment alignment,
      GemmDTransform output_transform,
      const device RightElementType* output_bias,
      const device int32_t* rht_factors,
      bool stage_rht,
      threadgroup RightElementType* b_shared,
      threadgroup float* rht_stage,
      const thread ThreadContext& thread_context
  ) {
    const uint partition = thread_context.threadgroup_position.z;
    const uint tile_y = thread_context.threadgroup_position.y;

    constexpr bool MAY_USE_MORTON = !Right::QUANTIZED;
    const uint2 tile = tile_id<MAY_USE_MORTON>(uint2(thread_context.threadgroup_position.x, tile_y), params);
    const auto geometry = ThreadgroupTileGeometry<THREADGROUP_BLOCK_M, THREADGROUP_BLOCK_N>::compute(tile, params);
    if (MAY_USE_MORTON && geometry.out_of_bounds) {
      return;
    }

    const size_t block_row = size_t(geometry.block_row_start);
    const size_t block_col = size_t(geometry.block_col_start);

    const ushort k_slice = ushort(thread_context.simdgroup_index) / (SIMDGROUPS_PER_ROW * SIMDGROUPS_PER_COLUMN);
    const ushort tile_index = ushort(thread_context.simdgroup_index) % (SIMDGROUPS_PER_ROW * SIMDGROUPS_PER_COLUMN);
    const uint k_offset =
        (partition * SIMDGROUPS_PER_K + k_slice) * params->aligned_inner_iterations * uint(THREADGROUP_BLOCK_K);

    const ushort tile_row_offset = SIMDGROUP_BLOCK_M * (tile_index / SIMDGROUPS_PER_COLUMN);
    const ushort tile_col_offset = SIMDGROUP_BLOCK_N * (tile_index % SIMDGROUPS_PER_COLUMN);

    device OutputElementType* d_simdgroup = d + size_t(partition) * size_t(params->M) * size_t(params->N) +
                                            block_row * params->leading_dimension_d + block_col +
                                            tile_row_offset * params->leading_dimension_d + tile_col_offset;

    const short simdgroup_limit_m =
        !Left::QUANTIZED && alignment.contains(GemmAlignment::M)
            ? SIMDGROUP_BLOCK_M
            : short(min(int(SIMDGROUP_BLOCK_M), int(params->M) - int(geometry.block_row_start + tile_row_offset)));
    const short simdgroup_limit_n =
        !Left::QUANTIZED && alignment.contains(GemmAlignment::N)
            ? SIMDGROUP_BLOCK_N
            : short(min(int(SIMDGROUP_BLOCK_N), int(params->N) - int(geometry.block_col_start + tile_col_offset)));

    const schedules::TileContext tile_context{
        .simdgroup_limit_m = simdgroup_limit_m,
        .simdgroup_limit_n = simdgroup_limit_n,
        .block_col = block_col,
        .tile_col_offset = tile_col_offset,
        .tile_block_cols = ushort(min(int(THREADGROUP_BLOCK_N), int(params->N) - int(geometry.block_col_start))),
        .k_offset = k_offset,
        .abs_row_base = uint(geometry.block_row_start) + tile_row_offset,
    };

    const bool simdgroup_rows_complete =
        (alignment.contains(GemmAlignment::M) || (simdgroup_limit_m == SIMDGROUP_BLOCK_M)) &&
        ((Right::QUANTIZED && SIMDGROUPS_PER_ROW == 1) || simdgroup_limit_m > 0);
    const bool simdgroup_columns_complete =
        (alignment.contains(GemmAlignment::N) || (simdgroup_limit_n == SIMDGROUP_BLOCK_N)) &&
        ((Right::QUANTIZED && SIMDGROUPS_PER_COLUMN == 1) || simdgroup_limit_n > 0);

    const bool apply_scale = output_transform.contains(GemmDTransform::SCALE);
    const bool apply_bias = output_transform.contains(GemmDTransform::BIAS);
    const bool apply_rht = output_transform.contains(GemmDTransform::RHT);
    const bool use_stage = SIMDGROUPS_PER_K > 1 || stage_rht;

    const device RightElementType* bias_simdgroup = output_bias + size_t(block_col) + size_t(tile_col_offset);

    // Reuse the FP32 K-partial storage so RHT sees the full accumulator precision.
    threadgroup float* partials = reinterpret_cast<threadgroup float*>(b_shared);
    threadgroup float* tile_stage = SIMDGROUPS_PER_K > 1 ? partials : rht_stage;
    if constexpr (SIMDGROUPS_PER_K > 1) {
      static_assert(Left::QUANTIZED, "K slices park their partials in b_shared, which int8 activations leave free");
      static_assert(THREADGROUP_BLOCK_N == HADAMARD_TRANSFORM_BLOCK_SIZE, "the staged RHT runs one stripe per row");
    }

    dispatch_bool(simdgroup_rows_complete, [&](auto aligned_m) {
      dispatch_bool(simdgroup_columns_complete, [&](auto aligned_n) {
        AccumFragment accumulator_tile = Schedule::template launch<MxuMmaCore, aligned_m.value, aligned_n.value>(
            left,
            right,
            b_shared,
            params,
            tile_context,
            alignment,
            thread_context
        );

        if (!accumulator_tile.template reduce_k_slices<SIMDGROUPS_PER_K, 1>(partials, thread_context)) {
          return;
        }

        if (apply_scale) {
          const AccumulatorType scale = AccumulatorType(params->ab_scale);
          accumulator_tile.map([&](auto value) { return value * scale; });
        }

        if (apply_rht && use_stage) {
          if constexpr (SIMDGROUPS_PER_K > 1) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
          }
          accumulator_tile.template store_safe<aligned_m.value, aligned_n.value>(
              thread_context.simd_lane_id,
              tile_stage + tile_row_offset * THREADGROUP_BLOCK_N + tile_col_offset,
              int(THREADGROUP_BLOCK_N),
              short2(simdgroup_limit_n, simdgroup_limit_m)
          );
          return;
        }

        if (apply_rht) {
          const ushort lane = thread_context.simd_lane_id;
          const short2 position = FragmentOps::get_position(lane);
          // Release each W2 stripe as it is transformed to avoid extra spills with output bias.
          const bool store_stripe = Right::BITS == 2 && apply_bias;
          const auto* factors = rht_factors + block_col + tile_col_offset;
          const auto output_value = [&](float4 value, short column) {
            const float4 sign = float4(load_vec4(factors + column));
            return apply_bias ? fma(value, sign, float4(load_vec4(bias_simdgroup + column))) : value * sign;
          };
          METAL_PRAGMA_UNROLL
          for (ushort row = 0; row < TILES_M; ++row) {
            METAL_PRAGMA_UNROLL
            for (ushort col = 0; col + 1 < TILES_N; col += 2) {
              const short x = col * FragmentOps::FRAGMENT_COLS + position.x;
              if (x >= simdgroup_limit_n)
                continue;
              thread auto* low = reinterpret_cast<thread float4*>(&accumulator_tile.fragment_at(row, col));
              thread auto* high = reinterpret_cast<thread float4*>(&accumulator_tile.fragment_at(row, col + 1));
              METAL_PRAGMA_UNROLL
              for (ushort r = 0; r < FragmentOps::THREAD_ELEMENT_ROWS; ++r) {
                float4 values[] = {low[r], high[r]};
                // Bits 0 and 3 select the four lanes that share an MXU fragment row.
                hadamard::simdgroup_transform<8, 4, 9>(lane, reinterpret_cast<thread float*>(values));
                const float4 low_value = output_value(values[0], x);
                const float4 high_value = output_value(values[1], x + FragmentOps::FRAGMENT_COLS);
                if (store_stripe) {
                  const short y =
                      row * FragmentOps::FRAGMENT_ROWS + position.y + r * FragmentOps::THREAD_ELEMENT_ROW_STRIDE;
                  if (aligned_m.value || y < simdgroup_limit_m) {
                    device OutputElementType* dest = d_simdgroup + size_t(y) * params->leading_dimension_d + x;
                    store_vec4(dest, low_value);
                    store_vec4(dest + FragmentOps::FRAGMENT_COLS, high_value);
                  }
                } else {
                  low[r] = low_value;
                  high[r] = high_value;
                }
              }
            }
          }
          if (store_stripe) {
            return;
          }
        }

        if (apply_bias && !apply_rht) {
          accumulator_tile.map_coords(thread_context.simd_lane_id, [&](short, short col, auto value) {
            if constexpr (aligned_n.value) {
              return value + AccumulatorType(bias_simdgroup[col]);
            } else {
              if (col < simdgroup_limit_n) {
                return value + AccumulatorType(bias_simdgroup[col]);
              }
              return value;
            }
          });
        }

        if constexpr (aligned_m.value && aligned_n.value) {
          accumulator_tile.store(thread_context.simd_lane_id, d_simdgroup, int(params->leading_dimension_d));
        } else {
          accumulator_tile.template store_safe<aligned_m.value, aligned_n.value>(
              thread_context.simd_lane_id,
              d_simdgroup,
              int(params->leading_dimension_d),
              short2(simdgroup_limit_n, simdgroup_limit_m)
          );
        }
      });
    });

    if (apply_rht && use_stage) {
      constexpr ushort simdgroups = SIMDGROUPS_PER_ROW * SIMDGROUPS_PER_COLUMN * SIMDGROUPS_PER_K;
      if constexpr (simdgroups == 1) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
      } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      apply_output_random_hadamard_transform<OutputElementType, RightElementType>(
          tile_stage,
          uint(THREADGROUP_BLOCK_N),
          d + block_row * params->leading_dimension_d + block_col,
          rht_factors + block_col,
          output_bias + block_col,
          apply_bias,
          ushort(min(int(THREADGROUP_BLOCK_M), int(params->M) - int(block_row))),
          ushort(min(int(THREADGROUP_BLOCK_N), int(params->N) - int(block_col))),
          params->leading_dimension_d,
          simdgroups,
          thread_context
      );
    }
  }
};

} // namespace gemm
} // namespace uzu
