#include "../../common/dsl.h"
#include "../../common/defines.h"
#include "../../common/mega.h"
#include "../../common/thread_context.h"
#include "../generated/gemm.h"

#include "common/gemm_tiling.h"
#include "common/mxu_mma_core.h"
#include "common/simdgroup_mma_core.h"
#include "common/small_batch_mma_core.h"

using namespace metal;
using namespace uzu::gemm;

#define A_IS_INT8 (A_PROLOGUE == GemmAPrologueKind::Int8Symmetric)
#define GEMM_SMALL_BATCH                                                                                               \
  (GEMM_TILING == GemmTiling::Tile8x32x64_Simdgroups1x2x4 || GEMM_TILING == GemmTiling::Tile8x32x64_Simdgroups1x1x4 || \
   GEMM_TILING == GemmTiling::Tile8x32x128_Simdgroups1x2x4)
#define GEMM_SMALL_BATCH_W8 (GEMM_SMALL_BATCH && A_PROLOGUE != GemmAPrologueKind::PackedHalf)
#define NEEDS_ASYMMETRIC_WEIGHT_CORRECTION (A_IS_INT8 && B_PROLOGUE == GemmBPrologueKind::ScaleBiasDequant)
#define GEMM_MXU_QUANT (USE_MXU && B_PROLOGUE != GemmBPrologueKind::FullPrecision && !A_IS_INT8)
#define GEMM_TGA_ELEMENTS                                                                                              \
  ((GEMM_SMALL_BATCH || USE_MXU)                                                                                       \
       ? 1                                                                                                             \
       : (gemm_tiling_block_m(GEMM_TILING) * (gemm_tiling_block_k(GEMM_TILING) + 16 / int(sizeof(AT)))))
#define GEMM_K_PARTIAL_ELEMENTS                                                                                        \
  (gemm_tiling_simdgroups_per_k(GEMM_TILING) == 1                                                                      \
       ? 1                                                                                                             \
       : (gemm_tiling_simdgroups_per_k(GEMM_TILING) - 1) * gemm_tiling_block_m(GEMM_TILING) *                          \
             gemm_tiling_block_n(GEMM_TILING) * uint(sizeof(float) / sizeof(BT)))
// The A8 MXU route reads its scales into registers, so it asks for no
// threadgroup B memory.
#define GEMM_TGB_ELEMENTS                                                                                              \
  ((USE_MXU) ? (GEMM_MXU_QUANT ? (gemm_tiling_block_n(GEMM_TILING) * (int(BLOCK_K) + 16 / int(sizeof(BT))))            \
                               : GEMM_K_PARTIAL_ELEMENTS)                                                              \
             : (GEMM_SMALL_BATCH                                                                                       \
                    ? GEMM_K_PARTIAL_ELEMENTS                                                                          \
                    : gemm_tiling_block_n(GEMM_TILING) * (gemm_tiling_block_k(GEMM_TILING) + 16 / int(sizeof(BT)))))

template <
    typename AT,
    typename BT,
    typename DT,
    GemmTiling GEMM_TILING,
    bool TRANSPOSE_B,
    bool USE_MXU,
    GemmBPrologueKind B_PROLOGUE,
    uint BITS,
    uint BLOCK_K,
    GemmAPrologueKind A_PROLOGUE,
    uint A_GROUP_SIZE>
VARIANTS(AT, bfloat)
VARIANTS(BT, bfloat)
VARIANTS(DT, bfloat, float)
VARIANTS(
    GEMM_TILING,
    GemmTiling::Tile8x32x32_Simdgroups1x1,
    GemmTiling::Tile64x32x32_Simdgroups2x2,
    GemmTiling::Tile64x64x32_Simdgroups2x2,
    GemmTiling::Tile32x32x32_Simdgroups2x2,
    GemmTiling::Tile16x32x256_Simdgroups1x1,
    GemmTiling::Tile16x32x256_Simdgroups1x1x4,
    GemmTiling::Tile16x128x256_Simdgroups1x4,
    GemmTiling::Tile32x64x256_Simdgroups2x2,
    GemmTiling::Tile64x32x256_Simdgroups4x1,
    GemmTiling::Tile64x64x256_Simdgroups2x2,
    GemmTiling::Tile128x128x256_Simdgroups4x4,
    GemmTiling::Tile8x32x64_Simdgroups1x2x4,
    GemmTiling::Tile8x32x128_Simdgroups1x2x4,
    GemmTiling::Tile8x32x64_Simdgroups1x1x4)
VARIANTS(TRANSPOSE_B, false, true)
VARIANTS(USE_MXU, false, true)
VARIANTS(
    B_PROLOGUE,
    GemmBPrologueKind::FullPrecision,
    GemmBPrologueKind::ScaleBiasDequant,
    GemmBPrologueKind::ScaleZeroPointDequant,
    GemmBPrologueKind::ScaleSymmetricDequant)
VARIANTS(BITS, 0, 2, 4, 8)
VARIANTS(BLOCK_K, 0, 32, 64, 128)
VARIANTS(
    A_PROLOGUE,
    GemmAPrologueKind::FullPrecision,
    GemmAPrologueKind::Int8Symmetric,
    GemmAPrologueKind::PackedHalf)
VARIANTS(A_GROUP_SIZE, 0, 128)
CONSTRAINT(
    USE_MXU ==
    (GEMM_TILING == GemmTiling::Tile16x32x256_Simdgroups1x1 ||
     GEMM_TILING == GemmTiling::Tile16x32x256_Simdgroups1x1x4 ||
     GEMM_TILING == GemmTiling::Tile16x128x256_Simdgroups1x4 ||
     GEMM_TILING == GemmTiling::Tile32x64x256_Simdgroups2x2 ||
     GEMM_TILING == GemmTiling::Tile64x32x256_Simdgroups4x1 ||
     GEMM_TILING == GemmTiling::Tile64x64x256_Simdgroups2x2 ||
     GEMM_TILING == GemmTiling::Tile128x128x256_Simdgroups4x4))
CONSTRAINT((B_PROLOGUE == GemmBPrologueKind::FullPrecision) == (BITS == 0))
CONSTRAINT((BITS == 0) == (BLOCK_K == 0))
CONSTRAINT((BITS == 2) == (BLOCK_K == 128))
CONSTRAINT(B_PROLOGUE != GemmBPrologueKind::ScaleZeroPointDequant || BITS == 4)
CONSTRAINT(
    B_PROLOGUE != GemmBPrologueKind::ScaleSymmetricDequant || BITS == 8 ||
    (BITS == 4 && BLOCK_K == 64))
CONSTRAINT(B_PROLOGUE != GemmBPrologueKind::ScaleBiasDequant || BITS == 2 || BITS == 4 || BITS == 8)
// Legacy W2 split-K needs float partials for output RHT.
CONSTRAINT(
    BITS != 2 || A_IS_INT8 || (!USE_MXU && !GEMM_SMALL_BATCH) ||
    (DT == "bfloat" && A_PROLOGUE == GemmAPrologueKind::PackedHalf))
CONSTRAINT(
    B_PROLOGUE == GemmBPrologueKind::FullPrecision ||
    (TRANSPOSE_B && GEMM_TILING != GemmTiling::Tile64x32x32_Simdgroups2x2))
CONSTRAINT(
    B_PROLOGUE != GemmBPrologueKind::FullPrecision || USE_MXU || GEMM_TILING == GemmTiling::Tile64x32x32_Simdgroups2x2)
CONSTRAINT(
    GEMM_TILING != GemmTiling::Tile16x32x256_Simdgroups1x1 ||
    (TRANSPOSE_B &&
     (B_PROLOGUE == GemmBPrologueKind::FullPrecision ||
      A_PROLOGUE == GemmAPrologueKind::Int8Symmetric)))
CONSTRAINT(
    GEMM_TILING != GemmTiling::Tile16x32x256_Simdgroups1x1x4 ||
    A_PROLOGUE == GemmAPrologueKind::Int8Symmetric)
CONSTRAINT(
    GEMM_TILING != GemmTiling::Tile16x128x256_Simdgroups1x4 ||
    (TRANSPOSE_B && B_PROLOGUE == GemmBPrologueKind::FullPrecision))
CONSTRAINT(A_PROLOGUE == GemmAPrologueKind::FullPrecision || A_PROLOGUE == GemmAPrologueKind::PackedHalf || USE_MXU)
CONSTRAINT(
    (GEMM_TILING != GemmTiling::Tile8x32x64_Simdgroups1x2x4 && GEMM_TILING != GemmTiling::Tile8x32x64_Simdgroups1x1x4) ||
    A_PROLOGUE == GemmAPrologueKind::PackedHalf)
CONSTRAINT(
    A_PROLOGUE != GemmAPrologueKind::PackedHalf ||
    (GEMM_SMALL_BATCH && !USE_MXU && TRANSPOSE_B &&
     (((GEMM_TILING == GemmTiling::Tile8x32x64_Simdgroups1x2x4 || GEMM_TILING == GemmTiling::Tile8x32x64_Simdgroups1x1x4) &&
       BITS == 4) ||
      (GEMM_TILING == GemmTiling::Tile8x32x128_Simdgroups1x2x4 && BITS == 2))))
CONSTRAINT(
    !GEMM_SMALL_BATCH_W8 ||
    (!USE_MXU && TRANSPOSE_B && A_PROLOGUE == GemmAPrologueKind::FullPrecision &&
     B_PROLOGUE == GemmBPrologueKind::ScaleSymmetricDequant && BITS == 8))
CONSTRAINT(
    A_PROLOGUE == GemmAPrologueKind::FullPrecision ||
    (TRANSPOSE_B && B_PROLOGUE != GemmBPrologueKind::FullPrecision))
CONSTRAINT((A_PROLOGUE != GemmAPrologueKind::Int8Symmetric) == (A_GROUP_SIZE == 0))
CONSTRAINT(!A_IS_INT8 || GEMM_TILING != GemmTiling::Tile128x128x256_Simdgroups4x4)
KERNEL(Gemm)(
    const device AT* a OPTIONAL(A_PROLOGUE == GemmAPrologueKind::FullPrecision),
    const device uint* a_packed_half OPTIONAL(A_PROLOGUE == GemmAPrologueKind::PackedHalf),
    const device BT* b,
    device DT* d,
    const device BT* scales
        OPTIONAL(B_PROLOGUE != GemmBPrologueKind::FullPrecision),
    const device BT* biases
        OPTIONAL(B_PROLOGUE == GemmBPrologueKind::ScaleBiasDequant),
    const device uint8_t* zero_points
        OPTIONAL(B_PROLOGUE == GemmBPrologueKind::ScaleZeroPointDequant),
    const device BT* output_bias
        OPTIONAL(output_transform.contains(GemmDTransform::BIAS)),
    const device int32_t* rht_factors
        OPTIONAL(output_transform.contains(GemmDTransform::RHT)),
    const constant float& soft_cap
        OPTIONAL(output_transform.contains(GemmDTransform::SOFT_CAP)),
    const device int8_t* a_int8 OPTIONAL(A_IS_INT8),
    const device float* a_scales OPTIONAL(A_IS_INT8),
    const device int32_t* a_group_sums OPTIONAL(NEEDS_ASYMMETRIC_WEIGHT_CORRECTION),
    const constant uzu::matmul::GemmParams* params,
    const constant uint& group_count_x,
    const constant uint& group_count_y,
    const constant uint& group_count_z,
    // Counts the threadgroups that have stored their tiles.
    device atomic_uint* completion OPTIONAL(publish_completion),
    const GemmDTransform output_transform SPECIALIZE,
    const GemmAlignment alignment SPECIALIZE,
    const bool signed_codes SPECIALIZE,
    const GemmBLayout gemm_b_layout SPECIALIZE,
    const bool hoist_row_metadata SPECIALIZE,
    const bool stage_rht SPECIALIZE,
    const bool publish_completion SPECIALIZE,
    threadgroup AT a_shared[GEMM_TGA_ELEMENTS],
    threadgroup BT b_shared[GEMM_TGB_ELEMENTS],
    threadgroup float rht_stage OPTIONAL(stage_rht)
        [gemm_tiling_output_elements(GEMM_TILING)],
    const uint group_x GROUPS(group_count_x),
    const uint group_y GROUPS(group_count_y),
    const uint group_z GROUPS(group_count_z),
    const uint thread_x THREADS(METAL_SIMD_SIZE),
    const uint thread_y THREADS(gemm_tiling_simdgroups_per_column(GEMM_TILING)),
    const uint thread_z THREADS(gemm_tiling_simdgroups_per_row(GEMM_TILING) * gemm_tiling_simdgroups_per_k(GEMM_TILING)),
    const ThreadContext thread_context
) {
  (void)group_x;
  (void)group_y;
  (void)group_z;
  (void)thread_x;
  (void)thread_y;
  (void)thread_z;

  using LeftOperand = operands::
      LeftOperandFor<A_PROLOGUE, AT, ushort(A_GROUP_SIZE), A_PROLOGUE == GemmAPrologueKind::Int8Symmetric && BITS == 4>;
  using RightOperand = operands::RightOperandFor<B_PROLOGUE, ushort(BITS), ushort(BLOCK_K), BT>;
  static_assert(
      NEEDS_ASYMMETRIC_WEIGHT_CORRECTION == (A_IS_INT8 && RightOperand::NEEDS_CORRECTION),
      "kernel bindings and operand correction policy must agree"
  );
  const auto left_storage = operands::pack_left<LeftOperand, AT>(a, a_int8, a_scales, a_group_sums, a_packed_half);
  const auto right_storage = operands::pack_right<RightOperand, BT>(
      b,
      scales,
      biases,
      zero_points,
      signed_codes,
      hoist_row_metadata,
      gemm_b_layout
  );

  if constexpr (USE_MXU) {
    using Core = MxuMmaCore<DT, GEMM_TILING, TRANSPOSE_B, LeftOperand, RightOperand>;
    Core::run(
        left_storage,
        right_storage,
        d,
        params,
        alignment,
        output_transform,
        output_bias,
        rht_factors,
        stage_rht,
        b_shared,
        rht_stage,
        thread_context
    );
  } else if constexpr (GEMM_SMALL_BATCH) {
    using Core = SmallBatchMmaCore<DT, GEMM_TILING, LeftOperand, RightOperand>;
    Core::run(
        left_storage,
        right_storage,
        d,
        params,
        output_transform,
        soft_cap,
        output_bias,
        rht_factors,
        b_shared,
        rht_stage,
        thread_context
    );
  } else {
    using Core = SimdgroupMmaCore<DT, GEMM_TILING, TRANSPOSE_B, LeftOperand, RightOperand>;
    Core::run(
        left_storage,
        right_storage,
        d,
        params,
        alignment,
        output_transform,
        output_bias,
        rht_factors,
        a_shared,
        b_shared,
        rht_stage,
        thread_context
    );
  }

  if (publish_completion) {
    threadgroup_publish(completion, thread_context.simdgroup_index == 0 && thread_context.simd_lane_id == 0);
  }
}
