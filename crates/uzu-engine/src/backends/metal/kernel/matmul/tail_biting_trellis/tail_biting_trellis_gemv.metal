#include "../../common/dsl.h"
#include "../../common/integral_constant.h"
#include "tail_biting_trellis_gemv.h"

using namespace metal;
using namespace uzu;

// Six geometries matching `GEMV_GEOMETRIES` in `tail_biting_trellis/mod.rs`.
template <uint CODE, uint INPUT_ROW_TILE, uint OUTPUT_ROW_TILE, uint REDUCTION_LANES, uint NUM_SIMDGROUPS>
VARIANTS(CODE, 0, 1, 2, 3, 4, 5, 6, 7, 8)
VARIANTS(INPUT_ROW_TILE, 1, 2, 4, 8)
VARIANTS(OUTPUT_ROW_TILE, 8, 16)
VARIANTS(REDUCTION_LANES, 8, 32)
VARIANTS(NUM_SIMDGROUPS, 2, 8)
CONSTRAINT(
    (NUM_SIMDGROUPS == 8 && REDUCTION_LANES == 32 && OUTPUT_ROW_TILE == 8 && INPUT_ROW_TILE <= 2) ||
    (NUM_SIMDGROUPS == 8 && REDUCTION_LANES == 32 && OUTPUT_ROW_TILE == 16 && INPUT_ROW_TILE == 4) ||
    (NUM_SIMDGROUPS == 2 && REDUCTION_LANES == 8 && OUTPUT_ROW_TILE == 16 && INPUT_ROW_TILE != 4)
)
KERNEL(TailBitingTrellisGemv)(
    const device uint* codes,
    const device half* scales,
    const device bfloat* a,
    const device float* activation_sums,
    device bfloat* d,
    const constant uint& in_vec_size,
    const constant uint& out_vec_size,
    const constant uint& output_row_stride,
    const constant uint& batch_size,
    const constant float& code_scale,
    threadgroup float shared_results[INPUT_ROW_TILE * OUTPUT_ROW_TILE],
    const uint input_tile_idx GROUPS(batch_size.div_ceil(INPUT_ROW_TILE)),
    const uint output_tile_idx GROUPS(out_vec_size / OUTPUT_ROW_TILE),
    const uint simd_lane THREADS(32),
    const uint simd_group THREADS(NUM_SIMDGROUPS)
) {
  using Tile = gemm::GemvTile<INPUT_ROW_TILE, OUTPUT_ROW_TILE, REDUCTION_LANES, 1, NUM_SIMDGROUPS, 1>;
  tail_biting_trellis::gemv<CODE, Tile>(
      codes,
      scales,
      a,
      activation_sums,
      [](uint r) { return r; },
      d,
      in_vec_size,
      out_vec_size,
      output_row_stride,
      batch_size,
      code_scale,
      shared_results,
      input_tile_idx,
      output_tile_idx,
      simd_lane,
      simd_group
  );
}
