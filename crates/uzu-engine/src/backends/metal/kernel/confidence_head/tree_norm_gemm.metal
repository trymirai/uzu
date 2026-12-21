#include <metal_stdlib>
#include "../common/defines.h"
#include "../common/dsl.h"
#include "../common/thread_context.h"
#include "../activation/activations.h"
#include "../matmul/common/fragment.h"
#include "../matmul/common/mxu_fragment/ops.h"

using namespace metal;
using namespace uzu::matmul;

#define NORM_GEMM_INPUTS 256u
#define NORM_GEMM_BLOCK_M 32u
#define NORM_GEMM_BLOCK_N 64u
#define NORM_GEMM_SIMDGROUP_M 16u
#define NORM_GEMM_SIMDGROUP_N 32u
#define NORM_GEMM_SIMDGROUP_K 32u
#define NORM_GEMM_SIMDGROUPS 4u
// simdgroups that normalize rows: four times those that multiply
#define NORM_GEMM_NORM_SIMDGROUPS 16u
#define NORM_GEMM_STRIDE (NORM_GEMM_INPUTS + 8u)
// The Normalization kernel gives a thread four consecutive values: a row of 256 is 64 threads in two simdgroups.
#define NORM_GEMM_ROW_HALVES (NORM_GEMM_INPUTS / (4u * METAL_SIMD_SIZE))

static_assert(NORM_GEMM_ROW_HALVES == 2u, "two simdgroups of the Normalization kernel per row");
static_assert(
    (NORM_GEMM_BLOCK_M / NORM_GEMM_SIMDGROUP_M) * (NORM_GEMM_BLOCK_N / NORM_GEMM_SIMDGROUP_N) == NORM_GEMM_SIMDGROUPS,
    "a simdgroup per output sub-tile"
);

struct TreeNormGemmMemory {
  bfloat rows[NORM_GEMM_BLOCK_M * NORM_GEMM_STRIDE];
};

// A layer norm of the tree block followed by the dense layer it feeds, in one dispatch, computing what the
// Normalization kernel (full-layer upcast, mean subtracted, f32 scales and biases, shortcut copy or residual add) and
// then the MXU Gemm (bias in the epilogue) and, with `activate`, the Activation kernel's SiLU compute:
// x = input (+ shortcut_in, added in bfloat), written to shortcut_out by the first column block; mean and variance from
// the sums of the Normalization kernel's threads (four consecutive values each, then over each simdgroup, then the two
// simdgroups' totals added); n = bfloat(bfloat((x - mean) * rsqrt(variance + epsilon) * (scale + scale_offset)) + bias);
// output = bfloat(n . weights^T + biases) through the same MXU fragments in the same K order as the Gemm, then SiLU of
// the rounded value. A threadgroup's sixteen simdgroups normalize its 32 rows into threadgroup memory (every column block
// recomputes them), then four of them each multiply 16 rows by 32 columns. With `split`, columns [0, outputs / 2) go to `output`
// and the rest to `second_output`, each with rows of outputs / 2. Inputs are 256 wide; outputs a multiple of 64.
PUBLIC KERNEL(ConfidenceHeadTreeNormGemm)(
    const device bfloat* input,
    const device bfloat* shortcut_in OPTIONAL(residual_add),
    device bfloat* shortcut_out OPTIONAL(copy_shortcut),
    const device float* norm_scales,
    const device float* norm_biases,
    const device bfloat* weights,
    const device bfloat* biases,
    device bfloat* output,
    device bfloat* second_output OPTIONAL(split),
    const constant uint& rows,
    const constant uint& outputs,
    const constant float& epsilon,
    const constant float& scale_offset,
    const bool residual_add SPECIALIZE,
    const bool copy_shortcut SPECIALIZE,
    const bool activate SPECIALIZE,
    const bool split SPECIALIZE,
    threadgroup TreeNormGemmMemory& memory,
    const ThreadContext context,
    const uint column_block GROUPS(outputs.div_ceil(64)),
    const uint row_block GROUPS(rows.div_ceil(32)),
    const uint lid THREADS(512)
) {
  (void)lid;
  using Ops = MxuFragmentOps<>;
  const uint simdgroup = context.simdgroup_index;
  const uint lane = context.simd_lane_id;
  const uint first_row = row_block * NORM_GEMM_BLOCK_M;

  // Normalization: a simdgroup per row, lane l playing the Normalization kernel's threads l and 32 + l.
  for (uint local_row = simdgroup; local_row < NORM_GEMM_BLOCK_M; local_row += NORM_GEMM_NORM_SIMDGROUPS) {
    const uint row = first_row + local_row;
    threadgroup bfloat* line = memory.rows + local_row * NORM_GEMM_STRIDE;
    if (row >= rows) {
      for (uint column = lane; column < NORM_GEMM_INPUTS; column += METAL_SIMD_SIZE) {
        line[column] = bfloat(0.0f);
      }
      continue;
    }
    vec<bfloat, 4> values[NORM_GEMM_ROW_HALVES];
    float sums[NORM_GEMM_ROW_HALVES];
    float squares[NORM_GEMM_ROW_HALVES];
    METAL_PRAGMA_UNROLL
    for (uint half_index = 0; half_index < NORM_GEMM_ROW_HALVES; ++half_index) {
      const uint first = 4u * (lane + half_index * METAL_SIMD_SIZE);
      vec<bfloat, 4> vals = *reinterpret_cast<const device vec<bfloat, 4>*>(input + row * NORM_GEMM_INPUTS + first);
      if (residual_add) {
        vals += *reinterpret_cast<const device vec<bfloat, 4>*>(shortcut_in + row * NORM_GEMM_INPUTS + first);
      }
      if (copy_shortcut && column_block == 0) {
        *reinterpret_cast<device vec<bfloat, 4>*>(shortcut_out + row * NORM_GEMM_INPUTS + first) = vals;
      }
      float thread_sum = 0.0f;
      float thread_sum_of_squares = 0.0f;
      METAL_PRAGMA_UNROLL
      for (uint k = 0; k < 4u; ++k) {
        const float value = static_cast<float>(vals[k]);
        thread_sum += value;
        thread_sum_of_squares += value * value;
      }
      values[half_index] = vals;
      sums[half_index] = simd_sum(thread_sum);
      squares[half_index] = simd_sum(thread_sum_of_squares);
    }
    const float total_sum = sums[0] + sums[1];
    const float total_sum_of_squares = squares[0] + squares[1];
    const float mean = total_sum / static_cast<float>(NORM_GEMM_INPUTS);
    const float var = total_sum_of_squares / static_cast<float>(NORM_GEMM_INPUTS) - mean * mean;
    const float rms_inv = rsqrt(var + epsilon);
    METAL_PRAGMA_UNROLL
    for (uint half_index = 0; half_index < NORM_GEMM_ROW_HALVES; ++half_index) {
      const uint first = 4u * (lane + half_index * METAL_SIMD_SIZE);
      vec<bfloat, 4> outs;
      METAL_PRAGMA_UNROLL
      for (uint k = 0; k < 4u; ++k) {
        float normalized = (static_cast<float>(values[half_index][k]) - mean) * rms_inv;
        const float scale = norm_scales[first + k] + scale_offset;
        normalized = normalized * scale;
        normalized = static_cast<float>(static_cast<bfloat>(normalized));
        normalized += norm_biases[first + k];
        outs[k] = static_cast<bfloat>(normalized);
      }
      *reinterpret_cast<threadgroup vec<bfloat, 4>*>(line + first) = outs;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simdgroup >= NORM_GEMM_SIMDGROUPS) {
    return;
  }

  // Dense layer: the MXU gemm loop of the Gemm kernel, its left operand read from threadgroup memory.
  constexpr ushort TILES_M = NORM_GEMM_SIMDGROUP_M / Ops::FRAGMENT_ROWS;
  constexpr ushort TILES_N = NORM_GEMM_SIMDGROUP_N / Ops::FRAGMENT_COLS;
  constexpr ushort TILES_K = NORM_GEMM_SIMDGROUP_K / Ops::FRAGMENT_ROWS;
  const uint tile_row = (simdgroup / (NORM_GEMM_BLOCK_N / NORM_GEMM_SIMDGROUP_N)) * NORM_GEMM_SIMDGROUP_M;
  const uint column =
      column_block * NORM_GEMM_BLOCK_N + (simdgroup % (NORM_GEMM_BLOCK_N / NORM_GEMM_SIMDGROUP_N)) * NORM_GEMM_SIMDGROUP_N;
  const threadgroup bfloat* left = memory.rows + tile_row * NORM_GEMM_STRIDE;
  const device bfloat* right = weights + column * NORM_GEMM_INPUTS;
  Fragment<float, TILES_M, TILES_N, Ops> accumulator;
  accumulator.clear();
  METAL_PRAGMA_NO_UNROLL
  for (uint inner_k = 0; inner_k < NORM_GEMM_INPUTS; inner_k += NORM_GEMM_SIMDGROUP_K) {
    Fragment<bfloat, TILES_M, TILES_K, Ops> left_tile;
    Fragment<bfloat, TILES_N, TILES_K, Ops> right_tile;
    left_tile.load_from(lane, fragment_source(left + inner_k, int(NORM_GEMM_STRIDE)));
    right_tile.load_from(lane, fragment_source(right + inner_k, int(NORM_GEMM_INPUTS)));
    Ops::template fragment_mma<false, true>(accumulator, left_tile, right_tile);
  }

  const device bfloat* bias = biases + column;
  accumulator.map_coords(lane, [&](short, short col, float value) {
    const float biased = value + float(bias[col]);
    return activate ? float(activate_silu_alpha(bfloat(biased), 1.0f)) : biased;
  });
  const uint half_outputs = outputs / 2u;
  device bfloat* destination = output + column;
  uint leading_dimension = outputs;
  if (split) {
    destination = column < half_outputs ? output + column : second_output + (column - half_outputs);
    leading_dimension = half_outputs;
  }
  const uint row = first_row + tile_row;
  if (row < rows) {
    const short row_limit = short(min(rows - row, NORM_GEMM_SIMDGROUP_M));
    accumulator.template store_safe<false, true>(
        lane,
        destination + row * leading_dimension,
        int(leading_dimension),
        short2(short(NORM_GEMM_SIMDGROUP_N), row_limit)
    );
  }
}
