#include <metal_stdlib>
#include "../common/defines.h"
#include "../common/dsl.h"
#include "../common/thread_context.h"
#include "../matmul/common/fragment.h"
#include "../matmul/common/mxu_fragment/ops.h"

using namespace metal;
using namespace uzu::matmul;

#define TREE_GEMM_BLOCK_M 32u
#define TREE_GEMM_BLOCK_N 64u
#define TREE_GEMM_SIMDGROUP_M 16u
#define TREE_GEMM_SIMDGROUP_N 32u
#define TREE_GEMM_SIMDGROUP_K 32u
#define TREE_GEMM_PARTITION_K 256u

struct TreeGemmMemory {
  bfloat partial[TREE_GEMM_BLOCK_M * TREE_GEMM_BLOCK_N];
};

// A dense layer of the tree block (output = input . weights^T + biases, bfloat) through the MXU fragments of the
// Gemm kernel in the same K order, in threadgroups of 32 rows by 64 columns (four simdgroups of 16 by 32), so that
// a layer of 256 outputs over ~130 rows spreads over 20 threadgroups. With PARTITIONS = 2 it reproduces the Gemm's
// split-K plan for 512 inputs in one dispatch: four more simdgroups accumulate the second 256-input half, each half is
// rounded to bfloat (the partial buffer's type), and the halves and the bias are added in float as GemmSplitKReduce
// does. Inputs are a multiple of 256 per partition; outputs a multiple of 64.
template <uint PARTITIONS>
VARIANTS(PARTITIONS, 1, 2)
PUBLIC KERNEL(ConfidenceHeadTreeGemm)(
    const device bfloat* input,
    const device bfloat* weights,
    const device bfloat* biases,
    device bfloat* output,
    const constant uint& rows,
    const constant uint& outputs,
    const constant uint& inputs,
    threadgroup TreeGemmMemory& memory,
    const ThreadContext context,
    const uint column_block GROUPS(outputs.div_ceil(64)),
    const uint row_block GROUPS(rows.div_ceil(32)),
    const uint lid THREADS(128 * PARTITIONS)
) {
  (void)lid;
  using Ops = MxuFragmentOps<>;
  constexpr ushort TILES_M = TREE_GEMM_SIMDGROUP_M / Ops::FRAGMENT_ROWS;
  constexpr ushort TILES_N = TREE_GEMM_SIMDGROUP_N / Ops::FRAGMENT_COLS;
  constexpr ushort TILES_K = TREE_GEMM_SIMDGROUP_K / Ops::FRAGMENT_ROWS;
  constexpr uint TILE_SIMDGROUPS = (TREE_GEMM_BLOCK_M / TREE_GEMM_SIMDGROUP_M) * (TREE_GEMM_BLOCK_N / TREE_GEMM_SIMDGROUP_N);
  const uint simdgroup = context.simdgroup_index;
  const uint lane = context.simd_lane_id;
  const uint partition = simdgroup / TILE_SIMDGROUPS;
  const uint tile = simdgroup % TILE_SIMDGROUPS;
  const uint tile_row = (tile / (TREE_GEMM_BLOCK_N / TREE_GEMM_SIMDGROUP_N)) * TREE_GEMM_SIMDGROUP_M;
  const uint tile_column = (tile % (TREE_GEMM_BLOCK_N / TREE_GEMM_SIMDGROUP_N)) * TREE_GEMM_SIMDGROUP_N;
  const uint row = row_block * TREE_GEMM_BLOCK_M + tile_row;
  const uint column = column_block * TREE_GEMM_BLOCK_N + tile_column;
  const bool present = row < rows;
  const short row_limit = present ? short(min(rows - row, TREE_GEMM_SIMDGROUP_M)) : short(0);
  const bool full_rows = row_limit == short(TREE_GEMM_SIMDGROUP_M);
  const uint partition_k = inputs / PARTITIONS;

  using Accumulator = Fragment<float, TILES_M, TILES_N, Ops>;
  Accumulator accumulator;
  accumulator.clear();
  if (present) {
    const device bfloat* left = input + row * inputs;
    const device bfloat* right = weights + column * inputs;
    METAL_PRAGMA_NO_UNROLL
    for (uint inner_k = partition * partition_k; inner_k < (partition + 1u) * partition_k;
         inner_k += TREE_GEMM_SIMDGROUP_K) {
      Fragment<bfloat, TILES_M, TILES_K, Ops> left_tile;
      Fragment<bfloat, TILES_N, TILES_K, Ops> right_tile;
      auto left_source = fragment_source(left + inner_k, int(inputs));
      if (!full_rows) {
        left_source = left_source.bounded(row_limit, short(TREE_GEMM_SIMDGROUP_K));
      }
      left_tile.load_from(lane, left_source);
      right_tile.load_from(lane, fragment_source(right + inner_k, int(inputs)));
      Ops::template fragment_mma<false, true>(accumulator, left_tile, right_tile);
    }
  }
  const device bfloat* bias = biases + column;
  if (PARTITIONS == 2u) {
    // the second half's partial sums, rounded as the Gemm's partial buffer rounds them
    if (partition == 1u) {
      accumulator.map_coords(lane, [&](short tile_r, short tile_c, float value) {
        memory.partial[(tile_row + tile_r) * TREE_GEMM_BLOCK_N + tile_column + tile_c] = bfloat(value);
        return value;
      });
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (partition == 1u) {
      return;
    }
    accumulator.map_coords(lane, [&](short tile_r, short tile_c, float value) {
      float sum = 0.0f;
      sum += float(bfloat(value));
      sum += float(memory.partial[(tile_row + tile_r) * TREE_GEMM_BLOCK_N + tile_column + tile_c]);
      return sum + float(bias[tile_c]);
    });
  } else {
    accumulator.map_coords(lane, [&](short, short tile_c, float value) { return value + float(bias[tile_c]); });
  }
  if (present) {
    accumulator.template store_safe<false, true>(
        lane,
        output + row * outputs + column,
        int(outputs),
        short2(short(TREE_GEMM_SIMDGROUP_N), row_limit)
    );
  }
}
