#include <metal_stdlib>
#include "../common/defines.h"
#include "../common/dsl.h"
#include "head.h"

using namespace metal;

#define TREE_DENSE_COLUMNS 32
#define TREE_DENSE_INPUTS 256u
#define TREE_DENSE_THREADS 256
#define TREE_DENSE_PER_LANE (TREE_DENSE_INPUTS / METAL_SIMD_SIZE)
#define TREE_DENSE_ROW_GROUP 8

// One step of the butterfly over the lanes: every lane keeps the half of its first 2W partial sums selected by its
// bit W, added to its partner's matching half (constant W, so the sums stay in registers).
template <uint W>
METAL_FUNC void tree_dense_butterfly(thread float* totals, uint lane) {
  const bool upper = (lane & W) != 0u;
  METAL_PRAGMA_UNROLL
  for (uint index = 0; index < W; ++index) {
    const float send = upper ? totals[index] : totals[index + W];
    const float keep = upper ? totals[index + W] : totals[index];
    totals[index] = keep + simd_shuffle_xor(send, ushort(W));
  }
}

struct TreeDenseMemory {
  bfloat weights[TREE_DENSE_COLUMNS][TREE_DENSE_INPUTS];
};

// One dense layer of the tree block with the normalization before it and the activation after it in the same
// dispatch: x = input (+ shortcut_in, rounded to bfloat), optionally written to shortcut_out; n = LayerNorm(x) with the
// rounding points of the Normalization kernel (full-layer upcast: scale in float, round, add the bias, round);
// output = activate(bfloat(n . weights^T + biases)), the activation as the Activation kernel applies it to a bfloat.
// A threadgroup owns TREE_DENSE_COLUMNS output columns of TREE_DENSE_ROW_GROUP rows, keeps the columns' weights in
// threadgroup memory and gives every simdgroup one row: each lane holds TREE_DENSE_PER_LANE consecutive inputs of the row, forms its partial sums for
// all the tile's columns, and a butterfly over the lanes leaves column l's total in lane l. Every column tile
// recomputes the normalization of its rows, so no threadgroup waits for another; the first tile writes the shortcut.
// Inputs are exactly TREE_DENSE_INPUTS wide (the tree block's width).
PUBLIC KERNEL(ConfidenceHeadTreeDense)(
    const device bfloat* input,
    const device bfloat* shortcut_in OPTIONAL(residual_add),
    device bfloat* shortcut_out OPTIONAL(copy_shortcut),
    const device float* norm_scales OPTIONAL(normalize),
    const device float* norm_biases OPTIONAL(normalize),
    const device bfloat* weights,
    const device bfloat* biases,
    device bfloat* output,
    const constant uint& rows,
    const constant uint& inputs,
    const constant uint& outputs,
    const constant float& epsilon,
    const bool normalize SPECIALIZE,
    const bool residual_add SPECIALIZE,
    const bool copy_shortcut SPECIALIZE,
    const bool activate SPECIALIZE,
    threadgroup TreeDenseMemory& memory,
    const ThreadContext context,
    const uint tile GROUPS(outputs.div_ceil(TREE_DENSE_COLUMNS)),
    const uint row_group GROUPS(rows.div_ceil(TREE_DENSE_ROW_GROUP)),
    const uint lid THREADS(TREE_DENSE_THREADS)
) {
  const uint simdgroup = context.simdgroup_index;
  const uint lane = context.simd_lane_id;
  const uint first_column = tile * TREE_DENSE_COLUMNS;
  for (uint index = lid; index < TREE_DENSE_COLUMNS * TREE_DENSE_INPUTS / 4u; index += TREE_DENSE_THREADS) {
    const uint column = index / (TREE_DENSE_INPUTS / 4u);
    const uint offset = 4u * (index % (TREE_DENSE_INPUTS / 4u));
    const uint unit = min(first_column + column, outputs - 1u);
    *reinterpret_cast<threadgroup bfloat4*>(&memory.weights[column][offset]) =
        *reinterpret_cast<const device bfloat4*>(weights + unit * TREE_DENSE_INPUTS + offset);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // lane l holds inputs 2l + 64i, 2l + 64i + 1 (i < 4): neighbouring lanes read neighbouring words of the weight tile
  constexpr uint PAIRS = TREE_DENSE_PER_LANE / 2u;
  float2 gains[PAIRS];
  float2 shifts[PAIRS];
  if (normalize) {
    METAL_PRAGMA_UNROLL
    for (uint pair = 0; pair < PAIRS; ++pair) {
      const uint column = 2u * lane + 2u * METAL_SIMD_SIZE * pair;
      gains[pair] = float2(norm_scales[column], norm_scales[column + 1u]);
      shifts[pair] = float2(norm_biases[column], norm_biases[column + 1u]);
    }
  }
  const float bias = first_column + lane < outputs ? float(biases[first_column + lane]) : 0.0f;
  // one row per simdgroup: TREE_DENSE_ROW_GROUP rows per threadgroup
  for (uint row = row_group * TREE_DENSE_ROW_GROUP + simdgroup; row < min(rows, (row_group + 1u) * TREE_DENSE_ROW_GROUP);
       row += TREE_DENSE_THREADS / METAL_SIMD_SIZE) {
    float2 x[PAIRS];
    float sum = 0.0f;
    float squares = 0.0f;
    METAL_PRAGMA_UNROLL
    for (uint pair = 0; pair < PAIRS; ++pair) {
      const uint column = 2u * lane + 2u * METAL_SIMD_SIZE * pair;
      bfloat2 values = *reinterpret_cast<const device bfloat2*>(input + row * TREE_DENSE_INPUTS + column);
      if (residual_add) {
        values = bfloat2(float2(values) +
                         float2(*reinterpret_cast<const device bfloat2*>(shortcut_in + row * TREE_DENSE_INPUTS + column)));
      }
      if (copy_shortcut && tile == 0) {
        *reinterpret_cast<device bfloat2*>(shortcut_out + row * TREE_DENSE_INPUTS + column) = values;
      }
      x[pair] = float2(values);
      sum += x[pair].x;
      squares += x[pair].x * x[pair].x;
      sum += x[pair].y;
      squares += x[pair].y * x[pair].y;
    }
    if (normalize) {
      const float mean = simd_sum(sum) / float(TREE_DENSE_INPUTS);
      const float variance = simd_sum(squares) / float(TREE_DENSE_INPUTS) - mean * mean;
      const float scale = rsqrt(variance + epsilon);
      METAL_PRAGMA_UNROLL
      for (uint pair = 0; pair < PAIRS; ++pair) {
        x[pair] = float2(bfloat2(float2(bfloat2((x[pair] - mean) * scale * gains[pair])) + shifts[pair]));
      }
    }
    float totals[TREE_DENSE_COLUMNS];
    METAL_PRAGMA_UNROLL
    for (uint column = 0; column < TREE_DENSE_COLUMNS; ++column) {
      float total = 0.0f;
      METAL_PRAGMA_UNROLL
      for (uint pair = 0; pair < PAIRS; ++pair) {
        const float2 w = float2(*reinterpret_cast<threadgroup bfloat2*>(
            &memory.weights[column][2u * lane + 2u * METAL_SIMD_SIZE * pair]));
        total += x[pair].x * w.x + x[pair].y * w.y;
      }
      totals[column] = total;
    }
    tree_dense_butterfly<16>(totals, lane);
    tree_dense_butterfly<8>(totals, lane);
    tree_dense_butterfly<4>(totals, lane);
    tree_dense_butterfly<2>(totals, lane);
    tree_dense_butterfly<1>(totals, lane);
    if (first_column + lane < outputs) {
      bfloat value = bfloat(totals[0] + bias);
      if (activate) {
        value = activate_silu_alpha(value, 1.0f);
      }
      output[row * outputs + first_column + lane] = value;
    }
  }
}
