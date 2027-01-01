#pragma once

#include <metal_stdlib>

#include "../../../../../generated/gemm.h"
#include "../../../../common/fragment.h"
#include "../../../../common/quant_unpack.h"
#include "../../../../common/simdgroup_fragment_ops.h"
#include "../../operands.h"

using namespace metal;

namespace uzu {
namespace gemm {
namespace schedules {

struct DirectSchedule {
  UZU_CONST bool TRANSPOSED_OUTPUT = false;

  template <typename Core>
  static METAL_FUNC typename Core::AccumFragment launch(
      const typename Core::LeftStorage left,
      const typename Core::RightStorage right,
      const constant uzu::matmul::GemmParams* params,
      const thread typename Core::TileContext& tile_context
  ) {
    using Right = typename Core::Right;
    using Ops = typename Core::FragmentOps;
    using uzu::matmul::GeneratedFragment;
    constexpr ushort STEPS = 16;
    static_assert(Right::BITS == 8 && Core::THREADGROUP_BLOCK_K == STEPS * Ops::FRAGMENT_ROWS);

    // A lane owns two adjacent columns. Split K into eight strips of 16
    // elements so each lane can read each weight row with one vector load.
    const uint row = tile_context.lane_position.y;
    const uint col = tile_context.lane_position.x;
    const uint token = min(tile_context.block_geometry.block_row_start + row, params->M - 1);
    const auto x = left.values + token * params->K + col * STEPS;
    // Convert offset-binary codes to signed bytes before applying the scale.
    const uint mask = right.signed_codes ? 0u : W8_SIGN_MASK;

    typename Core::AccumFragment accumulator;
    accumulator.clear();
    for (uint block = tile_context.k_block_begin + tile_context.simdgroup_k_slice; block < tile_context.k_block_end;
         block += Core::SIMDGROUPS_PER_K) {
      const uint k = block * Core::THREADGROUP_BLOCK_K;
      const uint offset = k + row * STEPS;
      const auto values = reinterpret_cast<const device bfloat4*>(x + k);
      auto activation = [&](ushort, ushort i) {
        auto get = [&](ushort j) { return values[j / 4][j % 4]; };
        return float2(get(i), get(i + STEPS));
      };
      auto weight = [&](ushort i, ushort tile) {
        auto decode = [&](ushort j) {
          const uint n = min(tile_context.simdgroup_column_base + Ops::FRAGMENT_COLS * tile + col + j, params->N - 1);
          const auto src = right.row_codes(n, params) + offset;
          const uint4 codes = *reinterpret_cast<const device uint4*>(src) ^ mask;
          const float scale = float(right.scale(n, offset / Right::GROUP_SIZE, params));
          return float(as_type<char4>(codes[i / 4])[i % 4]) * scale;
        };
        return float2(decode(0), decode(1));
      };
      using A = GeneratedFragment<float, Core::TILES_M, STEPS, Ops, metal::remove_addrspace_t<decltype(activation)>>;
      using B = GeneratedFragment<float, STEPS, Core::TILES_N, Ops, metal::remove_addrspace_t<decltype(weight)>>;
      A lhs{activation};
      B rhs{weight};
      uzu::matmul::fragment_mma(accumulator, lhs, rhs);
    }
    return accumulator;
  }
};

} // namespace schedules
} // namespace gemm
} // namespace uzu
