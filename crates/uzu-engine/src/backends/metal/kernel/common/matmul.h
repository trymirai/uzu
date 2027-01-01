#pragma once

#include <metal_simdgroup_matrix>
#include <metal_stdlib>
#include "../generated/matmul.h"
#include "defines.h"
#include "nax.h"

namespace uzu::matmul {

constexpr bool is_mxu(MetalMatmul matmul) {
  return matmul == MetalMatmul::Mxu16x16x16 || matmul == MetalMatmul::Mxu8x16x16;
}

// SIMD 8x8 and MXU 16x16 tiles use the same 8 x 4 layout of lanes.
// The latter assigns four adjacent columns in each of two rows to a lane.
METAL_FUNC metal::ushort2 lane_cell(metal::uint lane) {
  return metal::ushort2(((lane & 16u) >> 2) | ((lane >> 1) & 3u), ((lane & 8u) >> 2) | (lane & 1u));
}

// The last integer multiply can also convert the accumulator to FP32 on M6.
template <bool FUSED, bool SIGNED_B>
METAL_FUNC F32x8 igemm_finish(metal::uint2 a, metal::uint2 b, I32x8 acc) {
  if constexpr (FUSED)
    return igemm16x16x16_fp<true, SIGNED_B>(a, b, acc);
  const auto result = igemm16x16x16<true, SIGNED_B>(a, b, acc);
  return F32x8(metal::float4(result.lo), metal::float4(result.hi));
}

METAL_FUNC thread metal::float2& elements(thread metal::simdgroup_float8x8& m) {
  return (thread metal::float2&)m.thread_elements();
}
METAL_FUNC thread metal::half2& elements(thread metal::simdgroup_half8x8& m) {
  return (thread metal::half2&)m.thread_elements();
}

// A SIMD group projects up to 16 tokens onto 16 channels. Each 32-column
// slice is four 8x8 multiplies. Quantized weights have a separate FP32
// scale per output channel and group of up to two slices.
template <uint PANELS>
struct Simd8Tile {
  metal::ushort2 cell;
  metal::float2 sums[2][PANELS] = {};

  template <bool SCALED, typename Input, typename Weight>
  METAL_FUNC void accumulate(
      uint group,
      uint slices,
      const thread metal::float2 (&scale)[2],
      Input input,
      Weight weight
  ) thread {
    using namespace metal;
    float2 product[2][PANELS] = {};
    UZU_UNROLL(full)
    for (uint s = 0; s < slices; ++s) {
      const uint base = group * 8 + s * 4;
      uint4 a[PANELS];
      UZU_UNROLL(full)
      for (uint p = 0; p < PANELS; ++p)
        a[p] = input(p, base + cell.y);

      UZU_UNROLL(full)
      for (uint r = 0; r < 2; ++r) {
        // Neighboring K lanes consume the even and odd weights of the same packet.
        const auto b0 = weight(r, 0, base + cell.x / 2);
        const auto b1 = weight(r, 1, base + cell.x / 2);
        UZU_UNROLL(full)
        for (uint p = 0; p < PANELS; ++p) {
          simdgroup_half8x8 x, w;
          simdgroup_float8x8 out;
          elements(out) = SCALED ? product[r][p] : sums[r][p];
          UZU_UNROLL(full)
          for (uint i = 0; i < 4; ++i) {
            elements(x) = half2(as_type<bfloat2>(a[p][i]));
            elements(w) = half2(b0[i], b1[i]);
            simdgroup_multiply_accumulate(out, x, w, out);
          }
          if constexpr (SCALED)
            product[r][p] = elements(out);
          else
            sums[r][p] = elements(out);
        }
      }
    }
    if constexpr (SCALED) {
      UZU_UNROLL(full)
      for (uint r = 0; r < 2; ++r) {
        UZU_UNROLL(full)
        for (uint p = 0; p < PANELS; ++p)
          sums[r][p] = fma(scale[r], product[r][p], sums[r][p]);
      }
    }
  }

  template <typename Store>
  METAL_FUNC void store(uint tokens, Store emit) const {
    UZU_UNROLL(full)
    for (uint p = 0; p < PANELS; ++p) {
      const uint t = p * 8 + cell.x;
      if (t < tokens) {
        UZU_UNROLL(full)
        for (uint r = 0; r < 2; ++r)
          emit(t, r * 8 + cell.y * 2, sums[r][p]);
      }
    }
  }
};

} // namespace uzu::matmul
