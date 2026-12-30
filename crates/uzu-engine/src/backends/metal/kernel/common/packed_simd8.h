#pragma once

#include <metal_stdlib>
#include "matmul.h"

namespace uzu::packed_simd8 {
using namespace metal;

// A lane owns two adjacent columns of an 8x8 matrix. Match the order in
// which a lane consumes its eight pairs in one 64-element quantization group.
// Within each G64, lane (x, y) stores K = 8x..8x+7 from rows 2y and
// 2y+1 in the low and high halfwords. One packet per lane, no padding.
template <uint BITS>
METAL_FUNC void pack(const device uint* src, device uint* dst, uint in_dim, uint tile, uint group, uint lane) {
  const ushort2 c = matmul::lane_cell(lane);
  constexpr uint STEPS = 16 / BITS;
  using Packet = vec<uint, 8 / STEPS>;
  const uint row = tile * 8 + 2 * c.y;
  const uint stride = in_dim * BITS / 32;
  Packet codes = 0;
  UZU_UNROLL(full)
  for (uint i = 0; i < 8; ++i) {
    uint k = group * 64 + c.x * 8 + i;
    uint word = row * stride + k / (32 / BITS);
    uint shift = (k % (32 / BITS)) * BITS;
    uint pair =
        ((src[word] >> shift) & ((1u << BITS) - 1)) | (((src[word + stride] >> shift) & ((1u << BITS) - 1)) << 16);
    codes[i / STEPS] |= pair << ((i % STEPS) * BITS);
  }
  reinterpret_cast<device Packet*>(dst)[(tile * (in_dim / 64) + group) * 32 + lane] = codes;
}

METAL_FUNC half2 origin4(uint z) {
  // Replicate the byte 12 bits apart so the mask selects one zero point per half.
  return as_type<half2>(0x64006400u | ((z * 0x1001u) & 0x000f000fu));
}

// Extract both nibbles with one byte shift. Half has unit spacing at 1024
// and 1/16 spacing at 64, so the high nibble can stay in bits 4..7.
METAL_FUNC half2 unpack4(uint2 packet, uint i, half2 origin) {
  const uint pair = packet[i / 4] >> ((i / 2 % 2) * 8);
  if (i % 2)
    return as_type<half2>((pair & 0x00f000f0u) | 0x54005400u) - (origin - 960.0h);
  return as_type<half2>((pair & 0x000f000fu) | 0x64006400u) - origin;
}

// Compute an 8-token by 8-channel tile. Each lane reads exactly its own weight
// codes. Each multiply consumes one column from each of two K packets.
template <uint BITS>
METAL_FUNC float2 project(
    const device uint4* input,
    const device void* weights,
    const device bfloat* scales,
    const device uchar* zeros,
    uint row,
    uint in_dim,
    uint out_dim,
    uint begin,
    uint end,
    uint lane
) {
  const ushort2 c = matmul::lane_cell(lane);
  constexpr uint STEPS = 16 / BITS;
  using Packet = vec<uint, 8 / STEPS>;
  auto packed = static_cast<const device Packet*>(weights) + (row / 8) * (in_dim / 64) * 32 + lane;
  float2 sum = 0;
  for (uint g = begin; g < end; ++g) {
    const uint4 a[] = {input[g * 8 + c.y * 2], input[g * 8 + c.y * 2 + 1]};
    const Packet codes = packed[g * 32];
    const uint index = g * out_dim + row + 2 * c.y;
    const float2 scale = float2(*reinterpret_cast<const device bfloat2*>(scales + index));
    half2 origin = half2(1152);
    if constexpr (BITS == 4)
      origin = origin4(zeros[index / 2]);
    simdgroup_float8x8 product;
    matmul::elements(product) = float2(0);
    UZU_UNROLL(full)
    for (uint i = 0; i < 8; ++i) {
      simdgroup_half8x8 x, w;
      const half2 lo = as_type<half2>(a[0][i / 2]);
      const half2 hi = as_type<half2>(a[1][i / 2]);
      matmul::elements(x) = half2(lo[i % 2], hi[i % 2]);
      if constexpr (BITS == 4) {
        matmul::elements(w) = unpack4(codes, i, origin);
      } else {
        const uint pair = (codes[i / 2] >> ((i % 2) * 8)) & 0x00ff00ffu;
        matmul::elements(w) = as_type<half2>(pair | 0x64006400u) - origin;
      }
      simdgroup_multiply_accumulate(product, x, w, product);
    }
    sum = fma(scale, matmul::elements(product), sum);
  }
  return sum;
}

} // namespace uzu::packed_simd8
