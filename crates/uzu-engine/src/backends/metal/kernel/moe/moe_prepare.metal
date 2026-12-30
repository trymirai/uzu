#include "../common/dsl.h"
#include "../common/packed_simd8.h"

REQUIRE(model_dim % 8 == 0)
KERNEL(MoePrepareRouter)(
    const device uint4* source,
    device uint4* packed,
    const constant uint& model_dim,
    const constant uint& experts,
    uint packet AXIS(experts*(model_dim / 8), 256)
) {
  uint row_packets = model_dim / 8;
  uint row = packet / row_packets, column = packet % row_packets;
  uint stripe_start = column / 32 * 32;
  uint stripe_width = min(32u, row_packets - stripe_start);
  packed[size_t(stripe_start) * experts + row * stripe_width + column - stripe_start] = source[packet];
}

REQUIRE(input_dim % 32 == 0)
REQUIRE(output_dim % 16 == 0)
KERNEL(MoePrepareExperts)(
    const device uint* source,
    device uint* packed,
    const bool pack_int8 SPECIALIZE,
    const bool packed_simd8 SPECIALIZE,
    const constant uint& input_dim,
    const constant uint& output_dim,
    const constant uint& experts,
    uint lane THREADS(32),
    uint group GROUPS(input_dim.div_ceil(64)),
    uint tile GROUPS(output_dim / 16),
    uint expert GROUPS(experts)
) {
  uint stride = input_dim / 8;
  uint k = group * 8;
  uint slices = min(2u, (stride - k) / 4);
  const auto cell = uzu::matmul::lane_cell(lane);
  size_t expert_base = size_t(expert) * output_dim * stride;
  if (packed_simd8) {
    for (uint i = 0; i < 2; ++i)
      uzu::packed_simd8::pack<4>(source + expert_base, packed + expert_base, input_dim, tile * 2 + i, group, lane);
    return;
  }
  size_t source_tile = expert_base + size_t(tile) * 16 * stride;
  size_t packed_tile = expert_base + size_t(k) * output_dim + tile * 16 * (slices * 4);
  // FP16 path (Nvfp4): put even and odd nibbles in separate halfwords so one mask extracts an FP16 pair.
  // INT8 path (MiraiM): pack (w0,w4), (w1,w5), (w2,w6), (w3,w7) per byte so & 0x0F0F0F0F yields (w0..w3) and
  // (>> 4) & 0x0F0F0F0F yields (w4..w7) in natural contiguous activation order for igemm.
  auto pack_nibbles = [&](uint word) {
    uint out = 0;
    if (pack_int8) {
      UZU_UNROLL(full)
      for (uint i = 0; i < 4; ++i) {
        uint lo = (word >> (4 * i)) & 15u;
        uint hi = (word >> (16 + 4 * i)) & 15u;
        out |= (lo | (hi << 4)) << (8 * i);
      }
    } else {
      UZU_UNROLL(full)
      for (uint i = 0; i < 4; ++i) {
        out |= ((word >> (8 * i)) & 15u) << (4 * i);
        out |= ((word >> (8 * i + 4)) & 15u) << (16 + 4 * i);
      }
    }
    return out;
  };
  for (uint slice = 0; slice < slices; ++slice) {
    uint index = cell.x * stride + k + slice * 4 + cell.y;
    size_t dst = packed_tile + (lane * slices + slice) * 2;
    packed[dst] = pack_nibbles(source[source_tile + index]);
    packed[dst + 1] = pack_nibbles(source[source_tile + index + 8 * stride]);
  }
}
