#include <metal_stdlib>
#include "../common/defines.h"
#include "../common/dsl.h"
#include "int4_codes.h"

using namespace metal;

// Scales and lane order don't change, so this ignores rows, heads and the layout.
KERNEL(KVDemote)(
    const device uint4* int8_codes,
    device uint2* int4_codes,
    const constant uint& first_vector,
    const constant uint& vector_count,
    const uint bias SPECIALIZE,
    const uint index AXIS(vector_count, 256)
) {
  const uint4 words = int8_codes[first_vector + index] ^ (bias == 0 ? 0u : 0x80808080u);
  uint4 packed;
  METAL_PRAGMA_UNROLL
  for (ushort word = 0; word < 4; ++word) {
    const float4 codes = float4(as_type<char4>(words[word]));
    const uint4 nibbles = uint4(int4(rint(codes / uzu::kv_layout::INT4_SCALE))) & 0xFu;
    packed[word] = nibbles.x | nibbles.y << 4 | nibbles.z << 8 | nibbles.w << 12;
  }
  int4_codes[first_vector + index] = packed.xz | packed.yw << 16;
}
