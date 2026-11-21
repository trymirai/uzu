#include "../../common/cache_control.h"
#include "../../common/dsl.h"
#include "../../common/nax.h"
#include "../../common/soft_cap.h"
#include "../../generated/gemm.h"
#include "../../hadamard_transform/hadamard_transform.h"
#include "common/arguments.h"
#include "common/quant_metadata.h"
#include "common/tile.h"

using namespace metal;
using namespace uzu;
using namespace uzu::gemm;

#define GEMV_MXU_TILED_SIMDGROUPS 8u

static METAL_FUNC BF16x8 mxu_w4_unpack_plus128(uint w) {
  uint4 packed(
      ((w & 0x0000000Fu) | ((w & 0x000000F0u) << 12)) | 0x43004300u,
      (((w >> 8) & 0x0000000Fu) | (((w >> 8) & 0x000000F0u) << 12)) | 0x43004300u,
      (((w >> 16) & 0x0000000Fu) | (((w >> 16) & 0x000000F0u) << 12)) | 0x43004300u,
      (((w >> 24) & 0x0000000Fu) | (((w >> 24) & 0x000000F0u) << 12)) | 0x43004300u
  );
  return as_type<BF16x8>(packed);
}

static METAL_FUNC float mxu_w4_dot_f32(float4 x_lo, float4 x_hi, BF16x8 w_bf) {
  float4 p = x_lo * float4(w_bf.lo);
  p = fma(x_hi, float4(w_bf.hi), p);
  return (p.x + p.y) + (p.z + p.w);
}

template <uint GROUP_SIZE>
VARIANTS(GROUP_SIZE, 32, 64)
KERNEL(GemvMxuTiled)(
    const device uint4* b,
    const device bfloat* scales,
    const device bfloat* a,
    device bfloat* d,
    const device bfloat* output_bias
        OPTIONAL(output_transform.contains(GemmDTransform::BIAS)),
    const device int32_t* hadamard_factors
        OPTIONAL(output_transform.contains(GemmDTransform::RHT)),
    const constant uint& in_vec_size,
    const constant uint& out_vec_size,
    const constant float& ab_scale,
    const constant uint& scale_output_stride,
    const constant uint& scale_group_stride,
    const constant float& soft_cap
        OPTIONAL(output_transform.contains(GemmDTransform::SOFT_CAP)),
    const GemmDTransform output_transform SPECIALIZE,
    const bool signed_codes SPECIALIZE,
    threadgroup float shared_results[GEMV_MXU_TILED_SIMDGROUPS * 32],
    const uint block GROUPS(out_vec_size / 32),
    const uint lane THREADS(32),
    const uint k_slice THREADS(GEMV_MXU_TILED_SIMDGROUPS)
) {
  constexpr uint K_SPLIT = GEMV_MXU_TILED_SIMDGROUPS;
  using Tile = GemvTile<1, 32, 4, 1, K_SPLIT, K_SPLIT>;
  using Ops = GemvOperands<bfloat, bfloat, bfloat>;
  using Metadata = QuantMetadata<Tile, bfloat, bfloat, bfloat, GemmBPrologueKind::ScaleSymmetricDequant, 8>;
  constexpr uint CHUNK_VALUES = 32;
  constexpr uint SEGMENT_VECTORS = 2;
  constexpr uint BLOCK_CHUNK_VECTORS = 32 * SEGMENT_VECTORS;
  const Ops ops = {
      reinterpret_cast<const device uint32_t*>(b),
      scales,
      nullptr,
      nullptr,
      a,
      d,
      output_bias,
      hadamard_factors,
      nullptr
  };
  const GemvParams params = {
      in_vec_size,
      out_vec_size,
      out_vec_size,
      scale_output_stride,
      scale_group_stride,
      0,
      0,
      1,
      ab_scale,
      soft_cap,
      output_transform,
      false,
      signed_codes,
      GemmBLayout::MxuTiled
  };

  const uint pair = lane % 16;
  const uint parity = lane / 16;
  const uint y = (pair & 3) | (pair >> 3 << 2);
  const uint half_index = pair >> 2 & 1;
  uint rows[Tile::ROWS_PER_LANE];
  METAL_PRAGMA_UNROLL
  for (uint slot = 0; slot < Tile::ROWS_PER_LANE; ++slot) {
    rows[slot] = block * 32 + y + 8 * slot;
  }
  const uint chunks = in_vec_size / CHUNK_VALUES;
  const device uint4* block_weights = b + block * (in_vec_size / CHUNK_VALUES) * BLOCK_CHUNK_VECTORS;

  float result[1][Tile::ROWS_PER_LANE] = {{0}};
#pragma clang loop unroll_count(2)
  for (uint chunk = 2 * k_slice + parity; chunk < chunks; chunk += 2 * K_SPLIT) {
    const device uint4* source = block_weights + chunk * BLOCK_CHUNK_VECTORS + pair * 2 * SEGMENT_VECTORS;
    uint4 packed[2 * SEGMENT_VECTORS];
    METAL_PRAGMA_UNROLL
    for (uint vector = 0; vector < 2 * SEGMENT_VECTORS; ++vector) {
      packed[vector] = source[vector];
    }
    Metadata metadata;
    metadata.load(chunk * CHUNK_VALUES / GROUP_SIZE, rows, ops, params);
    float partial[1][Tile::ROWS_PER_LANE] = {{0}};
    float input_sum[1] = {0};
    const device bfloat* input = a + chunk * CHUNK_VALUES + 8 * half_index;
    METAL_PRAGMA_UNROLL
    for (uint step = 0; step < 2; ++step) {
      float input_values[8];
      METAL_PRAGMA_UNROLL
      for (uint i = 0; i < 4; ++i) {
        input_values[i] = float(input[4 * step + i]);
        input_values[4 + i] = float(input[16 + 4 * step + i]);
      }
      METAL_PRAGMA_UNROLL
      for (uint slot = 0; slot < Tile::ROWS_PER_LANE; ++slot) {
        float weight_values[8];
        metadata.decode(packed, step * 4 + slot, slot, weight_values);
        METAL_PRAGMA_UNROLL
        for (uint i = 0; i < 8; ++i) {
          partial[0][slot] = fma(input_values[i], weight_values[i], partial[0][slot]);
        }
      }
    }
    metadata.fold(result, partial, input_sum);
  }

  METAL_PRAGMA_UNROLL
  for (uint slot = 0; slot < Tile::ROWS_PER_LANE; ++slot) {
    result[0][slot] += simd_shuffle_xor(result[0][slot], 4);
    result[0][slot] += simd_shuffle_xor(result[0][slot], 16);
    if ((lane & 20) == 0) {
      shared_results[k_slice * 32 + y + 8 * slot] = result[0][slot];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (k_slice != 0) {
    return;
  }

  float value = 0.0f;
  METAL_PRAGMA_UNROLL
  for (uint slice = 0; slice < K_SPLIT; ++slice) {
    value += shared_results[slice * 32 + lane];
  }
  const uint row = block * 32 + lane;
  const bool fused_hadamard = output_transform.contains(GemmDTransform::RHT);
  if (output_transform.contains(GemmDTransform::SCALE)) {
    value *= ab_scale;
  }
  if (!fused_hadamard && output_transform.contains(GemmDTransform::BIAS)) {
    value += float(output_bias[row]);
  }
  if (output_transform.contains(GemmDTransform::SOFT_CAP)) {
    value = apply_soft_cap(value, soft_cap);
  }
  const bfloat output = bfloat(value);
  if (fused_hadamard) {
    const uint lane_column = lane % hadamard::LANES_PER_BLOCK * hadamard::VECTOR_SIZE;
    float4 values;
    METAL_PRAGMA_UNROLL
    for (uint i = 0; i < hadamard::VECTOR_SIZE; ++i) {
      values[i] = simd_shuffle(float(output), lane_column + i);
    }
    const uint first_row = block * HADAMARD_TRANSFORM_BLOCK_SIZE + lane_column;
    const float4 rotated = hadamard::simdgroup_transform_vector(ushort(lane), values, HADAMARD_TRANSFORM_BLOCK_SIZE);
    if (lane < hadamard::LANES_PER_BLOCK) {
      auto result = vec<bfloat, hadamard::VECTOR_SIZE>(rotated * float4(load_vec4(hadamard_factors + first_row)));
      if (output_transform.contains(GemmDTransform::BIAS)) {
        result = vec<bfloat, hadamard::VECTOR_SIZE>(float4(result) + float4(load_vec4(output_bias + first_row)));
      }
      store_vec4(d + first_row, result);
    }
    return;
  }
  d[row] = output;
}

// Coalesced W4 MxuTiled GEMV: each 32-row x 32-col chunk is 32 contiguous uint4s (512 B = 4 cachelines),
// loaded in one coalesced instruction per SIMDgroup with zero-convert | 0x4300 BF16 unpack.
template <GemmBPrologueKind B_PROLOGUE, uint GROUP_SIZE, uint K_SPLIT>
VARIANTS(
    B_PROLOGUE,
    GemmBPrologueKind::ScaleBiasDequant,
    GemmBPrologueKind::ScaleZeroPointDequant,
    GemmBPrologueKind::ScaleSymmetricDequant)
VARIANTS(GROUP_SIZE, 32, 64)
VARIANTS(K_SPLIT, 4, 8)
KERNEL(GemvMxuTiledW4)(
    const device uint4* b,
    const device bfloat* scales,
    const device uint8_t* zero_points OPTIONAL(B_PROLOGUE == GemmBPrologueKind::ScaleZeroPointDequant),
    const device bfloat* biases OPTIONAL(B_PROLOGUE == GemmBPrologueKind::ScaleBiasDequant),
    const device uint4* a,
    device bfloat* d,
    const device bfloat* output_bias OPTIONAL(output_transform.contains(GemmDTransform::BIAS)),
    const device int32_t* hadamard_factors OPTIONAL(output_transform.contains(GemmDTransform::RHT)),
    const constant uint& in_vec_size,
    const constant uint& out_vec_size,
    const constant float& ab_scale OPTIONAL(output_transform.contains(GemmDTransform::SCALE)),
    const constant uint& scale_output_stride,
    const constant uint& scale_group_stride,
    const constant uint& zero_point_output_stride OPTIONAL(B_PROLOGUE == GemmBPrologueKind::ScaleZeroPointDequant),
    const constant uint& zero_point_group_stride OPTIONAL(B_PROLOGUE == GemmBPrologueKind::ScaleZeroPointDequant),
    const constant float& soft_cap OPTIONAL(output_transform.contains(GemmDTransform::SOFT_CAP)),
    const GemmDTransform output_transform SPECIALIZE,
    const bool signed_codes SPECIALIZE,
    threadgroup float* shared_results THREADGROUP(K_SPLIT * 32),
    const uint block GROUPS(out_vec_size / 32),
    const uint lane THREADS(32),
    const uint k_slice THREADS(K_SPLIT)
) {
  constexpr uint CHUNKS_PER_GROUP = GROUP_SIZE / 32u;
  const uint chunks = in_vec_size / 32u;
  const uint groups = in_vec_size / GROUP_SIZE;

  // Inverse of MxuFragmentOps<true>::get_position(lane): y in 0..7, x_word in 0..3 (8 W4 cols/word).
  const uint quad = lane >> 2;
  const uint y = (quad & 4u) + ((lane >> 1) & 3u);
  const uint x_word = (quad & 2u) + (lane & 1u);
  const uint base_row = block * 32u + y;
  const uint sign_mask = signed_codes ? W4_SIGN_MASK : 0u;

  const device uint4* block_weights = b + size_t(block) * chunks * 32u;

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  UZU_UNROLL(1)
  for (uint g = k_slice; g < groups; g += K_SPLIT) {
    // Issue all cold DRAM loads for this group (weights + scales + zero_points/biases) together so
    // metadata misses overlap with weight fetches instead of serializing behind the dot products.
    uint4 w_grp[CHUNKS_PER_GROUP];
    BF16x8 x_grp[CHUNKS_PER_GROUP];
    UZU_UNROLL(full)
    for (uint c = 0; c < CHUNKS_PER_GROUP; ++c) {
      const uint chunk = g * CHUNKS_PER_GROUP + c;
      w_grp[c] = load_cache_control<CachePolicy::BypassL1L2>(block_weights + chunk * 32u + lane);
      x_grp[c] = as_type<BF16x8>(a[chunk * 4u + x_word]);
    }
    float sc[4];
    float aux[4];
    UZU_UNROLL(full)
    for (uint slot = 0; slot < 4u; ++slot) {
      const uint row = base_row + 8u * slot;
      const uint s_idx = row * scale_output_stride + g * scale_group_stride;
      sc[slot] = float(scales[s_idx]);
      if constexpr (B_PROLOGUE == GemmBPrologueKind::ScaleZeroPointDequant) {
        const uint zp_idx = row * zero_point_output_stride + g * zero_point_group_stride;
        aux[slot] = 128.0f + float(decode_zero_point<4>(zero_points + zp_idx / 2u, zp_idx & 1u));
      } else if constexpr (B_PROLOGUE == GemmBPrologueKind::ScaleBiasDequant) {
        aux[slot] = float(biases[s_idx]);
      } else {
        aux[slot] = 136.0f;
      }
    }

    float d_row[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float xs = 0.0f;
    UZU_UNROLL(full)
    for (uint c = 0; c < CHUNKS_PER_GROUP; ++c) {
      const uint4 w = w_grp[c];
      const float4 x_lo = float4(x_grp[c].lo);
      const float4 x_hi = float4(x_grp[c].hi);
      const float4 x_sum4 = x_lo + x_hi;
      xs += (x_sum4.x + x_sum4.y) + (x_sum4.z + x_sum4.w);
      d_row[0] += mxu_w4_dot_f32(x_lo, x_hi, mxu_w4_unpack_plus128(w.x ^ sign_mask));
      d_row[1] += mxu_w4_dot_f32(x_lo, x_hi, mxu_w4_unpack_plus128(w.y ^ sign_mask));
      d_row[2] += mxu_w4_dot_f32(x_lo, x_hi, mxu_w4_unpack_plus128(w.z ^ sign_mask));
      d_row[3] += mxu_w4_dot_f32(x_lo, x_hi, mxu_w4_unpack_plus128(w.w ^ sign_mask));
    }

    UZU_UNROLL(full)
    for (uint slot = 0; slot < 4u; ++slot) {
      if constexpr (B_PROLOGUE == GemmBPrologueKind::ScaleBiasDequant) {
        acc[slot] = fma(sc[slot], fma(-128.0f, xs, d_row[slot]), fma(aux[slot], xs, acc[slot]));
      } else {
        acc[slot] = fma(sc[slot], fma(-aux[slot], xs, d_row[slot]), acc[slot]);
      }
    }
  }

  // Lanes sharing `y` differ only in bits 0 and 3 (x_word = 0..3).
  UZU_UNROLL(full)
  for (uint slot = 0; slot < 4u; ++slot) {
    float v = acc[slot];
    v += simd_shuffle_xor(v, 1);
    v += simd_shuffle_xor(v, 8);
    if ((lane & 9u) == 0u) {
      shared_results[k_slice * 32u + y + 8u * slot] = v;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (k_slice != 0u) {
    return;
  }

  float value = 0.0f;
  UZU_UNROLL(full)
  for (uint slice = 0; slice < K_SPLIT; ++slice) {
    value += shared_results[slice * 32u + lane];
  }
  const uint row = block * 32u + lane;
  const bool fused_hadamard = output_transform.contains(GemmDTransform::RHT);
  if (output_transform.contains(GemmDTransform::SCALE)) {
    value *= ab_scale;
  }
  if (!fused_hadamard && output_transform.contains(GemmDTransform::BIAS)) {
    value += float(output_bias[row]);
  }
  if (output_transform.contains(GemmDTransform::SOFT_CAP)) {
    value = apply_soft_cap(value, soft_cap);
  }
  const bfloat rounded = bfloat(value);
  if (fused_hadamard) {
    float h = float(rounded);
    hadamard::simdgroup_transform<1, 32>(ushort(lane), &h);
    bfloat out = bfloat(h * float(hadamard_factors[row]));
    if (output_transform.contains(GemmDTransform::BIAS)) {
      out = bfloat(float(out) + float(output_bias[row]));
    }
    d[row] = out;
    return;
  }
  d[row] = rounded;
}
