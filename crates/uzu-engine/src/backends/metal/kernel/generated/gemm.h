// Auto-generated from gpu_types/gemm - do not edit manually
#pragma once

#include <metal_stdlib>
using namespace metal;

namespace uzu::gemm {
enum class GemmBPrologueKind : uint32_t {
  FullPrecision = 0,
  ScaleBiasDequant = 1,
  ScaleZeroPointDequant = 2,
  ScaleSymmetricDequant = 3,
};

struct GemmDTransform {
  uint32_t raw_value;
  constexpr GemmDTransform() thread : raw_value(0) {}
  constexpr GemmDTransform(uint32_t __dsl_v) thread : raw_value(__dsl_v) {}
  static constant constexpr uint32_t SCALE = 1 << 0;
  static constant constexpr uint32_t BIAS = 1 << 1;
  static constant constexpr uint32_t RHT = 1 << 2;
  static constant constexpr uint32_t SOFT_CAP = 1 << 3;
  constexpr bool contains(uint32_t flag) const thread { return (raw_value & flag) != 0; }
  constexpr bool contains(uint32_t flag) const constant { return (raw_value & flag) != 0; }
  constexpr uint32_t bits() const thread { return raw_value; }
  constexpr uint32_t bits() const constant { return raw_value; }
};

enum class GemmAPrologueKind : uint32_t {
  FullPrecision = 0,
  Int8Symmetric = 1,
  PackedHalf = 2,
};

enum class GemmBLayout : uint32_t {
  RowMajor = 0,
  MxuTiled = 1,
  InterleavedRows = 2,
};

enum class GemmTiling : uint32_t {
  Tile8x32x32_Simdgroups1x1 = 0,
  Tile64x32x32_Simdgroups2x2 = 1,
  Tile64x64x32_Simdgroups2x2 = 2,
  Tile32x32x32_Simdgroups2x2 = 3,
  Tile16x32x256_Simdgroups1x1 = 4,
  Tile16x32x256_Simdgroups1x1x4 = 5,
  Tile16x128x256_Simdgroups1x4 = 6,
  Tile32x64x256_Simdgroups2x2 = 7,
  Tile64x32x256_Simdgroups4x1 = 8,
  Tile64x64x256_Simdgroups2x2 = 9,
  Tile128x128x256_Simdgroups4x4 = 10,
  Tile8x32x64_Simdgroups1x2x4 = 11,
  Tile8x32x128_Simdgroups1x2x4 = 12,
  Tile16x32x32_Simdgroups2x1 = 13,
  Tile8x32x64_Simdgroups1x1x4 = 14,
  Tile16x32x128_Simdgroups1x2x2 = 15,
  Tile16x16x256_Simdgroups1x1x4 = 16,
  Tile64x32x256_Simdgroups1x2 = 17,
  Tile64x16x256_Simdgroups1x1x4 = 18,
  Tile64x32x128_Simdgroups1x2x2 = 19,
};

static constant constexpr uint32_t MXU_SIMDGROUP_BLOCK_K = 32;

static constant constexpr uint32_t TRELLIS_DECODE_MAX_BATCH = 8;

struct GemmAlignment {
  uint32_t raw_value;
  constexpr GemmAlignment() thread : raw_value(0) {}
  constexpr GemmAlignment(uint32_t __dsl_v) thread : raw_value(__dsl_v) {}
  static constant constexpr uint32_t M = 1 << 0;
  static constant constexpr uint32_t N = 1 << 1;
  static constant constexpr uint32_t K = 1 << 2;
  constexpr bool contains(uint32_t flag) const thread { return (raw_value & flag) != 0; }
  constexpr bool contains(uint32_t flag) const constant { return (raw_value & flag) != 0; }
  constexpr uint32_t bits() const thread { return raw_value; }
  constexpr uint32_t bits() const constant { return raw_value; }
};
} // namespace uzu::gemm
