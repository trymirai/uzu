enum GemmBPrologueKind : uint32_t {
  FullPrecision = 0,
  ScaleBiasDequant = 1,
  ScaleZeroPointDequant = 2,
  ScaleSymmetricDequant = 3,
};

struct GemmDTransform {
  uint raw_value;
  static const uint SCALE = 1 << 0;
  static const uint BIAS = 1 << 1;
  static const uint RHT = 1 << 2;
  static const uint SOFT_CAP = 1 << 3;
  bool contains(uint flag) { return (raw_value & flag) != 0; }
  uint bits() { return raw_value; }
};

static const uint INT8_FOLD_ENTRIES = 2 * 64;

static const uint GEMV_INPUT_ROW_TILE = 8;

struct GemmArgs {
  uint m;
  uint n;
  uint k;
  uint d_row_stride;
  uint scale_output_stride;
  uint scale_group_stride;
  uint zero_point_output_stride;
  uint zero_point_group_stride;
  float ab_scale;
  float soft_cap;
  uint gather_first_row;
  uint gather_row_count;
  uint flags;
};

enum GemmBLayout : uint32_t {
  RowMajor = 0,
  Tiled = 1,
  Tiled64 = 2,
};

enum GemmTiling : uint32_t {
  Tile8x32x32Simdgroups1x1 = 0,
  Tile64x32x32Simdgroups2x2 = 1,
  Tile64x64x16Simdgroups2x2 = 2,
  Tile64x64x32Simdgroups2x2 = 3,
  Tile32x32x32Simdgroups2x2 = 4,
  Tile16x64x64Simdgroups1x4x2 = 5,
  Tile32x64x64Simdgroups1x4x2 = 6,
  Tile64x128x32Simdgroups2x4x1 = 7,
  Tile128x128x32Simdgroups2x4x1 = 8,
};