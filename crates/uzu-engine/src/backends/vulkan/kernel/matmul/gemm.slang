import definitions;
import matmul.common.matmul;
import matmul.common.loader;
import generated.trellis;
import matmul.common.int8_operands;
import generated.gemm;
import generated.quantization;
import matmul.common.tensor_tile;
import matmul.gemm.common.gemm_tiling;
import matmul.gemm.common.operands;

using namespace linalg;

[[SpecializationConstant]] public const uint Gemm_specialize_shared_a_elements = 1;
[[SpecializationConstant]] public const uint Gemm_specialize_shared_b_elements = 1;

// One struct per operand rather than one sized by `ROLE == 0 ? a : b`: some drivers mis-evaluate a specialization
// constant select used as an array length.
public struct GemmStorageA<T> : IThreadgroupStorage<T> {
  static groupshared T data[Gemm_specialize_shared_a_elements];
  public static T read(uint index) { return data[index]; }
  public static void write(uint index, T value) { data[index] = value; }
}

public struct GemmStorageB<T> : IThreadgroupStorage<T> {
  static groupshared T data[Gemm_specialize_shared_b_elements];
  public static T read(uint index) { return data[index]; }
  public static void write(uint index, T value) { data[index] = value; }
}

[[Variants("A", "float, bf16")]]
[[Variants("B", "float, bf16")]]
[[Variants("D", "float, bf16")]]
[[Kernel]]
[[Precondition("new", "!tiling.is_tensor() && NUM_SIMDGROUPS == tiling.simdgroups()")]]
[[Precondition("new", "alignment < 8")]]
[[Precondition("new", "shared_a_elements == tiling.scalar_staging(true, A.size_in_bytes() as u32)")]]
[[Precondition("new", "shared_b_elements == tiling.scalar_staging(false, B.size_in_bytes() as u32)")]]
[[Precondition("new", "b_prologue == GemmBPrologueKind::FullPrecision || ((quantization_mode == QuantizationMode::U4 || quantization_mode == QuantizationMode::U8) && group_size > 0 && group_size.is_multiple_of(tiling.block_k()))")]]
[[Precondition("encode", "b_prologue == GemmBPrologueKind::FullPrecision || quantization_mode != QuantizationMode::U4 || k.is_multiple_of(2)")]]
[[Precondition("encode", "(alignment & 1) == 0 || m.is_multiple_of(tiling.block_m())")]]
[[Precondition("encode", "(alignment & 2) == 0 || n.is_multiple_of(tiling.block_n())")]]
[[Precondition("encode", "(alignment & 4) == 0 || k.is_multiple_of(tiling.block_k())")]]
public func Gemm<A: IStorageFloat, B: IStorageFloat, D: IStorageFloat>(
  Ptr<uint, Access.Read> b,
  [[Optional("b_prologue != GemmBPrologueKind::FullPrecision")]] Ptr<B, Access.Read> scales,
  [[Optional("b_prologue == GemmBPrologueKind::ScaleBiasDequant")]] Ptr<B, Access.Read> biases,
  [[Optional("b_prologue == GemmBPrologueKind::ScaleZeroPointDequant")]] Ptr<uint8_t, Access.Read> zero_points,
  Ptr<A, Access.Read> a,
  Ptr<D, Access.ReadWrite> d,
  [[Optional("has_bias")]] Ptr<B, Access.Read> bias,
  uint k,
  uint n,
  uint m,
  uint d_row_stride,
  [[Optional("b_prologue != GemmBPrologueKind::FullPrecision")]] uint scale_output_stride,
  [[Optional("b_prologue != GemmBPrologueKind::FullPrecision")]] uint scale_group_stride,
  [[Optional("b_prologue == GemmBPrologueKind::ScaleZeroPointDequant")]] uint zero_point_output_stride,
  [[Optional("b_prologue == GemmBPrologueKind::ScaleZeroPointDequant")]] uint zero_point_group_stride,
  [[Optional("has_scale")]] float ab_scale,
  [[Optional("has_soft_cap")]] float soft_cap,
  [[Groups("n.div_ceil(tiling.block_n())")]] uint column_tile,
  [[Groups("m.div_ceil(tiling.block_m())")]] uint row_tile,
  [[Threads("32")]] uint simd_lane,
  [[Threads("NUM_SIMDGROUPS")]] uint simd_group,
  [[Specialize]] bool has_scale,
  [[Specialize]] bool has_bias,
  [[Specialize]] bool has_soft_cap,
  [[Specialize]] GemmBPrologueKind b_prologue,
  [[Specialize]] QuantizationMode quantization_mode,
  [[Specialize]] bool signed_codes,
  [[Specialize]] uint group_size,
  [[Specialize]] GemmTiling tiling,
  [[Specialize]] uint alignment,
  [[Specialize]] uint NUM_SIMDGROUPS,
  [[Specialize]] uint shared_a_elements,
  [[Specialize]] uint shared_b_elements,
) {
  ThreadContext thread_context = { simd_group * 32 + simd_lane, simd_group, simd_lane };
  DenseOperand<A> left = { a, k };
  GemmParams params = { m, n, k, ab_scale, soft_cap, has_scale, has_bias, has_soft_cap, false, alignment, d_row_stride, 0, 0 };
  let position = uint2(column_tile, row_tile);
  if (b_prologue == GemmBPrologueKind.FullPrecision) {
    FullPrecisionRight<B> right = { { Ptr<B, Access.Read>(b), k } };
    gemm_simdgroup<A, B, D, FullPrecisionRight<B>, GemmStorageA<A>, GemmStorageB<B>>(
      tiling, left, right, d, bias, params, position, thread_context
    );
  } else {
    QuantizedRight<B> right = {
      gemm_weights<B>(b, scales, biases, zero_points, group_size, scale_output_stride, scale_group_stride,
        zero_point_output_stride, zero_point_group_stride, quantization_mode, signed_codes, b_prologue, k,
        GemmBLayout.RowMajor)
    };
    gemm_simdgroup<A, B, D, QuantizedRight<B>, GemmStorageA<A>, GemmStorageB<B>>(
      tiling, left, right, d, bias, params, position, thread_context
    );
  }
}

[[SpecializationConstant]] public const uint GemmTensor_specialize_shared_words = 1;
[[SpecializationConstant]] public const uint GemmTensorFp16_specialize_shared_words = 1;

public struct GemmTensorShared : ITensorShared<BFloat16> {
  static groupshared uint4 data[GemmTensor_specialize_shared_words];
  public static uint4 read(uint word) { return data[word]; }
  public static void write(uint word, uint4 value) { data[word] = value; }
  public static CoopMat<BFloat16, MemoryScope.Subgroup, 16, 16, USE> load<
    let USE : CoopMatMatrixUse,
    let LAYOUT : CoopMatMatrixLayout
  >(uint word, uint stride) {
    return CoopMat<BFloat16, MemoryScope.Subgroup, 16, 16, USE>.Load<LAYOUT, uint4>(data, word, stride);
  }
  public static void store(
    CoopMat<float, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixAccumulator> value,
    uint word,
    uint stride
) {
    value.Store<CoopMatMatrixLayout.RowMajor, uint4>(data, word, stride);
  }
}

public struct GemmTensorFp16Shared : ITensorShared<half> {
  static groupshared uint4 data[GemmTensorFp16_specialize_shared_words];
  public static uint4 read(uint word) { return data[word]; }
  public static void write(uint word, uint4 value) { data[word] = value; }
  public static CoopMat<half, MemoryScope.Subgroup, 16, 16, USE> load<
    let USE : CoopMatMatrixUse,
    let LAYOUT : CoopMatMatrixLayout
  >(uint word, uint stride) {
    return CoopMat<half, MemoryScope.Subgroup, 16, 16, USE>.Load<LAYOUT, uint4>(data, word, stride);
  }
  public static void store(
    CoopMat<float, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixAccumulator> value,
    uint word,
    uint stride
) {
    value.Store<CoopMatMatrixLayout.RowMajor, uint4>(data, word, stride);
  }
}

void gemm_tensor_dispatch<
  B : IStorageFloat,
  D : IStorageFloat,
  M : ICoopElement,
  MStorage : IStorageFloat,
  S : ITensorShared<M>,
  let PACK_F16 : bool
>(
  Ptr<uint, Access.Read> b,
  Ptr<B, Access.Read> scales,
  Ptr<B, Access.Read> biases,
  Ptr<uint8_t, Access.Read> zero_points,
  Ptr<B, Access.Read> a,
  Ptr<D, Access.ReadWrite> d,
  Ptr<B, Access.Read> bias,
  uint k,
  uint n,
  uint m,
  uint d_row_stride,
  uint scale_output_stride,
  uint scale_group_stride,
  uint zero_point_output_stride,
  uint zero_point_group_stride,
  float ab_scale,
  float soft_cap,
  uint2 tile,
  uint tid,
  bool has_scale,
  bool has_bias,
  bool has_soft_cap,
  GemmBPrologueKind b_prologue,
  QuantizationMode quantization_mode,
  bool signed_codes,
  uint group_size,
  GemmTiling tiling,
) {
  GemmParams params = { m, n, k, ab_scale, soft_cap, has_scale, has_bias, has_soft_cap, false, 0, d_row_stride, 0, 0 };
  let dense = Ptr<B, Access.Read>(b);
  let weights = gemm_weights<B>(b, scales, biases, zero_points, group_size, scale_output_stride, scale_group_stride,
    zero_point_output_stride, zero_point_group_stride, quantization_mode, signed_codes, b_prologue, k,
    GemmBLayout.RowMajor);
  let quantized = b_prologue != GemmBPrologueKind.FullPrecision;
  if (tiling == GemmTiling.Tile16x64x64Simdgroups1x4x2) {
    gemm_tensor_run<B, D, M, MStorage, S, PACK_F16, 16, 64, 64, 1, 4, 2>(
      a, dense, weights, quantized, d, bias, params, tile, tid
    );
  } else if (tiling == GemmTiling.Tile32x64x64Simdgroups1x4x2) {
    gemm_tensor_run<B, D, M, MStorage, S, PACK_F16, 32, 64, 64, 1, 4, 2>(
      a, dense, weights, quantized, d, bias, params, tile, tid
    );
  } else if (tiling == GemmTiling.Tile64x128x32Simdgroups2x4x1) {
    gemm_tensor_run<B, D, M, MStorage, S, PACK_F16, 64, 128, 32, 2, 4, 1>(
      a, dense, weights, quantized, d, bias, params, tile, tid
    );
  } else if (tiling == GemmTiling.Tile128x128x32Simdgroups2x4x1) {
    gemm_tensor_run<B, D, M, MStorage, S, PACK_F16, 128, 128, 32, 2, 4, 1>(
      a, dense, weights, quantized, d, bias, params, tile, tid
    );
  }
}

[[Variants("B", "bf16")]]
[[Variants("D", "float, bf16")]]
[[Kernel]]
[[RequiredSubgroupSize("32")]]
[[Precondition("new", "context.device().physical_device.capabilities.contains(VkDeviceCapabilities::BF16_TENSOR_CORES | VkDeviceCapabilities::SUBGROUP_SIZE_32)")]]
[[Precondition("new", "tiling.is_tensor() && NUM_SIMDGROUPS == tiling.simdgroups()")]]
[[Precondition("new", "shared_words == tiling.tensor_staging()")]]
[[Precondition("new", "b_prologue == GemmBPrologueKind::FullPrecision || ((quantization_mode == QuantizationMode::U4 || quantization_mode == QuantizationMode::U8) && group_size > 0 && group_size.is_multiple_of(16))")]]
[[Precondition("encode", "b_prologue == GemmBPrologueKind::FullPrecision || quantization_mode != QuantizationMode::U4 || k.is_multiple_of(2)")]]
public func GemmTensor<B: IStorageFloat, D: IStorageFloat>(
  Ptr<uint, Access.Read> b,
  [[Optional("b_prologue != GemmBPrologueKind::FullPrecision")]] Ptr<B, Access.Read> scales,
  [[Optional("b_prologue == GemmBPrologueKind::ScaleBiasDequant")]] Ptr<B, Access.Read> biases,
  [[Optional("b_prologue == GemmBPrologueKind::ScaleZeroPointDequant")]] Ptr<uint8_t, Access.Read> zero_points,
  Ptr<B, Access.Read> a,
  Ptr<D, Access.ReadWrite> d,
  [[Optional("has_bias")]] Ptr<B, Access.Read> bias,
  uint k,
  uint n,
  uint m,
  uint d_row_stride,
  [[Optional("b_prologue != GemmBPrologueKind::FullPrecision")]] uint scale_output_stride,
  [[Optional("b_prologue != GemmBPrologueKind::FullPrecision")]] uint scale_group_stride,
  [[Optional("b_prologue == GemmBPrologueKind::ScaleZeroPointDequant")]] uint zero_point_output_stride,
  [[Optional("b_prologue == GemmBPrologueKind::ScaleZeroPointDequant")]] uint zero_point_group_stride,
  [[Optional("has_scale")]] float ab_scale,
  [[Optional("has_soft_cap")]] float soft_cap,
  [[Groups("n.div_ceil(tiling.block_n())")]] uint column_tile,
  [[Groups("m.div_ceil(tiling.block_m())")]] uint row_tile,
  [[Threads("32")]] uint simd_lane,
  [[Threads("NUM_SIMDGROUPS")]] uint simd_group,
  [[Specialize]] bool has_scale,
  [[Specialize]] bool has_bias,
  [[Specialize]] bool has_soft_cap,
  [[Specialize]] GemmBPrologueKind b_prologue,
  [[Specialize]] QuantizationMode quantization_mode,
  [[Specialize]] bool signed_codes,
  [[Specialize]] uint group_size,
  [[Specialize]] GemmTiling tiling,
  [[Specialize]] uint NUM_SIMDGROUPS,
  [[Specialize]] uint shared_words,
) {
  gemm_tensor_dispatch<B, D, BFloat16, B, GemmTensorShared, false>(
    b, scales, biases, zero_points, a, d, bias, k, n, m, d_row_stride, scale_output_stride, scale_group_stride,
    zero_point_output_stride, zero_point_group_stride, ab_scale, soft_cap, uint2(column_tile, row_tile),
    simd_group * 32 + simd_lane, has_scale, has_bias, has_soft_cap, b_prologue, quantization_mode, signed_codes,
    group_size, tiling
  );
}

[[Variants("B", "bf16")]]
[[Variants("D", "float, bf16")]]
[[Kernel]]
[[RequiredSubgroupSize("32")]]
[[Precondition("new", "context.device().physical_device.capabilities.contains(VkDeviceCapabilities::FP16_TENSOR_CORES | VkDeviceCapabilities::SUBGROUP_SIZE_32)")]]
[[Precondition("new", "tiling.is_tensor() && NUM_SIMDGROUPS == tiling.simdgroups()")]]
[[Precondition("new", "shared_words == tiling.tensor_staging()")]]
[[Precondition("new", "b_prologue == GemmBPrologueKind::FullPrecision || ((quantization_mode == QuantizationMode::U4 || quantization_mode == QuantizationMode::U8) && group_size > 0 && group_size.is_multiple_of(16))")]]
[[Precondition("encode", "b_prologue == GemmBPrologueKind::FullPrecision || quantization_mode != QuantizationMode::U4 || k.is_multiple_of(2)")]]
public func GemmTensorFp16<B: IStorageFloat, D: IStorageFloat>(
  Ptr<uint, Access.Read> b,
  [[Optional("b_prologue != GemmBPrologueKind::FullPrecision")]] Ptr<B, Access.Read> scales,
  [[Optional("b_prologue == GemmBPrologueKind::ScaleBiasDequant")]] Ptr<B, Access.Read> biases,
  [[Optional("b_prologue == GemmBPrologueKind::ScaleZeroPointDequant")]] Ptr<uint8_t, Access.Read> zero_points,
  Ptr<B, Access.Read> a,
  Ptr<D, Access.ReadWrite> d,
  [[Optional("has_bias")]] Ptr<B, Access.Read> bias,
  uint k,
  uint n,
  uint m,
  uint d_row_stride,
  [[Optional("b_prologue != GemmBPrologueKind::FullPrecision")]] uint scale_output_stride,
  [[Optional("b_prologue != GemmBPrologueKind::FullPrecision")]] uint scale_group_stride,
  [[Optional("b_prologue == GemmBPrologueKind::ScaleZeroPointDequant")]] uint zero_point_output_stride,
  [[Optional("b_prologue == GemmBPrologueKind::ScaleZeroPointDequant")]] uint zero_point_group_stride,
  [[Optional("has_scale")]] float ab_scale,
  [[Optional("has_soft_cap")]] float soft_cap,
  [[Groups("n.div_ceil(tiling.block_n())")]] uint column_tile,
  [[Groups("m.div_ceil(tiling.block_m())")]] uint row_tile,
  [[Threads("32")]] uint simd_lane,
  [[Threads("NUM_SIMDGROUPS")]] uint simd_group,
  [[Specialize]] bool has_scale,
  [[Specialize]] bool has_bias,
  [[Specialize]] bool has_soft_cap,
  [[Specialize]] GemmBPrologueKind b_prologue,
  [[Specialize]] QuantizationMode quantization_mode,
  [[Specialize]] bool signed_codes,
  [[Specialize]] uint group_size,
  [[Specialize]] GemmTiling tiling,
  [[Specialize]] uint NUM_SIMDGROUPS,
  [[Specialize]] uint shared_words,
) {
  gemm_tensor_dispatch<B, D, half, half, GemmTensorFp16Shared, true>(
    b, scales, biases, zero_points, a, d, bias, k, n, m, d_row_stride, scale_output_stride, scale_group_stride,
    zero_point_output_stride, zero_point_group_stride, ab_scale, soft_cap, uint2(column_tile, row_tile),
    simd_group * 32 + simd_lane, has_scale, has_bias, has_soft_cap, b_prologue, quantization_mode, signed_codes,
    group_size, tiling
  );
}

[[SpecializationConstant]] public const uint GemmInt8_specialize_shared_words = 1;
[[SpecializationConstant]] public const uint GemmInt8K16_specialize_shared_words = 1056;
[[SpecializationConstant]] public const uint GemmInt8K16_specialize_ROW_BLOCK = 16;
[[SpecializationConstant]] public const uint GemmInt8Nv_specialize_shared_words = 1;
[[SpecializationConstant]] public const uint GemmInt8Nv_specialize_group_size = 64;
[[SpecializationConstant]] public const uint GemmInt8Nv_specialize_stage_depth = 64;
[[SpecializationConstant]] public const uint GemmInt8Nv_specialize_k_slices = 1;

public struct GemmInt8Shared : IInt8Shared<32> {
  static groupshared uint4 data[GemmInt8_specialize_shared_words];
  public static uint4 read(uint word) { return data[word]; }
  public static void write(uint word, uint4 value) { data[word] = value; }
  public static float fold(bool columns, uint index) { return 0.0; }
  public static void stage_fold(bool columns, uint index, float value) {}
  public static CoopMat<int8_t, MemoryScope.Subgroup, 16, 32, CoopMatMatrixUse.MatrixA> load_a(uint word, uint stride) {
    return CoopMat<int8_t, MemoryScope.Subgroup, 16, 32, CoopMatMatrixUse.MatrixA>.Load<CoopMatMatrixLayout.RowMajor, uint4>(
      data, word, stride
    );
  }
  public static CoopMat<int8_t, MemoryScope.Subgroup, 32, 16, CoopMatMatrixUse.MatrixB> load_b(uint word, uint stride) {
    return CoopMat<int8_t, MemoryScope.Subgroup, 32, 16, CoopMatMatrixUse.MatrixB>.Load<
      CoopMatMatrixLayout.ColumnMajor,
      uint4
    >(data, word, stride);
  }
  public static void store<T : ICoopElement>(
    CoopMat<T, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixAccumulator> value,
    uint word,
    uint stride
  ) {
    value.Store<CoopMatMatrixLayout.RowMajor, uint4>(data, word, stride);
  }
}

public struct GemmInt8NvShared : IInt8Shared<32> {
  static const uint FOLD_SLOTS = GemmInt8Nv_specialize_k_slices > 1
    ? GemmInt8Nv_specialize_k_slices * (GemmInt8Nv_specialize_group_size == 32 ? 4 : 2)
    : GemmInt8Nv_specialize_stage_depth == 128 && GemmInt8Nv_specialize_group_size == 32 ? 8 : 4;
  static groupshared uint4 data[GemmInt8Nv_specialize_shared_words];
  static groupshared float fold_rows[FOLD_SLOTS * INT8_FOLD_ENTRIES];
  static groupshared float fold_cols[FOLD_SLOTS * INT8_FOLD_ENTRIES];
  public static uint4 read(uint word) { return data[word]; }
  public static void write(uint word, uint4 value) { data[word] = value; }
  public static float fold(bool columns, uint index) { return columns ? fold_cols[index] : fold_rows[index]; }
  public static void stage_fold(bool columns, uint index, float value) {
    if (columns) { fold_cols[index] = value; } else { fold_rows[index] = value; }
  }
  public static CoopMat<int8_t, MemoryScope.Subgroup, 16, 32, CoopMatMatrixUse.MatrixA> load_a(uint word, uint stride) {
    return CoopMat<int8_t, MemoryScope.Subgroup, 16, 32, CoopMatMatrixUse.MatrixA>.Load<CoopMatMatrixLayout.RowMajor, uint4>(
      data, word, stride
    );
  }
  public static CoopMat<int8_t, MemoryScope.Subgroup, 32, 16, CoopMatMatrixUse.MatrixB> load_b(uint word, uint stride) {
    return CoopMat<int8_t, MemoryScope.Subgroup, 32, 16, CoopMatMatrixUse.MatrixB>.Load<
      CoopMatMatrixLayout.ColumnMajor,
      uint4
    >(data, word, stride);
  }
  public static void store<T : ICoopElement>(
    CoopMat<T, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixAccumulator> value,
    uint word,
    uint stride
  ) {
    value.Store<CoopMatMatrixLayout.RowMajor, uint4>(data, word, stride);
  }
}

public struct GemmInt8K16Shared : IInt8Shared<16> {
  static const uint STAGES = 2 * (GemmInt8K16_specialize_ROW_BLOCK + 64) * (64 / 16 + 1);
  static groupshared int8_t data[16 * STAGES];
  static groupshared int scratch[4 * (GemmInt8K16_specialize_shared_words - STAGES)];
  public static uint4 read(uint word) {
    if (word < STAGES) {
      uint4 value = 0;
      [unroll]
      for (uint i = 0; i < 16; i++) {
        value[i / 4] |= uint(uint8_t(data[16 * word + i])) << (8 * (i % 4));
      }
      return value;
    }
    let offset = 4 * (word - STAGES);
    return asuint(int4(scratch[offset], scratch[offset + 1], scratch[offset + 2], scratch[offset + 3]));
  }
  public static void write(uint word, uint4 value) {
    [unroll]
    for (uint i = 0; i < 16; i++) { data[16 * word + i] = int8_t(value[i / 4] >> (8 * (i % 4))); }
  }
  public static float fold(bool columns, uint index) { return 0.0; }
  public static void stage_fold(bool columns, uint index, float value) {}
  public static CoopMat<int8_t, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixA> load_a(uint word, uint stride) {
    return CoopMat<int8_t, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixA>.Load<CoopMatMatrixLayout.RowMajor, int8_t>(data, 16 * word, 16 * stride);
  }
  public static CoopMat<int8_t, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixB> load_b(uint word, uint stride) {
    return CoopMat<int8_t, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixB>.Load<CoopMatMatrixLayout.ColumnMajor, int8_t>(data, 16 * word, 16 * stride);
  }
  public static void store<T : ICoopElement>(CoopMat<T, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixAccumulator> value, uint word, uint stride) {
    value.Store<CoopMatMatrixLayout.RowMajor, int>(scratch, 4 * (word - STAGES), 4 * stride);
  }
}

void gemm_int8<let MMA_K : int, S : IInt8Shared<MMA_K>, B : IStorageFloat, D : IStorageFloat, let ELEMENT_FOLD : bool, let FOLD : int, let TRELLIS : bool>(
  Ptr<uint, Access.Read> b,
  Ptr<B, Access.Read> scales,
  Ptr<B, Access.Read> biases,
  Ptr<uint8_t, Access.Read> zero_points,
  Ptr<int8_t, Access.Read> a,
  Ptr<float, Access.Read> a_scales,
  Ptr<int, Access.Read> a_group_sums,
  Ptr<D, Access.ReadWrite> d,
  Ptr<B, Access.Read> bias,
  Ptr<uint, Access.ReadWrite> partials,
  uint k,
  uint n,
  uint m,
  uint d_row_stride,
  uint scale_output_stride,
  uint scale_group_stride,
  uint zero_point_output_stride,
  uint zero_point_group_stride,
  float ab_scale,
  float soft_cap,
  uint2 tile,
  uint tid,
  bool has_scale,
  bool has_bias,
  bool has_soft_cap,
  GemmBPrologueKind b_prologue,
  QuantizationMode quantization_mode,
  bool signed_codes,
  uint group_size,
  uint ROW_BLOCK,
  uint stage_depth,
  uint prefetch,
  uint k_slices,
  uint num_simdgroups,
  uint split_phase,
  uint splits,
  uint split_index,
  GemmBLayout b_layout,
  Ptr<int, Access.Read> rht_factors,
  bool has_rht,
  Ptr<float, Access.Read> row_scales,
  Ptr<float, Access.Read> column_group_sums,
  TrellisCodebook codebook,
  uint row_bytes,
  uint vector_width,
  uint transition_bits,
  uint restart_columns,
) {
  Int8Weights<B, TRELLIS> int8 = {
    gemm_weights<B>(b, scales, biases, zero_points, group_size, scale_output_stride, scale_group_stride,
      zero_point_output_stride, zero_point_group_stride, quantization_mode, signed_codes, b_prologue, k, b_layout),
    { Ptr<uint8_t, Access.Read>(b), row_scales, a_scales, column_group_sums, codebook, vector_width, transition_bits,
      restart_columns, row_bytes, k }
  };
  GemmParams params = { m, n, k, ab_scale, soft_cap, has_scale, has_bias && !has_rht, has_soft_cap, false, 0, d_row_stride, 0, 0 };
  if (ELEMENT_FOLD && k_slices == 4) {
    Int8Gemm<MMA_K, S, B, D, 16, 1, 1, ELEMENT_FOLD, 64, FOLD, 4, 4>.run<TRELLIS>(
      a, a_scales, a_group_sums, int8, d, bias, partials, params, tile, tid, split_phase, splits, split_index,
      rht_factors, has_rht, has_bias
    );
  } else if (ROW_BLOCK == 16 && stage_depth == 128 && prefetch == 4) {
    Int8Gemm<MMA_K, S, B, D, 16, 1, 4, ELEMENT_FOLD, 128, FOLD, 4, 1>.run<TRELLIS>(
      a, a_scales, a_group_sums, int8, d, bias, partials, params, tile, tid, split_phase, splits, split_index,
      rht_factors, has_rht, has_bias
    );
  } else if (ROW_BLOCK == 16 && stage_depth == 128) {
    Int8Gemm<MMA_K, S, B, D, 16, 1, 4, ELEMENT_FOLD, 128, FOLD, 1, 1>.run<TRELLIS>(
      a, a_scales, a_group_sums, int8, d, bias, partials, params, tile, tid, split_phase, splits, split_index,
      rht_factors, has_rht, has_bias
    );
  } else if (ROW_BLOCK == 16) {
    Int8Gemm<MMA_K, S, B, D, 16, 1, 4, ELEMENT_FOLD, 64, 32, 1, 1>.run<TRELLIS>(
      a, a_scales, a_group_sums, int8, d, bias, partials, params, tile, tid, split_phase, splits, split_index,
      rht_factors, has_rht, has_bias
    );
  } else if (ROW_BLOCK == 32 && ELEMENT_FOLD && num_simdgroups == 8 && stage_depth == 128 && prefetch == 4) {
    Int8Gemm<MMA_K, S, B, D, 32, 2, 4, ELEMENT_FOLD, 128, FOLD, 4, 1>.run<TRELLIS>(
      a, a_scales, a_group_sums, int8, d, bias, partials, params, tile, tid, split_phase, splits, split_index,
      rht_factors, has_rht, has_bias
    );
  } else if (ROW_BLOCK == 32 && ELEMENT_FOLD && num_simdgroups == 8 && stage_depth == 128) {
    Int8Gemm<MMA_K, S, B, D, 32, 2, 4, ELEMENT_FOLD, 128, FOLD, 1, 1>.run<TRELLIS>(
      a, a_scales, a_group_sums, int8, d, bias, partials, params, tile, tid, split_phase, splits, split_index,
      rht_factors, has_rht, has_bias
    );
  } else if (ROW_BLOCK == 32 && ELEMENT_FOLD && num_simdgroups == 8) {
    Int8Gemm<MMA_K, S, B, D, 32, 2, 4, ELEMENT_FOLD, 64, 32, 1, 1>.run<TRELLIS>(
      a, a_scales, a_group_sums, int8, d, bias, partials, params, tile, tid, split_phase, splits, split_index,
      rht_factors, has_rht, has_bias
    );
  } else if (ROW_BLOCK == 32) {
    Int8Gemm<MMA_K, S, B, D, 32, 1, 4, ELEMENT_FOLD, 64, 32, 1, 1>.run<TRELLIS>(
      a, a_scales, a_group_sums, int8, d, bias, partials, params, tile, tid, split_phase, splits, split_index,
      rht_factors, has_rht, has_bias
    );
  } else if (ELEMENT_FOLD && stage_depth == 128) {
    Int8Gemm<MMA_K, S, B, D, 64, 4, 2, ELEMENT_FOLD, 128, FOLD, 1, 1>.run<TRELLIS>(
      a, a_scales, a_group_sums, int8, d, bias, partials, params, tile, tid, split_phase, splits, split_index,
      rht_factors, has_rht, has_bias
    );
  } else {
    Int8Gemm<MMA_K, S, B, D, 64, 4, 2, ELEMENT_FOLD, 64, 32, 1, 1>.run<TRELLIS>(
      a, a_scales, a_group_sums, int8, d, bias, partials, params, tile, tid, split_phase, splits, split_index,
      rht_factors, has_rht, has_bias
    );
  }
}

[[Variants("B", "float, bf16")]]
[[Variants("D", "float, bf16")]]
[[Variants("TRELLIS", "false, true")]]
[[Kernel]]
[[RequiredSubgroupSize("32")]]
[[Precondition("new", "TRELLIS || (b_prologue != GemmBPrologueKind::FullPrecision && [32, 64, 128].contains(&group_size))")]]
[[Precondition("new", "(TRELLIS && quantization_mode == QuantizationMode::U8) || quantization_mode == QuantizationMode::U4 || (quantization_mode == QuantizationMode::U8 && b_prologue == GemmBPrologueKind::ScaleSymmetricDequant) || (quantization_mode == QuantizationMode::U2 && b_prologue == GemmBPrologueKind::ScaleBiasDequant && group_size == 128)")]]
[[Precondition("new", "!TRELLIS || (b_prologue == GemmBPrologueKind::FullPrecision && group_size == 128)")]]
[[Precondition("new", "[16, 32, 64].contains(&ROW_BLOCK)")]]
[[Precondition("new", "NUM_SIMDGROUPS == if ROW_BLOCK == 64 { 8 } else { 4 }")]]
[[Precondition("new", "context.device().physical_device.capabilities.contains(VkDeviceCapabilities::INT8_TENSOR_CORES_K32 | VkDeviceCapabilities::SUBGROUP_SIZE_32)")]]
[[Precondition("new", "split_phase < 3 && [1, 2, 4, 8].contains(&splits) && (split_phase == 0) == (splits == 1)")]]
[[Precondition("encode", "k.is_multiple_of(128 * splits)")]]
[[Precondition("encode", "!has_rht || n.is_multiple_of(32)")]]
public func GemmInt8<B: IStorageFloat, D: IStorageFloat, let TRELLIS: bool>(
  Ptr<uint, Access.Read> b,
  [[Optional("!TRELLIS")]] Ptr<B, Access.Read> scales,
  [[Optional("b_prologue == GemmBPrologueKind::ScaleBiasDequant")]] Ptr<B, Access.Read> biases,
  [[Optional("b_prologue == GemmBPrologueKind::ScaleZeroPointDequant")]] Ptr<uint8_t, Access.Read> zero_points,
  Ptr<int8_t, Access.Read> a,
  Ptr<float, Access.Read> a_scales,
  [[Optional("b_prologue == GemmBPrologueKind::ScaleBiasDequant")]] Ptr<int, Access.Read> a_group_sums,
  Ptr<D, Access.ReadWrite> d,
  [[Optional("has_bias")]] Ptr<B, Access.Read> bias,
  [[Optional("split_phase != 0")]] Ptr<uint, Access.ReadWrite> partials,
  [[Optional("has_rht")]] Ptr<int, Access.Read> rht_factors,
  [[Optional("TRELLIS")]] Ptr<float, Access.Read> row_scales,
  [[Optional("TRELLIS")]] Ptr<float, Access.Read> column_group_sums,
  [[Optional("TRELLIS")]] TrellisCodebook codebook,
  [[Optional("TRELLIS")]] uint row_bytes,
  uint k,
  uint n,
  uint m,
  uint d_row_stride,
  [[Optional("!TRELLIS")]] uint scale_output_stride,
  [[Optional("!TRELLIS")]] uint scale_group_stride,
  [[Optional("b_prologue == GemmBPrologueKind::ScaleZeroPointDequant")]] uint zero_point_output_stride,
  [[Optional("b_prologue == GemmBPrologueKind::ScaleZeroPointDequant")]] uint zero_point_group_stride,
  [[Optional("has_scale")]] float ab_scale,
  [[Optional("has_soft_cap")]] float soft_cap,
  [[Groups("n.div_ceil(64)")]] uint column_tile,
  [[Groups("m.div_ceil(ROW_BLOCK)")]] uint row_tile,
  [[Groups("if split_phase == 1 { splits } else { 1 }")]] uint split_index,
  [[Threads("32")]] uint simd_lane,
  [[Threads("NUM_SIMDGROUPS")]] uint simd_group,
  [[Specialize]] bool has_scale,
  [[Specialize]] bool has_bias,
  [[Specialize]] bool has_soft_cap,
  [[Specialize]] GemmBPrologueKind b_prologue,
  [[Specialize]] QuantizationMode quantization_mode,
  [[Specialize]] bool signed_codes,
  [[Specialize]] uint group_size,
  [[Specialize]] uint ROW_BLOCK,
  [[Specialize]] uint shared_words,
  [[Specialize]] uint split_phase,
  [[Specialize]] uint splits,
  [[Specialize]] GemmBLayout b_layout,
  [[Specialize]] uint NUM_SIMDGROUPS,
  [[Specialize]] bool has_rht,
  [[Specialize]] uint vector_width,
  [[Specialize]] uint transition_bits,
  [[Specialize]] uint restart_columns,
) {
  gemm_int8<32, GemmInt8Shared, B, D, false, 64, TRELLIS>(
    b, scales, biases, zero_points, a, a_scales, a_group_sums, d, bias, partials, k, n, m, d_row_stride, scale_output_stride,
    scale_group_stride, zero_point_output_stride, zero_point_group_stride, ab_scale, soft_cap, uint2(column_tile, row_tile),
    simd_group * 32 + simd_lane, has_scale, has_bias, has_soft_cap, b_prologue, quantization_mode, signed_codes, group_size,
    ROW_BLOCK, 64, 1, 1, NUM_SIMDGROUPS, split_phase, splits, split_index, b_layout, rht_factors, has_rht,
    row_scales, column_group_sums, codebook, row_bytes, vector_width, transition_bits, restart_columns
  );
}

[[Variants("B", "float, bf16")]]
[[Variants("D", "float, bf16")]]
[[Variants("TRELLIS", "false, true")]]
[[Kernel]]
[[RequiredSubgroupSize("32")]]
[[Precondition("new", "TRELLIS || (b_prologue != GemmBPrologueKind::FullPrecision && [32, 64, 128].contains(&group_size))")]]
[[Precondition("new", "(TRELLIS && quantization_mode == QuantizationMode::U8) || quantization_mode == QuantizationMode::U4 || (quantization_mode == QuantizationMode::U8 && b_prologue == GemmBPrologueKind::ScaleSymmetricDequant) || (quantization_mode == QuantizationMode::U2 && b_prologue == GemmBPrologueKind::ScaleBiasDequant && group_size == 128)")]]
[[Precondition("new", "!TRELLIS || (b_prologue == GemmBPrologueKind::FullPrecision && group_size == 128)")]]
[[Precondition("new", "[16, 32, 64].contains(&ROW_BLOCK)")]]
[[Precondition("new", "NUM_SIMDGROUPS == if ROW_BLOCK == 64 { 8 } else { 4 }")]]
[[Precondition("new", "context.device().physical_device.capabilities.contains(VkDeviceCapabilities::INT8_TENSOR_CORES_K16 | VkDeviceCapabilities::SUBGROUP_SIZE_32)")]]
[[Precondition("new", "split_phase < 3 && [1, 2, 4, 8].contains(&splits) && (split_phase == 0) == (splits == 1)")]]
[[Precondition("encode", "k.is_multiple_of(128 * splits)")]]
[[Precondition("encode", "!has_rht || n.is_multiple_of(32)")]]
public func GemmInt8K16<B: IStorageFloat, D: IStorageFloat, let TRELLIS: bool>(
  Ptr<uint, Access.Read> b,
  [[Optional("!TRELLIS")]] Ptr<B, Access.Read> scales,
  [[Optional("b_prologue == GemmBPrologueKind::ScaleBiasDequant")]] Ptr<B, Access.Read> biases,
  [[Optional("b_prologue == GemmBPrologueKind::ScaleZeroPointDequant")]] Ptr<uint8_t, Access.Read> zero_points,
  Ptr<int8_t, Access.Read> a,
  Ptr<float, Access.Read> a_scales,
  [[Optional("b_prologue == GemmBPrologueKind::ScaleBiasDequant")]] Ptr<int, Access.Read> a_group_sums,
  Ptr<D, Access.ReadWrite> d,
  [[Optional("has_bias")]] Ptr<B, Access.Read> bias,
  [[Optional("split_phase != 0")]] Ptr<uint, Access.ReadWrite> partials,
  [[Optional("has_rht")]] Ptr<int, Access.Read> rht_factors,
  [[Optional("TRELLIS")]] Ptr<float, Access.Read> row_scales,
  [[Optional("TRELLIS")]] Ptr<float, Access.Read> column_group_sums,
  [[Optional("TRELLIS")]] TrellisCodebook codebook,
  [[Optional("TRELLIS")]] uint row_bytes,
  uint k,
  uint n,
  uint m,
  uint d_row_stride,
  [[Optional("!TRELLIS")]] uint scale_output_stride,
  [[Optional("!TRELLIS")]] uint scale_group_stride,
  [[Optional("b_prologue == GemmBPrologueKind::ScaleZeroPointDequant")]] uint zero_point_output_stride,
  [[Optional("b_prologue == GemmBPrologueKind::ScaleZeroPointDequant")]] uint zero_point_group_stride,
  [[Optional("has_scale")]] float ab_scale,
  [[Optional("has_soft_cap")]] float soft_cap,
  [[Groups("n.div_ceil(64)")]] uint column_tile,
  [[Groups("m.div_ceil(ROW_BLOCK)")]] uint row_tile,
  [[Groups("if split_phase == 1 { splits } else { 1 }")]] uint split_index,
  [[Threads("32")]] uint simd_lane,
  [[Threads("NUM_SIMDGROUPS")]] uint simd_group,
  [[Specialize]] bool has_scale,
  [[Specialize]] bool has_bias,
  [[Specialize]] bool has_soft_cap,
  [[Specialize]] GemmBPrologueKind b_prologue,
  [[Specialize]] QuantizationMode quantization_mode,
  [[Specialize]] bool signed_codes,
  [[Specialize]] uint group_size,
  [[Specialize]] uint ROW_BLOCK,
  [[Specialize]] uint shared_words,
  [[Specialize]] uint split_phase,
  [[Specialize]] uint splits,
  [[Specialize]] GemmBLayout b_layout,
  [[Specialize]] uint NUM_SIMDGROUPS,
  [[Specialize]] bool has_rht,
  [[Specialize]] uint vector_width,
  [[Specialize]] uint transition_bits,
  [[Specialize]] uint restart_columns,
) {
  gemm_int8<16, GemmInt8K16Shared, B, D, false, 64, TRELLIS>(
    b, scales, biases, zero_points, a, a_scales, a_group_sums, d, bias, partials, k, n, m, d_row_stride, scale_output_stride,
    scale_group_stride, zero_point_output_stride, zero_point_group_stride, ab_scale, soft_cap, uint2(column_tile, row_tile),
    simd_group * 32 + simd_lane, has_scale, has_bias, has_soft_cap, b_prologue, quantization_mode, signed_codes, group_size,
    ROW_BLOCK, 64, 1, 1, NUM_SIMDGROUPS, split_phase, splits, split_index, b_layout, rht_factors, has_rht,
    row_scales, column_group_sums, codebook, row_bytes, vector_width, transition_bits, restart_columns
  );
}

[[Variants("B", "float, bf16")]]
[[Variants("D", "float, bf16")]]
[[Variants("TRELLIS", "false, true")]]
[[Kernel]]
[[RequiredSubgroupSize("32")]]
[[Precondition("new", "TRELLIS || (b_prologue != GemmBPrologueKind::FullPrecision && [32, 64, 128].contains(&group_size))")]]
[[Precondition("new", "(TRELLIS && quantization_mode == QuantizationMode::U8) || quantization_mode == QuantizationMode::U4 || (quantization_mode == QuantizationMode::U8 && b_prologue == GemmBPrologueKind::ScaleSymmetricDequant) || (quantization_mode == QuantizationMode::U2 && b_prologue == GemmBPrologueKind::ScaleBiasDequant && group_size == 128)")]]
[[Precondition("new", "!TRELLIS || (b_prologue == GemmBPrologueKind::FullPrecision && group_size == 128)")]]
[[Precondition("new", "[16, 32, 64].contains(&ROW_BLOCK)")]]
[[Precondition("new", "if ROW_BLOCK == 32 { [4, 8].contains(&NUM_SIMDGROUPS) } else { NUM_SIMDGROUPS == if ROW_BLOCK == 64 { 8 } else { 4 } }")]]
[[Precondition("new", "context.device().physical_device.capabilities.contains(VkDeviceCapabilities::INT8_ELEMENT_FOLD | VkDeviceCapabilities::INT8_TENSOR_CORES_K32 | VkDeviceCapabilities::SUBGROUP_SIZE_32)")]]
[[Precondition("new", "stage_depth == 64 || (stage_depth == 128 && (ROW_BLOCK != 32 || NUM_SIMDGROUPS == 8) && (ROW_BLOCK != 64 || quantization_mode == QuantizationMode::U4))")]]
[[Precondition("new", "split_phase < 3 && [1, 2, 4, 8].contains(&splits) && (split_phase == 0) == (splits == 1)")]]
[[Precondition("new", "prefetch == 1 || (prefetch == 4 && (stage_depth == 128 || k_slices > 1) && ROW_BLOCK != 64 && quantization_mode == QuantizationMode::U4)")]]
[[Precondition("new", "k_slices == 1 || (k_slices == 4 && ROW_BLOCK == 16 && NUM_SIMDGROUPS == 4 && stage_depth == 64 && prefetch == 4 && split_phase == 0)")]]
[[Precondition("encode", "k.is_multiple_of(128 * splits * k_slices)")]]
[[Precondition("encode", "!has_rht || n.is_multiple_of(32)")]]
public func GemmInt8Nv<B: IStorageFloat, D: IStorageFloat, let TRELLIS: bool>(
  Ptr<uint, Access.Read> b,
  [[Optional("!TRELLIS")]] Ptr<B, Access.Read> scales,
  [[Optional("b_prologue == GemmBPrologueKind::ScaleBiasDequant")]] Ptr<B, Access.Read> biases,
  [[Optional("b_prologue == GemmBPrologueKind::ScaleZeroPointDequant")]] Ptr<uint8_t, Access.Read> zero_points,
  Ptr<int8_t, Access.Read> a,
  Ptr<float, Access.Read> a_scales,
  [[Optional("b_prologue == GemmBPrologueKind::ScaleBiasDequant")]] Ptr<int, Access.Read> a_group_sums,
  Ptr<D, Access.ReadWrite> d,
  [[Optional("has_bias")]] Ptr<B, Access.Read> bias,
  [[Optional("split_phase != 0")]] Ptr<uint, Access.ReadWrite> partials,
  [[Optional("has_rht")]] Ptr<int, Access.Read> rht_factors,
  [[Optional("TRELLIS")]] Ptr<float, Access.Read> row_scales,
  [[Optional("TRELLIS")]] Ptr<float, Access.Read> column_group_sums,
  [[Optional("TRELLIS")]] TrellisCodebook codebook,
  [[Optional("TRELLIS")]] uint row_bytes,
  uint k,
  uint n,
  uint m,
  uint d_row_stride,
  [[Optional("!TRELLIS")]] uint scale_output_stride,
  [[Optional("!TRELLIS")]] uint scale_group_stride,
  [[Optional("b_prologue == GemmBPrologueKind::ScaleZeroPointDequant")]] uint zero_point_output_stride,
  [[Optional("b_prologue == GemmBPrologueKind::ScaleZeroPointDequant")]] uint zero_point_group_stride,
  [[Optional("has_scale")]] float ab_scale,
  [[Optional("has_soft_cap")]] float soft_cap,
  [[Groups("n.div_ceil(if k_slices > 1 { 32 } else { 64 })")]] uint column_tile,
  [[Groups("m.div_ceil(ROW_BLOCK)")]] uint row_tile,
  [[Groups("if split_phase == 1 { splits } else { 1 }")]] uint split_index,
  [[Threads("32")]] uint simd_lane,
  [[Threads("NUM_SIMDGROUPS")]] uint simd_group,
  [[Specialize]] bool has_scale,
  [[Specialize]] bool has_bias,
  [[Specialize]] bool has_soft_cap,
  [[Specialize]] GemmBPrologueKind b_prologue,
  [[Specialize]] QuantizationMode quantization_mode,
  [[Specialize]] bool signed_codes,
  [[Specialize]] uint group_size,
  [[Specialize]] uint ROW_BLOCK,
  [[Specialize]] uint shared_words,
  [[Specialize]] uint split_phase,
  [[Specialize]] uint splits,
  [[Specialize]] GemmBLayout b_layout,
  [[Specialize]] uint NUM_SIMDGROUPS,
  [[Specialize]] bool has_rht,
  [[Specialize]] uint stage_depth,
  [[Specialize]] uint prefetch,
  [[Specialize]] uint k_slices,
  [[Specialize]] uint vector_width,
  [[Specialize]] uint transition_bits,
  [[Specialize]] uint restart_columns,
) {
  let column_tiles = (n - 1) / (k_slices > 1 ? 32 : 64) + 1;
  let row_tiles = (m - 1) / ROW_BLOCK + 1;
  let linear_tile = column_tile + row_tile * column_tiles;
  let tile = uint2(linear_tile / row_tiles, linear_tile % row_tiles);
  if ((stage_depth == 128 || k_slices > 1) && group_size == 32) {
    gemm_int8<32, GemmInt8NvShared, B, D, true, 32, TRELLIS>(
      b, scales, biases, zero_points, a, a_scales, a_group_sums, d, bias, partials, k, n, m, d_row_stride, scale_output_stride,
      scale_group_stride, zero_point_output_stride, zero_point_group_stride, ab_scale, soft_cap, tile,
      simd_group * 32 + simd_lane, has_scale, has_bias, has_soft_cap, b_prologue, quantization_mode, signed_codes,
      group_size, ROW_BLOCK, stage_depth, prefetch, k_slices, NUM_SIMDGROUPS, split_phase, splits, split_index,
      b_layout, rht_factors, has_rht, row_scales, column_group_sums, codebook, row_bytes, vector_width,
      transition_bits, restart_columns
    );
  } else {
    gemm_int8<32, GemmInt8NvShared, B, D, true, 64, TRELLIS>(
      b, scales, biases, zero_points, a, a_scales, a_group_sums, d, bias, partials, k, n, m, d_row_stride, scale_output_stride,
      scale_group_stride, zero_point_output_stride, zero_point_group_stride, ab_scale, soft_cap, tile,
      simd_group * 32 + simd_lane, has_scale, has_bias, has_soft_cap, b_prologue, quantization_mode, signed_codes,
      group_size, ROW_BLOCK, stage_depth, prefetch, k_slices, NUM_SIMDGROUPS, split_phase, splits, split_index,
      b_layout, rht_factors, has_rht, row_scales, column_group_sums, codebook, row_bytes, vector_width,
      transition_bits, restart_columns
    );
  }
}

[[Kernel]]
[[Precondition("encode", "n.is_multiple_of(32) && k.is_multiple_of(64) && [1, 2, 4].contains(&run_words)")]]
public func GemmPrepareBLayout(
  Ptr<uint, Access.Read> rows,
  Ptr<uint, Access.ReadWrite> tiles,
  uint k,
  uint n,
  uint run_words,
  uint xor_mask,
  [[Groups("k / 64")]] uint tile,
  [[Groups("n / 8")]] uint block,
  [[Threads("32")]] uint thread,
) {
  if (thread >= 8 * run_words) {
    return;
  }
  let row_words = k / 64 * run_words;
  let source = (block * 8 + thread / run_words) * row_words + tile * run_words + thread % run_words;
  let destination = block * (k / 64) * 8 * run_words + tile * 8 * run_words + thread;
  store_aligned<16>(tiles, 4 * destination, load_aligned<uint4, 16>(rows, 4 * source) ^ uint4(xor_mask));
}

[[Kernel]]
[[Precondition("encode", "n.is_multiple_of(64) && k.is_multiple_of(if bits == 2 { 64 } else { 32 }) && [2, 4, 8].contains(&bits)")]]
public func GemmPrepareBLayout64(
  Ptr<uint, Access.Read> rows,
  Ptr<uint, Access.ReadWrite> tiles,
  uint k,
  uint n,
  uint bits,
  uint xor_mask,
  [[Groups("k / (if bits == 2 { 64 } else { 32 })")]] uint tile,
  [[Groups("n / 64")]] uint block,
  [[Threads("64")]] uint lane,
) {
  let k_tiles = k / (bits == 2u ? 64u : 32u);
  let lane_words = bits == 8u ? 8u : 4u;
  let row_words = k_tiles * lane_words;
  let src = (block * 64u + lane) * row_words + tile * lane_words;
  let dst = (block * k_tiles + tile) * 64u * lane_words + lane * lane_words;
  let mask = uint4(xor_mask);
  store_aligned<16>(tiles, dst, load_aligned<uint4, 16>(rows, src) ^ mask);
  if (bits == 8u) {
    store_aligned<16>(tiles, dst + 4u, load_aligned<uint4, 16>(rows, src + 4u) ^ mask);
  }
}

[[Kernel]]
[[Precondition("encode", "quads > 0")]]
public func GemmFlipSignInPlace(
  Ptr<uint, Access.ReadWrite> data,
  uint quads,
  [[Axis("quads", "256")]] uint quad,
) {
  store_aligned<16>(data, 4 * quad, load_aligned<uint4, 16>(data, 4 * quad) ^ uint4(0x80808080u));
}

[[Kernel]]
[[Precondition("encode", "n.is_multiple_of(64) && k.is_multiple_of(16)")]]
public func GemmPrepareFp16BLayout64(
  Ptr<uint, Access.Read> rows,
  Ptr<uint, Access.ReadWrite> tiles,
  uint k,
  uint n,
  [[Groups("k / 16")]] uint tile,
  [[Groups("n / 64")]] uint block,
  [[Threads("64")]] uint lane,
) {
  let k_tiles = k / 16u;
  let row_words = k_tiles * 8u;
  let src = (block * 64u + lane) * row_words + tile * 8u;
  let dst = (block * k_tiles + tile) * 512u + lane * 8u;
  let s0 = load_aligned<uint4, 16>(rows, src);
  let s1 = load_aligned<uint4, 16>(rows, src + 4u);
  store_aligned<16>(tiles, dst, bf16_word_to_f16(s0));
  store_aligned<16>(tiles, dst + 4u, bf16_word_to_f16(s1));
}
