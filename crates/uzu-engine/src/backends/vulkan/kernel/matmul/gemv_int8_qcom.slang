import definitions;
import common.activation_quantization;
import common.hadamard;
import generated.gemm;
import generated.gemm_b_layout;
import generated.hadamard_order;
import generated.quantization;
import generated.trellis;
import matmul.common.int8_operands;
import matmul.common.matmul;

groupshared float qcom_gemv_partials[2][4][64];

// Wave64 Tiled64-coalesced K-sliced GEMV for M=1..2 and gathered readout (4 wave64s per 64 output channels, 1 barrier).
[[Variants("B", "float, bf16")]]
[[Variants("D", "float, bf16")]]
[[Variants("TRELLIS", "false, true")]]
[[Kernel]]
[[RequiredSubgroupSize("64")]]
[[Precondition("new", "context.device().physical_device.capabilities.contains(VkDeviceCapabilities::SUBGROUP_SIZE_64 | VkDeviceCapabilities::SIGNED_DOT_PRODUCT)")]]
[[Precondition("new", "TRELLIS || (b_prologue != GemmBPrologueKind::FullPrecision && [32, 64, 128].contains(&group_size))")]]
[[Precondition("new", "(TRELLIS && quantization_mode == QuantizationMode::U8) || quantization_mode == QuantizationMode::U4 || (quantization_mode == QuantizationMode::U8 && b_prologue == GemmBPrologueKind::ScaleSymmetricDequant) || (quantization_mode == QuantizationMode::U2 && b_prologue == GemmBPrologueKind::ScaleBiasDequant && group_size == 128)")]]
[[Precondition("new", "!TRELLIS || (b_prologue == GemmBPrologueKind::FullPrecision && group_size == 128)")]]
[[Precondition("new", "(1..=2).contains(&INPUT_ROWS) && (!gathered || (INPUT_ROWS == 1 && !has_rht))")]]
[[Precondition("encode", "k.is_multiple_of(if TRELLIS { 32 } else { 128 })")]]
[[Precondition("encode", "!has_rht || n.is_multiple_of(32)")]]
public func GemvInt8Qcom<B: IStorageFloat, D: IStorageFloat, let TRELLIS: bool>(
  Ptr<uint, Access.Read> b,
  [[Optional("!TRELLIS")]] Ptr<B, Access.Read> scales,
  [[Optional("b_prologue == GemmBPrologueKind::ScaleBiasDequant")]] Ptr<B, Access.Read> biases,
  [[Optional("b_prologue == GemmBPrologueKind::ScaleZeroPointDequant")]] Ptr<uint8_t, Access.Read> zero_points,
  Ptr<int8_t, Access.Read> a,
  Ptr<float, Access.Read> a_scales,
  [[Optional("b_prologue == GemmBPrologueKind::ScaleBiasDequant")]] Ptr<int, Access.Read> a_group_sums,
  Ptr<D, Access.ReadWrite> d,
  [[Optional("has_bias")]] Ptr<B, Access.Read> bias,
  [[Optional("gathered")]] Ptr<uint, Access.Read> gather,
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
  [[Optional("gathered")]] uint gather_first_row,
  [[Optional("gathered")]] uint gather_row_count,
  [[Groups("n.div_ceil(64)")]] uint column_tile,
  [[Groups("m.div_ceil(INPUT_ROWS)")]] uint row_tile,
  [[Threads("64")]] uint lane,
  [[Threads("4")]] uint sg,
  [[Specialize]] bool has_scale,
  [[Specialize]] bool has_bias,
  [[Specialize]] bool has_soft_cap,
  [[Specialize]] GemmBPrologueKind b_prologue,
  [[Specialize]] QuantizationMode quantization_mode,
  [[Specialize]] bool signed_codes,
  [[Specialize]] uint group_size,
  [[Specialize]] uint INPUT_ROWS,
  [[Specialize]] GemmBLayout b_layout,
  [[Specialize]] bool gathered,
  [[Specialize]] bool has_rht,
  [[Specialize]] uint vector_width,
  [[Specialize]] uint transition_bits,
  [[Specialize]] uint restart_columns,
) {
  let scale_bias = b_prologue == GemmBPrologueKind.ScaleBiasDequant;
  Int8Weights<B, TRELLIS> int8 = {
    gemm_weights<B>(b, scales, biases, zero_points, group_size, scale_output_stride, scale_group_stride,
      zero_point_output_stride, zero_point_group_stride, quantization_mode, signed_codes, b_prologue, k, b_layout),
    { Ptr<uint8_t, Access.Read>(b), row_scales, a_scales, column_group_sums, codebook, vector_width, transition_bits,
      restart_columns, row_bytes, k }
  };
  GemmParams params = { m, n, k, ab_scale, soft_cap, has_scale, has_bias && !has_rht, has_soft_cap, gathered, 0,
    d_row_stride, gather_first_row, gather_row_count };

  let col = column_tile * 64u + lane;
  let valid_col = col < n;
  let row_base = row_tile * INPUT_ROWS;
  let gather_idx = (gathered && valid_col) ? gather[row_base * n + col] : 0u;
  let active_col = valid_col && (!gathered || params.gathers(gather_idx));
  let weight_row = gathered ? (active_col ? params.gathered_row(gather_idx) : 0u) : min(col, n - 1u);
  let a_bytes = Ptr<uint8_t, Access.Read>(a);

  float sums[2] = { 0.0, 0.0 };

  if (TRELLIS) {
    int dots[2] = { 0, 0 };
    let num_runs = k / 32u;
    for (uint run = sg; run < num_runs; run += 4u) {
      let k_col = run * 32u;
      uint4 w_quads[2];
      int8.centered_words(weight_row, k_col, w_quads);
      [ForceUnroll]
      for (uint I = 0u; I < 2u; I++) {
        let row = row_base + I;
        if (I < INPUT_ROWS && (I == 0u || row < m)) {
          let a0 = load_aligned<uint4, 16>(a_bytes, row * k + k_col);
          let a1 = load_aligned<uint4, 16>(a_bytes, row * k + k_col + 16u);
          var dot = 0;
          [unroll]
          for (uint c = 0u; c < 4u; c++) {
            dot += dot_i8x4(a0[c], w_quads[0][c]) + dot_i8x4(a1[c], w_quads[1][c]);
          }
          dots[I] += dot;
        }
      }
    }
    [ForceUnroll]
    for (uint I = 0u; I < 2u; I++) {
      sums[I] = float(dots[I]);
    }
  } else {
    let scale_stride = k / ACTIVATION_QUANTIZATION_TILE;
    let sum_stride = k / group_size;
    let num_groups = k / group_size;
    let sub_steps = group_size / 32u;
    for (uint g = sg; g < num_groups; g += 4u) {
      let k_group = g * group_size;
      let scale_group = k_group / ACTIVATION_QUANTIZATION_TILE;
      let wg_meta = int8.metadata(weight_row, g);
      int dots[2] = { 0, 0 };
      if (int8.quantized.bits == 2u) {
        let p0 = load_aligned<uint4, 16>(int8.quantized.codes, int8.quantized.code_byte(weight_row, k_group));
        let p1 = load_aligned<uint4, 16>(int8.quantized.codes, int8.quantized.code_byte(weight_row, k_group + 64u));
        [unroll]
        for (uint sub = 0u; sub < 4u; sub++) {
          let k_col = k_group + sub * 32u;
          Array<uint, 8> w_u32;
          let r2 = sub == 0u ? p0.xy : sub == 1u ? p0.zw : sub == 2u ? p1.xy : p1.zw;
          unpack_w_raw(uint4(0u), uint4(0u), r2, 2u, false, 0u, w_u32);
          [ForceUnroll]
          for (uint I = 0u; I < 2u; I++) {
            let row = row_base + I;
            if (I < INPUT_ROWS && (I == 0u || row < m)) {
              let a0 = load_aligned<uint4, 16>(a_bytes, row * k + k_col);
              let a1 = load_aligned<uint4, 16>(a_bytes, row * k + k_col + 16u);
              var dot = 0;
              [unroll]
              for (uint c = 0u; c < 4u; c++) {
                dot += dot_i8x4(a0[c], w_u32[c]) + dot_i8x4(a1[c], w_u32[4u + c]);
              }
              dots[I] += dot;
            }
          }
        }
      } else {
        for (uint sub = 0u; sub < sub_steps; sub++) {
          let k_col = k_group + sub * 32u;
          uint4 r0, r1;
          uint2 r2;
          load_w_raw(int8.quantized, weight_row, k_col, r0, r1, r2);
          Array<uint, 8> w_u32;
          unpack_w_raw(r0, r1, r2, int8.quantized.bits, int8.quantized.signed_codes, wg_meta.zero_point, w_u32);
          [ForceUnroll]
          for (uint I = 0u; I < 2u; I++) {
            let row = row_base + I;
            if (I < INPUT_ROWS && (I == 0u || row < m)) {
              let a0 = load_aligned<uint4, 16>(a_bytes, row * k + k_col);
              let a1 = load_aligned<uint4, 16>(a_bytes, row * k + k_col + 16u);
              var dot = 0;
              [unroll]
              for (uint c = 0u; c < 4u; c++) {
                dot += dot_i8x4(a0[c], w_u32[c]) + dot_i8x4(a1[c], w_u32[4u + c]);
              }
              dots[I] += dot;
            }
          }
        }
      }
      [ForceUnroll]
      for (uint I = 0u; I < 2u; I++) {
        let row = row_base + I;
        if (I < INPUT_ROWS && (I == 0u || row < m)) {
          let a_scale = a_scales[row * scale_stride + scale_group];
          let g_sum = scale_bias ? a_group_sums[row * sum_stride + g] : 0;
          sums[I] = int8_fold(sums[I], a_scale, wg_meta, dots[I], scale_bias, g_sum);
        }
      }
    }
  }

  [ForceUnroll]
  for (uint I = 0u; I < 2u; I++) {
    if (I < INPUT_ROWS) {
      qcom_gemv_partials[I][sg][lane] = sums[I];
    }
  }
  GroupMemoryBarrierWithGroupSync();

  if (sg == 0u) {
    let col_bias = (has_bias && active_col) ? bias[col].toFloat() : 0.0;
    let rht_factor = (has_rht && valid_col) ? float(rht_factors[col]) : 0.0;
    [ForceUnroll]
    for (uint I = 0u; I < 2u; I++) {
      let row = row_base + I;
      if (I < INPUT_ROWS && (I == 0u || row < m)) {
        let total = qcom_gemv_partials[I][0][lane] + qcom_gemv_partials[I][1][lane]
          + qcom_gemv_partials[I][2][lane] + qcom_gemv_partials[I][3][lane];
        var val = 0.0;
        if (active_col) {
          let projected = int8.output(total, row, weight_row);
          val = D.fromFloat(gemm_output(projected, has_rht ? 0.0 : col_bias, params)).toFloat();
        }
        if (has_rht) {
          var transformed = hadamard_butterflies(val, HADAMARD_TRANSFORM_BLOCK_SIZE)
            / sqrt(float(HADAMARD_TRANSFORM_BLOCK_SIZE)) * rht_factor;
          if (has_bias) {
            transformed = D.fromFloat(transformed).toFloat() + col_bias;
          }
          if (valid_col) {
            d[row * d_row_stride + col] = D.fromFloat(transformed);
          }
        } else if (active_col) {
          d[row * d_row_stride + col] = D.fromFloat(val);
        }
      }
    }
  }
}
