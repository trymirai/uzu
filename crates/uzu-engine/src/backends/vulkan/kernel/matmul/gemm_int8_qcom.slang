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
import matmul.common.qcom_coopmat;

using namespace linalg;

groupshared uint qcom_a_stage[4][256];

void stage_a_block<let BM : int>(
  Ptr<uint8_t, Access.Read> a_bytes,
  uint row_base,
  uint k_block,
  uint k_end,
  uint m,
  uint k,
  uint tid,
  uint threads,
) {
  let total_vecs = uint(BM) * 8u;
  for (uint v = tid; v < total_vecs; v += threads) {
    let r = v >> 3;
    let vec_in_row = v & 7u;
    let sub_idx = vec_in_row >> 1;
    let half_idx = vec_in_row & 1u;
    let m_row = row_base + r;
    let a_off = k_block + vec_in_row * 16u;
    let words = (m_row < m && a_off < k_end)
      ? load_aligned<uint4, 16>(a_bytes, m_row * k + a_off)
      : uint4(0u);
    let dst = r * 8u + half_idx * 4u;
    qcom_a_stage[sub_idx][dst] = words.x;
    qcom_a_stage[sub_idx][dst + 1u] = words.y;
    qcom_a_stage[sub_idx][dst + 2u] = words.z;
    qcom_a_stage[sub_idx][dst + 3u] = words.w;
  }
}

void gemm_int8_qcom_run<B : IStorageFloat, D : IStorageFloat, let TRELLIS : bool, let BM : int>(
  Int8Weights<B, TRELLIS> int8,
  Ptr<uint8_t, Access.Read> a_bytes,
  Ptr<float, Access.Read> a_scales,
  Ptr<int, Access.Read> a_group_sums,
  Ptr<D, Access.ReadWrite> d,
  Ptr<B, Access.Read> output_bias,
  Ptr<uint, Access.ReadWrite> partials,
  Ptr<int, Access.Read> rht_factors,
  GemmParams params,
  uint group_size,
  uint column_tile,
  uint row_tile,
  uint split_index,
  uint split_phase,
  uint splits,
  uint lane,
  uint sg,
  uint subgroups,
  bool has_bias,
  bool has_rht,
  bool scale_bias,
) {
  let col_base = (column_tile * subgroups + sg) * 64u;
  let col = col_base + lane;
  let col_clamped = min(col, params.N - 1u);
  let row_base = row_tile * uint(BM);
  let tid = sg * 64u + lane;
  let threads = subgroups * 64u;
  let my_m_row = row_base + lane;
  let lane_valid_m = lane < uint(BM) && my_m_row < params.M;

  float sums[BM];
  [unroll]
  for (int j = 0; j < BM; j++) {
    sums[j] = 0.0;
  }

  if (split_phase != 2u) {
    let k_per_split = params.K / splits;
    let k_start = split_index * k_per_split;
    let k_end = k_start + k_per_split;
    let scale_stride = params.K / ACTIVATION_QUANTIZATION_TILE;
    let sum_stride = params.K / group_size;

    var trellis_acc = CoopMat<int, MemoryScope.Subgroup, 64, BM, CoopMatMatrixUse.MatrixAccumulator>(0);

    for (uint k_block = k_start; k_block < k_end; k_block += 128u) {
      stage_a_block<BM>(a_bytes, row_base, k_block, k_end, params.M, params.K, tid, threads);
      let my_a_scale = (!TRELLIS && lane_valid_m)
        ? a_scales[my_m_row * scale_stride + (k_block / ACTIVATION_QUANTIZATION_TILE)]
        : 0.0;
      GroupMemoryBarrierWithGroupSync();

      if (col_base < params.N) {
        if (TRELLIS) {
          let block_subs = min(4u, (k_end - k_block) / 32u);
          for (uint sub = 0u; sub < block_subs; sub++) {
            let k_col = k_block + sub * 32u;
            uint4 w_quads[2];
            int8.centered_words(col_clamped, k_col, w_quads);
            Array<uint, 8> w_u32;
            [unroll]
            for (uint i = 0u; i < 4u; i++) {
              w_u32[i] = w_quads[0][i];
              w_u32[4u + i] = w_quads[1][i];
            }
            let mat_a = qcom_construct_coopmat<int8_t, 64, 32, CoopMatMatrixUse.MatrixA, 32>(
              qcom_bitcast_u32x8_to_i8x32(w_u32)
            );
            let mat_b = CoopMat<int8_t, MemoryScope.Subgroup, 32, BM, CoopMatMatrixUse.MatrixB>
              .Load<CoopMatMatrixLayout.ColumnMajor, uint>(qcom_a_stage[sub], 0, 32);
            trellis_acc = coopMatMulAdd<int, false>(mat_a, mat_b, trellis_acc);
          }
        } else {
          let groups_in_block = 128u / group_size;
          let sub_steps = group_size / 32u;
          let base_g = k_block / group_size;
          // Groups inside a 128-element k_block share my_a_scale; accumulate block-locally when groups_in_block > 1
          // to hoist WaveReadLaneAt(my_a_scale) once per block and cut sequential FP32 rounding depth 2x-4x.
          float block_sum[BM];
          [unroll]
          for (int j = 0; j < BM; j++) {
            block_sum[j] = 0.0;
          }
          for (uint g_local = 0u; g_local < groups_in_block; g_local++) {
            let k_group = k_block + g_local * group_size;
            let wg_meta = int8.metadata(col_clamped, base_g + g_local);
            let my_a_sum = (scale_bias && lane_valid_m)
              ? a_group_sums[my_m_row * sum_stride + base_g + g_local]
              : 0;
            // Prefetch up to 32 B of group weights upfront so DRAM latency overlaps across MMA steps.
            uint4 grp_w0 = uint4(0u), grp_w1 = uint4(0u);
            if (int8.quantized.bits == 2u) {
              grp_w0 = load_aligned<uint4, 16>(int8.quantized.codes, int8.quantized.code_byte(col_clamped, k_group));
              grp_w1 = load_aligned<uint4, 16>(int8.quantized.codes, int8.quantized.code_byte(col_clamped, k_group + 64u));
            } else if (int8.quantized.bits == 4u && group_size == 64u) {
              grp_w0 = load_aligned<uint4, 16>(int8.quantized.codes, int8.quantized.code_byte(col_clamped, k_group));
              grp_w1 = load_aligned<uint4, 16>(int8.quantized.codes, int8.quantized.code_byte(col_clamped, k_group + 32u));
            }
            var acc = CoopMat<int, MemoryScope.Subgroup, 64, BM, CoopMatMatrixUse.MatrixAccumulator>(0);
            for (uint sub = 0u; sub < sub_steps; sub++) {
              let sub_in_block = g_local * sub_steps + sub;
              let k_col = k_block + sub_in_block * 32u;
              uint4 raw0 = uint4(0u), raw1 = uint4(0u);
              uint2 raw2 = uint2(0u);
              if (int8.quantized.bits == 2u) {
                raw2 = sub == 0u ? grp_w0.xy : sub == 1u ? grp_w0.zw : sub == 2u ? grp_w1.xy : grp_w1.zw;
              } else if (int8.quantized.bits == 4u && group_size == 64u) {
                raw0 = sub == 0u ? grp_w0 : grp_w1;
              } else {
                load_w_raw(int8.quantized, col_clamped, k_col, raw0, raw1, raw2);
              }
              Array<uint, 8> w_u32;
              unpack_w_raw(raw0, raw1, raw2, int8.quantized.bits, int8.quantized.signed_codes, wg_meta.zero_point, w_u32);
              let mat_a = qcom_construct_coopmat<int8_t, 64, 32, CoopMatMatrixUse.MatrixA, 32>(
                qcom_bitcast_u32x8_to_i8x32(w_u32)
              );
              let mat_b = CoopMat<int8_t, MemoryScope.Subgroup, 32, BM, CoopMatMatrixUse.MatrixB>
                .Load<CoopMatMatrixLayout.ColumnMajor, uint>(qcom_a_stage[sub_in_block], 0, 32);
              acc = coopMatMulAdd<int, false>(mat_a, mat_b, acc);
            }
            let dots = qcom_extract_coopmat<int, 64, BM, CoopMatMatrixUse.MatrixAccumulator, BM>(acc);
            [unroll]
            for (int j = 0; j < BM; j++) {
              let g_sum = scale_bias ? WaveReadLaneAt(my_a_sum, uint(j)) : 0;
              if (groups_in_block > 1u) {
                var term = fma(wg_meta.scale, float(dots[j]), block_sum[j]);
                if (scale_bias) {
                  term = fma(wg_meta.bias, float(g_sum), term);
                }
                block_sum[j] = term;
              } else {
                let a_scale = WaveReadLaneAt(my_a_scale, uint(j));
                sums[j] = int8_fold(sums[j], a_scale, wg_meta, dots[j], scale_bias, g_sum);
              }
            }
          }
          if (groups_in_block > 1u) {
            [unroll]
            for (int j = 0; j < BM; j++) {
              let a_scale = WaveReadLaneAt(my_a_scale, uint(j));
              sums[j] = fma(a_scale, block_sum[j], sums[j]);
            }
          }
        }
      }
      GroupMemoryBarrierWithGroupSync();
    }

    if (TRELLIS && col_base < params.N) {
      let dots = qcom_extract_coopmat<int, 64, BM, CoopMatMatrixUse.MatrixAccumulator, BM>(trellis_acc);
      [unroll]
      for (int j = 0; j < BM; j++) {
        sums[j] = float(dots[j]);
      }
    }
  }

  if (col_base < params.N) {
    let valid_col = col < params.N;
    let col_bias = (has_bias && valid_col) ? output_bias[col].toFloat() : 0.0;
    let rht_factor = (has_rht && valid_col) ? float(rht_factors[col]) : 0.0;

    [unroll]
    for (int j = 0; j < BM; j++) {
      let row = row_base + uint(j);
      if (row < params.M) {
        if (split_phase == 1u) {
          if (valid_col) {
            partials[(split_index * params.M + row) * params.N + col] = asuint(sums[j]);
          }
        } else {
          var total = sums[j];
          if (split_phase == 2u && valid_col) {
            total = asfloat(partials[row * params.N + col]);
            for (uint s = 1u; s < splits; s++) {
              total += asfloat(partials[(s * params.M + row) * params.N + col]);
            }
          }
          var val = 0.0;
          if (valid_col) {
            let projected = int8.output(total, row, col);
            val = D.fromFloat(gemm_output(projected, has_rht ? 0.0 : col_bias, params)).toFloat();
          }
          if (has_rht) {
            var transformed = hadamard_butterflies(val, HADAMARD_TRANSFORM_BLOCK_SIZE)
              / sqrt(float(HADAMARD_TRANSFORM_BLOCK_SIZE)) * rht_factor;
            if (has_bias) {
              transformed = D.fromFloat(transformed).toFloat() + col_bias;
            }
            if (valid_col) {
              d[row * params.d_row_stride + col] = D.fromFloat(transformed);
            }
          } else if (valid_col) {
            d[row * params.d_row_stride + col] = D.fromFloat(val);
          }
        }
      }
    }
  }
}

[[Variants("B", "float, bf16")]]
[[Variants("D", "float, bf16")]]
[[Variants("TRELLIS", "false, true")]]
[[Kernel]]
[[RequiredSubgroupSize("64")]]
[[Precondition("new", "context.device().physical_device.capabilities.contains(VkDeviceCapabilities::QCOM_COOPMAT_INT8)")]]
[[Precondition("new", "TRELLIS || (b_prologue != GemmBPrologueKind::FullPrecision && [32, 64, 128].contains(&group_size))")]]
[[Precondition("new", "(TRELLIS && quantization_mode == QuantizationMode::U8) || quantization_mode == QuantizationMode::U4 || (quantization_mode == QuantizationMode::U8 && b_prologue == GemmBPrologueKind::ScaleSymmetricDequant) || (quantization_mode == QuantizationMode::U2 && b_prologue == GemmBPrologueKind::ScaleBiasDequant && group_size == 128)")]]
[[Precondition("new", "!TRELLIS || (b_prologue == GemmBPrologueKind::FullPrecision && group_size == 128)")]]
[[Precondition("new", "[16, 32].contains(&ROW_BLOCK) && [1, 2, 4].contains(&SUBGROUPS)")]]
[[Precondition("new", "(split_phase == 0 && splits == 1) || ((1..=2).contains(&split_phase) && splits > 1)")]]
[[Precondition("encode", "k.is_multiple_of((if TRELLIS { 32 } else { 128 }) * splits)")]]
[[Precondition("encode", "!has_rht || n.is_multiple_of(32)")]]
public func GemmInt8Qcom<B: IStorageFloat, D: IStorageFloat, let TRELLIS: bool>(
  Ptr<uint, Access.Read> b,
  [[Optional("!TRELLIS")]] Ptr<B, Access.Read> scales,
  [[Optional("b_prologue == GemmBPrologueKind::ScaleBiasDequant")]] Ptr<B, Access.Read> biases,
  [[Optional("b_prologue == GemmBPrologueKind::ScaleZeroPointDequant")]] Ptr<uint8_t, Access.Read> zero_points,
  Ptr<int8_t, Access.Read> a,
  Ptr<float, Access.Read> a_scales,
  [[Optional("b_prologue == GemmBPrologueKind::ScaleBiasDequant")]] Ptr<int, Access.Read> a_group_sums,
  Ptr<D, Access.ReadWrite> d,
  [[Optional("has_bias")]] Ptr<B, Access.Read> bias,
  [[Optional("splits > 1")]] Ptr<uint, Access.ReadWrite> partials,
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
  [[Groups("n.div_ceil(64 * SUBGROUPS)")]] uint column_tile,
  [[Groups("m.div_ceil(ROW_BLOCK)")]] uint row_tile,
  [[Groups("if split_phase == 1 { splits } else { 1 }")]] uint split_index,
  [[Threads("64")]] uint lane,
  [[Threads("SUBGROUPS")]] uint sg,
  [[Specialize]] bool has_scale,
  [[Specialize]] bool has_bias,
  [[Specialize]] bool has_soft_cap,
  [[Specialize]] GemmBPrologueKind b_prologue,
  [[Specialize]] QuantizationMode quantization_mode,
  [[Specialize]] bool signed_codes,
  [[Specialize]] uint group_size,
  [[Specialize]] uint ROW_BLOCK,
  [[Specialize]] uint SUBGROUPS,
  [[Specialize]] uint split_phase,
  [[Specialize]] uint splits,
  [[Specialize]] GemmBLayout b_layout,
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
  GemmParams params = { m, n, k, ab_scale, soft_cap, has_scale, has_bias && !has_rht, has_soft_cap, false, 0,
    d_row_stride, 0, 0 };
  let a_bytes = Ptr<uint8_t, Access.Read>(a);
  if (ROW_BLOCK == 16u) {
    gemm_int8_qcom_run<B, D, TRELLIS, 16>(
      int8, a_bytes, a_scales, a_group_sums, d, bias, partials, rht_factors, params, group_size, column_tile, row_tile,
      split_index, split_phase, splits, lane, sg, SUBGROUPS, has_bias, has_rht, scale_bias
    );
  } else {
    gemm_int8_qcom_run<B, D, TRELLIS, 32>(
      int8, a_bytes, a_scales, a_group_sums, d, bias, partials, rht_factors, params, group_size, column_tile, row_tile,
      split_index, split_phase, splits, lane, sg, SUBGROUPS, has_bias, has_rht, scale_bias
    );
  }
}
