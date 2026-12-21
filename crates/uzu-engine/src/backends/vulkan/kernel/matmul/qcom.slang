import definitions;
import common.activation_quantization;
import common.hadamard;
import generated.gemm;
import generated.hadamard_order;
import generated.quantization;
import generated.trellis_open;
import matmul.common.int8_operands;
import matmul.common.matmul;

using namespace linalg;

groupshared float qcom_fp_gemv_partials[4][4][64];
groupshared uint qcom_fp_a_stage[4][512];
groupshared float qcom_gemv_partials[2][4][64];
groupshared uint qcom_a_stage[4][256];

Array<T, N> qcom_bitcast_array<T : ICoopElement, let N : int>(Array<uint, 8> words) {
  return spirv_asm {
    OpExtension "SPV_QCOM_cooperative_matrix_conversion";
    OpCapability CooperativeMatrixKHR;
    OpCapability CooperativeMatrixConversionQCOM;
    result:$$Array<T, N> = OpBitCastArrayQCOM $words;
  };
}

CoopMat<T, MemoryScope.Subgroup, R, C, USE> qcom_construct_coopmat<
  T : ICoopElement,
  let R : int,
  let C : int,
  let USE : CoopMatMatrixUse,
  let N : int
>(Array<T, N> values) {
  return spirv_asm {
    OpExtension "SPV_QCOM_cooperative_matrix_conversion";
    OpCapability CooperativeMatrixKHR;
    OpCapability CooperativeMatrixConversionQCOM;
    result:$$CoopMat<T, MemoryScope.Subgroup, R, C, USE> = OpCompositeConstructCoopMatQCOM $values;
  };
}

Array<T, N> qcom_extract_coopmat<
  T : ICoopElement,
  let R : int,
  let C : int,
  let USE : CoopMatMatrixUse,
  let N : int
>(CoopMat<T, MemoryScope.Subgroup, R, C, USE> mat) {
  return spirv_asm {
    OpExtension "SPV_QCOM_cooperative_matrix_conversion";
    OpCapability CooperativeMatrixKHR;
    OpCapability CooperativeMatrixConversionQCOM;
    result:$$Array<T, N> = OpCompositeExtractCoopMatQCOM $mat;
  };
}

void stage_a_fp16_block<let BM : int>(
  Ptr<bf16, Access.Read> a_bf16,
  uint row_base,
  uint k_block,
  uint k_end,
  uint m,
  uint k,
  uint tid,
  uint threads,
) {
  let a_u32 = Ptr<uint, Access.Read>(a_bf16);
  let a_aligned = (k & 7u) == 0u;
  let a_row_words = k >> 1;
  let total_vecs = uint(BM) * 8u;
  for (uint v = tid; v < total_vecs; v += threads) {
    let r = v >> 3;
    let vec_in_row = v & 7u;
    let sub_idx = vec_in_row >> 1;
    let half_idx = vec_in_row & 1u;
    let m_row = row_base + r;
    let a_off = k_block + vec_in_row * 8u;
    uint4 words = uint4(0u);
    if (m_row < m && a_off < k_end) {
      if (a_aligned && a_off + 8u <= k_end) {
        words = bf16_word_to_f16(load_aligned<uint4, 16>(a_u32, m_row * a_row_words + (a_off >> 1)));
      } else {
        [unroll]
        for (uint p = 0u; p < 4u; p++) {
          let c0 = a_off + p * 2u;
          let c1 = c0 + 1u;
          let h0 = c0 < k_end ? half(a_bf16[m_row * k + c0].toFloat()).storageBits() : 0u;
          let h1 = c1 < k_end ? half(a_bf16[m_row * k + c1].toFloat()).storageBits() : 0u;
          words[p] = (h0 & 0xffffu) | (h1 << 16u);
        }
      }
    }
    let dst = r * 8u + half_idx * 4u;
    qcom_fp_a_stage[sub_idx][dst] = words.x;
    qcom_fp_a_stage[sub_idx][dst + 1u] = words.y;
    qcom_fp_a_stage[sub_idx][dst + 2u] = words.z;
    qcom_fp_a_stage[sub_idx][dst + 3u] = words.w;
  }
}

void gemm_fp16_qcom_run<let BM : int>(
  Ptr<uint, Access.Read> b,
  Ptr<bf16, Access.Read> a_bf16,
  Ptr<bf16, Access.ReadWrite> d,
  Ptr<bf16, Access.Read> output_bias,
  Ptr<uint, Access.ReadWrite> partials,
  GemmParams params,
  GemmBLayout b_layout,
  uint column_tile,
  uint row_tile,
  uint split_index,
  uint split_phase,
  uint splits,
  uint lane,
  uint sg,
  uint subgroups,
) {
  let block_idx = column_tile * subgroups + sg;
  let col_base = block_idx * 64u;
  let col = col_base + lane;
  let row_base = row_tile * uint(BM);
  let tid = sg * 64u + lane;
  let threads = subgroups * 64u;
  let b_bf16 = Ptr<bf16, Access.Read>(b);
  let k_tiles = params.K >> 4;
  let b_aligned = (params.K & 7u) == 0u;
  let b_row_words = params.K >> 1;

  Array<float, BM> vals;
  [unroll]
  for (int j = 0; j < BM; j++) {
    vals[j] = 0.0;
  }

  if (split_phase != 2u) {
    let k_chunks = (params.K + 15u) / 16u;
    let chunks_per_split = (k_chunks + splits - 1u) / splits;
    let k_start = split_index * chunks_per_split * 16u;
    let k_end = min(params.K, k_start + chunks_per_split * 16u);

    var acc = CoopMat<float, MemoryScope.Subgroup, 64, BM, CoopMatMatrixUse.MatrixAccumulator>(0.0);
    for (uint k_block = k_start; k_block < k_end; k_block += 64u) {
      stage_a_fp16_block<BM>(a_bf16, row_base, k_block, k_end, params.M, params.K, tid, threads);
      GroupMemoryBarrierWithGroupSync();

      if (col_base < params.N) {
        let block_subs = min(4u, (k_end - k_block + 15u) / 16u);
        for (uint sub = 0u; sub < block_subs; sub++) {
          let k_sub = k_block + sub * 16u;
          Array<uint, 8> w_u32;
          if (b_layout == GemmBLayout.Tiled64) {
            let tile_base = (block_idx * k_tiles + (k_sub >> 4)) * 512u + lane * 8u;
            let w0 = load_aligned<uint4, 16>(b, tile_base);
            let w1 = load_aligned<uint4, 16>(b, tile_base + 4u);
            w_u32[0] = w0.x;
            w_u32[1] = w0.y;
            w_u32[2] = w0.z;
            w_u32[3] = w0.w;
            w_u32[4] = w1.x;
            w_u32[5] = w1.y;
            w_u32[6] = w1.z;
            w_u32[7] = w1.w;
          } else if (col < params.N && b_aligned && k_sub + 16u <= k_end) {
            let base = col * b_row_words + (k_sub >> 1);
            let w0 = load_aligned<uint4, 16>(b, base);
            let w1 = load_aligned<uint4, 16>(b, base + 4u);
            [unroll]
            for (uint p = 0u; p < 4u; p++) {
              w_u32[p] = bf16_word_to_f16(w0[p]);
              w_u32[4u + p] = bf16_word_to_f16(w1[p]);
            }
          } else {
            // Clamped loads and selects keep this loop branch-free so the Adreno compiler unrolls it; as a loop the
            // indexed words go to scratch memory.
            let row_start = min(col, params.N - 1u) * params.K;
            let end = col < params.N ? k_end : 0u;
            [unroll]
            for (uint p = 0u; p < 8u; p++) {
              let c0 = k_sub + p * 2u;
              let h0 = half(b_bf16[row_start + min(c0, k_end - 1u)].toFloat()).storageBits();
              let h1 = half(b_bf16[row_start + min(c0 + 1u, k_end - 1u)].toFloat()).storageBits();
              w_u32[p] = select(c0 < end, h0 & 0xffffu, 0u) | select(c0 + 1u < end, h1 << 16u, 0u);
            }
          }
          let mat_a = qcom_construct_coopmat<half, 64, 16, CoopMatMatrixUse.MatrixA, 16>(
            qcom_bitcast_array<half, 16>(w_u32)
          );
          CoopMat<half, MemoryScope.Subgroup, 16, BM, CoopMatMatrixUse.MatrixB> mat_b;
          if (BM == 64) {
            Array<uint, 8> a_u32;
            [unroll]
            for (uint i = 0u; i < 8u; i++) {
              a_u32[i] = qcom_fp_a_stage[sub][lane * 8u + i];
            }
            mat_b = qcom_construct_coopmat<half, 16, BM, CoopMatMatrixUse.MatrixB, 16>(
              qcom_bitcast_array<half, 16>(a_u32)
            );
          } else {
            mat_b = CoopMat<half, MemoryScope.Subgroup, 16, BM, CoopMatMatrixUse.MatrixB>
              .Load<CoopMatMatrixLayout.ColumnMajor, uint>(qcom_fp_a_stage[sub], 0, 16);
          }
          acc = coopMatMulAdd<float, false>(mat_a, mat_b, acc);
        }
      }
      GroupMemoryBarrierWithGroupSync();
    }
    if (col_base < params.N) {
      vals = qcom_extract_coopmat<float, 64, BM, CoopMatMatrixUse.MatrixAccumulator, BM>(acc);
    }
  }

  if (col < params.N) {
    let col_bias = params.has_bias ? output_bias[col].toFloat() : 0.0;
    [unroll]
    for (int j = 0; j < BM; j++) {
      let row = row_base + uint(j);
      if (row < params.M) {
        if (split_phase == 1u) {
          partials[(split_index * params.M + row) * params.N + col] = asuint(vals[j]);
        } else {
          var total = vals[j];
          if (split_phase == 2u) {
            total = asfloat(partials[row * params.N + col]);
            for (uint s = 1u; s < splits; s++) {
              total += asfloat(partials[(s * params.M + row) * params.N + col]);
            }
          }
          d[row * params.d_row_stride + col] = bf16.fromFloat(gemm_output(total, col_bias, params));
        }
      }
    }
  }
}

// Wave64 Tiled64-coalesced K-sliced FP16/BF16 GEMV for M=1..4 and gathered readout.
[[Kernel]]
[[RequiredSubgroupSize("64")]]
[[Precondition("new", "context.device().physical_device.capabilities.contains(VkDeviceCapabilities::SUBGROUP_SIZE_64)")]]
[[Precondition("new", "[1, 2, 4].contains(&INPUT_ROWS) && (!gathered || INPUT_ROWS == 1)")]]
[[Precondition("new", "b_layout != GemmBLayout::Tiled")]]
[[Precondition("encode", "args.k.is_multiple_of(16)")]]
public func GemvFp16Qcom(
  Ptr<uint, Access.Read> b,
  Ptr<bf16, Access.Read> a,
  Ptr<bf16, Access.ReadWrite> d,
  [[Optional("has_bias")]] Ptr<bf16, Access.Read> bias,
  [[Optional("gathered")]] Ptr<uint, Access.Read> gather,
  GemmArgs args,
  [[Groups("args.n.div_ceil(64)")]] uint column_tile,
  [[Groups("args.m.div_ceil(INPUT_ROWS)")]] uint row_tile,
  [[Threads("64")]] uint lane,
  [[Threads("4")]] uint sg,
  [[Specialize]] bool has_scale,
  [[Specialize]] bool has_bias,
  [[Specialize]] bool has_soft_cap,
  [[Specialize]] uint INPUT_ROWS,
  [[Specialize]] GemmBLayout b_layout,
  [[Specialize]] bool gathered,
) {
  let params = gemm_params(args, has_scale, has_bias, has_soft_cap, gathered);
  let k = args.k;
  let n = args.n;
  let m = args.m;
  let col = column_tile * 64u + lane;
  let valid_col = col < n;
  let row_base = row_tile * INPUT_ROWS;
  let gather_idx = (gathered && valid_col) ? gather[row_base * n + col] : 0u;
  let active_col = valid_col && (!gathered || params.gathers(gather_idx));
  let weight_row = gathered ? (active_col ? params.gathered_row(gather_idx) : 0u) : min(col, n - 1u);
  let a_u32 = Ptr<uint, Access.Read>(a);
  let k_tiles = k >> 4;
  let row_words = k >> 1;

  float sums[4] = { 0.0, 0.0, 0.0, 0.0 };
  for (uint t = sg; t < k_tiles; t += 4u) {
    uint4 w0, w1;
    if (b_layout == GemmBLayout.Tiled64) {
      let base = ((weight_row >> 6) * k_tiles + t) * 512u + (weight_row & 63u) * 8u;
      w0 = load_aligned<uint4, 16>(b, base);
      w1 = load_aligned<uint4, 16>(b, base + 4u);
    } else {
      let base = weight_row * row_words + t * 8u;
      w0 = load_aligned<uint4, 16>(b, base);
      w1 = load_aligned<uint4, 16>(b, base + 4u);
    }
    float wf0[8];
    float wf1[8];
    if (b_layout == GemmBLayout.Tiled64) {
      [unroll]
      for (uint p = 0u; p < 4u; p++) {
        wf0[2u * p] = half.fromStorageBits(w0[p]).toFloat();
        wf0[2u * p + 1u] = half.fromStorageBits(w0[p] >> 16u).toFloat();
        wf1[2u * p] = half.fromStorageBits(w1[p]).toFloat();
        wf1[2u * p + 1u] = half.fromStorageBits(w1[p] >> 16u).toFloat();
      }
    } else {
      [unroll]
      for (uint p = 0u; p < 4u; p++) {
        wf0[2u * p] = asfloat(w0[p] << 16u);
        wf0[2u * p + 1u] = asfloat(w0[p] & 0xffff0000u);
        wf1[2u * p] = asfloat(w1[p] << 16u);
        wf1[2u * p + 1u] = asfloat(w1[p] & 0xffff0000u);
      }
    }
    [ForceUnroll]
    for (uint I = 0u; I < 4u; I++) {
      let row = row_base + I;
      if (I < INPUT_ROWS && (I == 0u || row < m)) {
        let a_base = row * row_words + t * 8u;
        let a0 = load_aligned<uint4, 16>(a_u32, a_base);
        let a1 = load_aligned<uint4, 16>(a_u32, a_base + 4u);
        var dot = sums[I];
        [unroll]
        for (uint p = 0u; p < 4u; p++) {
          dot = fma(asfloat(a0[p] << 16u), wf0[2u * p], dot);
          dot = fma(asfloat(a0[p] & 0xffff0000u), wf0[2u * p + 1u], dot);
          dot = fma(asfloat(a1[p] << 16u), wf1[2u * p], dot);
          dot = fma(asfloat(a1[p] & 0xffff0000u), wf1[2u * p + 1u], dot);
        }
        sums[I] = dot;
      }
    }
  }

  [ForceUnroll]
  for (uint I = 0u; I < 4u; I++) {
    if (I < INPUT_ROWS) {
      qcom_fp_gemv_partials[I][sg][lane] = sums[I];
    }
  }
  GroupMemoryBarrierWithGroupSync();

  if (sg == 0u && active_col) {
    let col_bias = has_bias ? bias[col].toFloat() : 0.0;
    [ForceUnroll]
    for (uint I = 0u; I < 4u; I++) {
      let row = row_base + I;
      if (I < INPUT_ROWS && (I == 0u || row < m)) {
        let total = qcom_fp_gemv_partials[I][0][lane] + qcom_fp_gemv_partials[I][1][lane]
          + qcom_fp_gemv_partials[I][2][lane] + qcom_fp_gemv_partials[I][3][lane];
        d[row * args.d_row_stride + col] = bf16.fromFloat(gemm_output(total, col_bias, params));
      }
    }
  }
}

// Native Adreno MALU FP16->FP32 cooperative matrix GEMM with load-time Tiled64 FP16 weights.
[[Kernel]]
[[RequiredSubgroupSize("64")]]
[[Precondition("new", "context.device().physical_device.capabilities.contains(VkDeviceCapabilities::QCOM_COOPMAT_FP)")]]
[[Precondition("new", "[16, 32, 64].contains(&ROW_BLOCK) && [1, 2, 4].contains(&SUBGROUPS)")]]
[[Precondition("new", "b_layout != GemmBLayout::Tiled")]]
[[Precondition("new", "(split_phase == 0 && splits == 1) || ((1..=2).contains(&split_phase) && splits > 1)")]]
[[Precondition("encode", "b_layout == GemmBLayout::RowMajor || args.k.is_multiple_of(16)")]]
public func GemmFp16Qcom(
  Ptr<uint, Access.Read> b,
  Ptr<bf16, Access.Read> a,
  Ptr<bf16, Access.ReadWrite> d,
  [[Optional("has_bias")]] Ptr<bf16, Access.Read> bias,
  [[Optional("splits > 1")]] Ptr<uint, Access.ReadWrite> partials,
  GemmArgs args,
  [[Groups("args.n.div_ceil(64 * SUBGROUPS)")]] uint column_tile,
  [[Groups("args.m.div_ceil(ROW_BLOCK)")]] uint row_tile,
  [[Groups("if split_phase == 1 { splits } else { 1 }")]] uint split_index,
  [[Threads("64")]] uint lane,
  [[Threads("SUBGROUPS")]] uint sg,
  [[Specialize]] bool has_scale,
  [[Specialize]] bool has_bias,
  [[Specialize]] bool has_soft_cap,
  [[Specialize]] uint ROW_BLOCK,
  [[Specialize]] uint SUBGROUPS,
  [[Specialize]] uint split_phase,
  [[Specialize]] uint splits,
  [[Specialize]] GemmBLayout b_layout,
) {
  let params = gemm_params(args, has_scale, has_bias, has_soft_cap);
  if (ROW_BLOCK == 16u) {
    gemm_fp16_qcom_run<16>(
      b, a, d, bias, partials, params, b_layout, column_tile, row_tile, split_index, split_phase, splits, lane, sg,
      SUBGROUPS
    );
  } else if (ROW_BLOCK == 32u) {
    gemm_fp16_qcom_run<32>(
      b, a, d, bias, partials, params, b_layout, column_tile, row_tile, split_index, split_phase, splits, lane, sg,
      SUBGROUPS
    );
  } else {
    gemm_fp16_qcom_run<64>(
      b, a, d, bias, partials, params, b_layout, column_tile, row_tile, split_index, split_phase, splits, lane, sg,
      SUBGROUPS
    );
  }
}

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
[[Precondition("encode", "args.k.is_multiple_of(if TRELLIS { 32 } else { 128 })")]]
[[Precondition("encode", "!has_rht || args.n.is_multiple_of(32)")]]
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
  [[Optional("has_rht")]] Ptr<uint, Access.Read> rht_factors,
  [[Optional("TRELLIS")]] Ptr<float, Access.Read> row_scales,
  [[Optional("TRELLIS")]] Ptr<float, Access.Read> column_group_sums,
  [[Optional("TRELLIS")]] OpenTrellisCodebook codebook,
  [[Optional("TRELLIS")]] uint row_bytes,
  GemmArgs args,
  [[Groups("args.n.div_ceil(64)")]] uint column_tile,
  [[Groups("args.m.div_ceil(INPUT_ROWS)")]] uint row_tile,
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
  let k = args.k;
  let n = args.n;
  let m = args.m;
  let scale_bias = b_prologue == GemmBPrologueKind.ScaleBiasDequant;
  Int8Weights<B, TRELLIS> int8 = {
    gemm_weights<B>(b, scales, biases, zero_points, group_size, args, quantization_mode, signed_codes, b_prologue,
      b_layout),
    { Ptr<uint8_t, Access.Read>(b), row_scales, a_scales, column_group_sums, codebook, vector_width, transition_bits,
      restart_columns, row_bytes, k }
  };
  let params = gemm_params(args, has_scale, has_bias && !has_rht, has_soft_cap, gathered);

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
      let p0 = int8.quantized.bits == 2u
        ? load_aligned<uint4, 16>(int8.quantized.codes, int8.quantized.code_byte(weight_row, k_group))
        : uint4(0u);
      let p1 = int8.quantized.bits == 2u
        ? load_aligned<uint4, 16>(int8.quantized.codes, int8.quantized.code_byte(weight_row, k_group + 64u))
        : uint4(0u);
      for (uint sub = 0u; sub < sub_steps; sub++) {
        let k_col = k_group + sub * 32u;
        uint4 r0 = uint4(0u), r1 = uint4(0u);
        uint2 r2 = uint2(0u);
        if (int8.quantized.bits == 2u) {
          r2 = sub == 0u ? p0.xy : sub == 1u ? p0.zw : sub == 2u ? p1.xy : p1.zw;
        } else {
          load_w_raw(int8.quantized, weight_row, k_col, r0, r1, r2);
        }
        Array<uint, 8> w_u32;
        unpack_w_raw(r0, r1, r2, int8.quantized.bits, int8.quantized.signed_codes, wg_meta.zero_point, w_u32);
        [ForceUnroll]
        for (uint I = 0u; I < 2u; I++) {
          let row = row_base + I;
          if (I < INPUT_ROWS && (I == 0u || row < m)) {
            dots[I] += dot_int8_32(a_bytes, row * k + k_col, w_u32);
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
    let rht_factor = (has_rht && valid_col) ? hadamard_sign(rht_factors, col) : 0.0;
    [ForceUnroll]
    for (uint I = 0u; I < 2u; I++) {
      let row = row_base + I;
      if (I < INPUT_ROWS && (I == 0u || row < m)) {
        let total = qcom_gemv_partials[I][0][lane] + qcom_gemv_partials[I][1][lane]
          + qcom_gemv_partials[I][2][lane] + qcom_gemv_partials[I][3][lane];
        store_int8_wave_rht(
          int8, d, params, total, col_bias, rht_factor, row, col, weight_row, active_col, valid_col, has_bias, has_rht
        );
      }
    }
  }
}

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
  Ptr<uint, Access.Read> rht_factors,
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
              qcom_bitcast_array<int8_t, 32>(w_u32)
            );
            let mat_b = CoopMat<int8_t, MemoryScope.Subgroup, 32, BM, CoopMatMatrixUse.MatrixB>
              .Load<CoopMatMatrixLayout.ColumnMajor, uint>(qcom_a_stage[sub], 0, 32);
            trellis_acc = coopMatMulAdd<int, false>(mat_a, mat_b, trellis_acc);
          }
        } else {
          let groups_in_block = 128u / group_size;
          let sub_steps = group_size / 32u;
          let base_g = k_block / group_size;
          for (uint g_local = 0u; g_local < groups_in_block; g_local++) {
            let k_group = k_block + g_local * group_size;
            let wg_meta = int8.metadata(col_clamped, base_g + g_local);
            let my_a_sum = (scale_bias && lane_valid_m)
              ? a_group_sums[my_m_row * sum_stride + base_g + g_local]
              : 0;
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
                qcom_bitcast_array<int8_t, 32>(w_u32)
              );
              let mat_b = CoopMat<int8_t, MemoryScope.Subgroup, 32, BM, CoopMatMatrixUse.MatrixB>
                .Load<CoopMatMatrixLayout.ColumnMajor, uint>(qcom_a_stage[sub_in_block], 0, 32);
              acc = coopMatMulAdd<int, false>(mat_a, mat_b, acc);
            }
            let dots = qcom_extract_coopmat<int, 64, BM, CoopMatMatrixUse.MatrixAccumulator, BM>(acc);
            [unroll]
            for (int j = 0; j < BM; j++) {
              let a_scale = WaveReadLaneAt(my_a_scale, uint(j));
              let g_sum = scale_bias ? WaveReadLaneAt(my_a_sum, uint(j)) : 0;
              sums[j] = int8_fold(sums[j], a_scale, wg_meta, dots[j], scale_bias, g_sum);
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
    let rht_factor = (has_rht && valid_col) ? hadamard_sign(rht_factors, col) : 0.0;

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
          store_int8_wave_rht(
            int8, d, params, total, col_bias, rht_factor, row, col, col, valid_col, valid_col, has_bias, has_rht
          );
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
[[Precondition("encode", "args.k.is_multiple_of((if TRELLIS { 32 } else { 128 }) * splits)")]]
[[Precondition("encode", "!has_rht || args.n.is_multiple_of(32)")]]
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
  [[Optional("has_rht")]] Ptr<uint, Access.Read> rht_factors,
  [[Optional("TRELLIS")]] Ptr<float, Access.Read> row_scales,
  [[Optional("TRELLIS")]] Ptr<float, Access.Read> column_group_sums,
  [[Optional("TRELLIS")]] OpenTrellisCodebook codebook,
  [[Optional("TRELLIS")]] uint row_bytes,
  GemmArgs args,
  [[Groups("args.n.div_ceil(64 * SUBGROUPS)")]] uint column_tile,
  [[Groups("args.m.div_ceil(ROW_BLOCK)")]] uint row_tile,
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
    gemm_weights<B>(b, scales, biases, zero_points, group_size, args, quantization_mode, signed_codes, b_prologue,
      b_layout),
    { Ptr<uint8_t, Access.Read>(b), row_scales, a_scales, column_group_sums, codebook, vector_width, transition_bits,
      restart_columns, row_bytes, args.k }
  };
  let params = gemm_params(args, has_scale, has_bias && !has_rht, has_soft_cap);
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
