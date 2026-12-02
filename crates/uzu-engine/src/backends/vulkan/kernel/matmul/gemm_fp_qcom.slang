import definitions;
import generated.gemm;
import generated.gemm_b_layout;
import matmul.common.matmul;
import matmul.common.qcom_coopmat;

using namespace linalg;

groupshared float qcom_fp_gemv_partials[4][4][64];
groupshared uint qcom_fp_a_stage[4][512];

uint bf16_pair_to_f16_pair(uint packed) {
  let lo = half(asfloat(packed << 16u)).storageBits();
  let hi = half(asfloat(packed & 0xffff0000u)).storageBits();
  return (lo & 0xffffu) | (hi << 16u);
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
        let raw = load_aligned<uint4, 16>(a_u32, m_row * a_row_words + (a_off >> 1));
        words = uint4(
          bf16_pair_to_f16_pair(raw.x),
          bf16_pair_to_f16_pair(raw.y),
          bf16_pair_to_f16_pair(raw.z),
          bf16_pair_to_f16_pair(raw.w)
        );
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
              w_u32[p] = bf16_pair_to_f16_pair(w0[p]);
              w_u32[4u + p] = bf16_pair_to_f16_pair(w1[p]);
            }
          } else {
            [unroll]
            for (uint p = 0u; p < 8u; p++) {
              let c0 = k_sub + p * 2u;
              let c1 = c0 + 1u;
              let h0 = (col < params.N && c0 < k_end) ? half(b_bf16[col * params.K + c0].toFloat()).storageBits() : 0u;
              let h1 = (col < params.N && c1 < k_end) ? half(b_bf16[col * params.K + c1].toFloat()).storageBits() : 0u;
              w_u32[p] = (h0 & 0xffffu) | (h1 << 16u);
            }
          }
          let mat_a = qcom_construct_coopmat<half, 64, 16, CoopMatMatrixUse.MatrixA, 16>(
            qcom_bitcast_u32x8_to_f16x16(w_u32)
          );
          CoopMat<half, MemoryScope.Subgroup, 16, BM, CoopMatMatrixUse.MatrixB> mat_b;
          if (BM == 64) {
            Array<uint, 8> a_u32;
            [unroll]
            for (uint i = 0u; i < 8u; i++) {
              a_u32[i] = qcom_fp_a_stage[sub][lane * 8u + i];
            }
            mat_b = qcom_construct_coopmat<half, 16, BM, CoopMatMatrixUse.MatrixB, 16>(
              qcom_bitcast_u32x8_to_f16x16(a_u32)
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
[[Precondition("encode", "k.is_multiple_of(16)")]]
public func GemvFp16Qcom(
  Ptr<uint, Access.Read> b,
  Ptr<bf16, Access.Read> a,
  Ptr<bf16, Access.ReadWrite> d,
  [[Optional("has_bias")]] Ptr<bf16, Access.Read> bias,
  [[Optional("gathered")]] Ptr<uint, Access.Read> gather,
  uint k,
  uint n,
  uint m,
  uint d_row_stride,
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
  [[Specialize]] uint INPUT_ROWS,
  [[Specialize]] GemmBLayout b_layout,
  [[Specialize]] bool gathered,
) {
  GemmParams params = { m, n, k, ab_scale, soft_cap, has_scale, has_bias, has_soft_cap, gathered, 0,
    d_row_stride, gather_first_row, gather_row_count };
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
        d[row * d_row_stride + col] = bf16.fromFloat(gemm_output(total, col_bias, params));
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
[[Precondition("encode", "b_layout == GemmBLayout::RowMajor || k.is_multiple_of(16)")]]
public func GemmFp16Qcom(
  Ptr<uint, Access.Read> b,
  Ptr<bf16, Access.Read> a,
  Ptr<bf16, Access.ReadWrite> d,
  [[Optional("has_bias")]] Ptr<bf16, Access.Read> bias,
  [[Optional("splits > 1")]] Ptr<uint, Access.ReadWrite> partials,
  uint k,
  uint n,
  uint m,
  uint d_row_stride,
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
  [[Specialize]] uint ROW_BLOCK,
  [[Specialize]] uint SUBGROUPS,
  [[Specialize]] uint split_phase,
  [[Specialize]] uint splits,
  [[Specialize]] GemmBLayout b_layout,
) {
  GemmParams params = { m, n, k, ab_scale, soft_cap, has_scale, has_bias, has_soft_cap, false, 0, d_row_stride, 0, 0 };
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
