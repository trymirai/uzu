import definitions;
import generated.trellis_tail_biting;
import matmul.common.trellis_tail_biting;
import matmul.common.matmul;
import common.activation_quantization;
import common.hadamard;
import common.workgroup_reduction;
import generated.gemm;
import generated.quantization;
import generated.trellis_open;
import matmul.common.int8_operands;
import matmul.gemv.common.arguments;
import matmul.gemv.common.epilogue;
import matmul.gemv.common.full_precision_b_source;
import matmul.gemv.common.quant_b_source;
import matmul.gemv.common.reduce;
import matmul.gemv.common.tile;

static const uint GEMV_THREADS = 256;
static const uint GEMV_OUTPUTS = 8;
static const uint GEMV_LANES = GEMV_THREADS / GEMV_OUTPUTS;

void gemv_body<A : IStorageFloat, B : IStorageFloat, D : IStorageFloat, W : IGemvWeights>(
  W weights,
  Ptr<A, Access.Read> a,
  Ptr<D, Access.ReadWrite> d,
  Ptr<B, Access.Read> bias,
  Ptr<uint, Access.Read> gather,
  GemmParams params,
  uint tile,
  uint row,
) {
  let invocation = subgroup_invocation();
  let output = invocation / GEMV_LANES;
  let lane = invocation % GEMV_LANES;
  let column = tile * GEMV_OUTPUTS + output;
  let active = column < params.N;
  var partial = 0.0;
  var writes = active;
  if (active) {
    var b_row = column;
    if (params.gathered) {
      let index = gather[row * params.N + column];
      writes = params.gathers(index);
      b_row = params.gathered_row(index);
    }
    partial = weights.accumulate(a + row * params.K, b_row, lane, GEMV_LANES);
  }
  let dot = segment_reduce<Sum<float>, GEMV_THREADS>(partial, GEMV_LANES);
  if (lane == 0 && writes) {
    let bias_value = params.has_bias ? bias[column].toFloat() : 0.0;
    d[row * params.d_row_stride + column] = D.fromFloat(gemm_output(dot, bias_value, params));
  }
}

[[Variants("A", "float, bf16")]]
[[Variants("B", "float, bf16")]]
[[Variants("D", "float, bf16")]]
// The tile shape is compile-time: per-thread arrays sized to cover every shape spill to memory on some compilers.
// (1, 1) is the one-row-per-subgroup body for quantized layouts the lane path cannot read.
[[Variants("INPUT_ROW_TILE", "1, 2, 4, 8")]]
[[Variants("ROWS_PER_LANE", "1, 2, 4")]]
[[Constraint("(ROWS_PER_LANE == 1 && INPUT_ROW_TILE == 1) || (ROWS_PER_LANE == 2 && (INPUT_ROW_TILE == 1 || INPUT_ROW_TILE == 8)) || (ROWS_PER_LANE == 4 && INPUT_ROW_TILE != 8)")]]
// Only bf16 input and output plan the shapes other than (1, 1) and (1, 4).
[[Constraint("(INPUT_ROW_TILE == 1 && ROWS_PER_LANE != 2) || (A == `bf16` && D == `bf16`)")]]
[[Variants("TAIL_BITING", "false, true")]]
[[Constraint("!TAIL_BITING || (A == `bf16` && B == `float` && D == `bf16` && ROWS_PER_LANE == 1)")]]
[[Kernel]]
[[Precondition("new", "b_prologue == GemmBPrologueKind::FullPrecision || (group_size > 0 && (quantization_mode == QuantizationMode::U4 || quantization_mode == QuantizationMode::U8 || (quantization_mode == QuantizationMode::U2 && b_prologue == GemmBPrologueKind::ScaleBiasDequant)))")]]
[[Precondition("new", "ROWS_PER_LANE != 1 || ((TAIL_BITING || b_prologue != GemmBPrologueKind::FullPrecision) && NUM_SIMDGROUPS == 8)")]]
[[Precondition("new", "TAIL_BITING || b_prologue != GemmBPrologueKind::FullPrecision || ([1, 2, 4].contains(&INPUT_ROW_TILE) && ROWS_PER_LANE == 4 && NUM_SIMDGROUPS == 8 && GROUP_LANES == 1)")]]
[[Precondition("new", "ROWS_PER_LANE == 1 || b_prologue == GemmBPrologueKind::FullPrecision || [16, 32, 64, 128].contains(&group_size)")]]
[[Precondition("new", "ROWS_PER_LANE == 1 || b_prologue == GemmBPrologueKind::FullPrecision || [1, 2, 4, 8, 16].contains(&GROUP_LANES)")]]
[[Precondition("new", "ROWS_PER_LANE == 1 || b_prologue == GemmBPrologueKind::FullPrecision || (group_size.is_multiple_of(GROUP_LANES) && (group_size / GROUP_LANES).is_multiple_of(if quantization_mode == QuantizationMode::U2 { 32 } else if quantization_mode == QuantizationMode::U4 { 16 } else { 8 }))")]]
[[Precondition("new", "[2, 4, 8].contains(&NUM_SIMDGROUPS)")]]
[[Precondition("new", "!gathered || INPUT_ROW_TILE == 1")]]
[[Precondition("encode", "ROWS_PER_LANE == 1 || b_prologue == GemmBPrologueKind::FullPrecision || quantization_mode != QuantizationMode::U4 || args.k.is_multiple_of(2)")]]
[[Precondition("encode", "ROWS_PER_LANE == 1 || b_prologue == GemmBPrologueKind::FullPrecision || quantization_mode != QuantizationMode::U2 || args.k.is_multiple_of(4)")]]
[[Precondition("encode", "ROWS_PER_LANE == 1 || !INPUT_ALIGNED || args.k.is_multiple_of(if b_prologue == GemmBPrologueKind::FullPrecision { 128 } else { group_size })")]]
[[Precondition("encode", "ROWS_PER_LANE == 1 || !FULL_TILE || args.n.is_multiple_of(NUM_SIMDGROUPS * ROWS_PER_LANE)")]]
[[Precondition("encode", "b_layout == GemmBLayout::RowMajor || (b_prologue != GemmBPrologueKind::FullPrecision && args.k.is_multiple_of(128))")]]
func Gemv<A: IStorageFloat, B: IStorageFloat, D: IStorageFloat, let INPUT_ROW_TILE: uint, let ROWS_PER_LANE: uint, let TAIL_BITING: bool>(
  Ptr<uint, Access.Read> b,
  [[Optional("b_prologue != GemmBPrologueKind::FullPrecision")]] Ptr<B, Access.Read> scales,
  [[Optional("b_prologue == GemmBPrologueKind::ScaleBiasDequant")]] Ptr<B, Access.Read> biases,
  [[Optional("b_prologue == GemmBPrologueKind::ScaleZeroPointDequant")]] Ptr<uint8_t, Access.Read> zero_points,
  Ptr<A, Access.Read> a,
  Ptr<D, Access.ReadWrite> d,
  [[Optional("has_bias")]] Ptr<B, Access.Read> bias,
  [[Optional("gathered")]] Ptr<uint, Access.Read> gather,
  [[Optional("TAIL_BITING")]] Ptr<half, Access.Read> row_scales,
  [[Optional("TAIL_BITING")]] TailBitingParams tail_params,
  GemmArgs args,
  [[Groups("args.n.div_ceil(NUM_SIMDGROUPS * ROWS_PER_LANE)")]] uint output_tile_idx,
  [[Groups("args.m.div_ceil(INPUT_ROW_TILE)")]] uint input_tile_idx,
  [[Threads("32")]] uint simd_lane,
  [[Threads("NUM_SIMDGROUPS")]] uint simd_group,
  [[Specialize]] bool has_scale,
  [[Specialize]] bool has_bias,
  [[Specialize]] bool has_soft_cap,
  [[Specialize]] bool gathered,
  [[Specialize]] GemmBPrologueKind b_prologue,
  [[Specialize]] QuantizationMode quantization_mode,
  [[Specialize]] bool signed_codes,
  [[Specialize]] uint group_size,
  [[Specialize]] uint coarse_bits,
  [[Specialize]] uint fine_bits,
  [[Specialize]] uint NUM_SIMDGROUPS,
  [[Specialize]] uint GROUP_LANES,
  [[Specialize]] bool INPUT_ALIGNED,
  [[Specialize]] bool FULL_TILE,
  [[Specialize]] GemmBLayout b_layout,
) {
  let quantized = b_prologue != GemmBPrologueKind.FullPrecision;
  let weights = gemm_weights<B>(b, scales, biases, zero_points, group_size, args, quantization_mode, signed_codes,
    b_prologue, b_layout);
  let params = gemm_params(args, has_scale, has_bias, has_soft_cap, gathered);
  if (ROWS_PER_LANE == 1) {
    if (TAIL_BITING) {
      TailBitingWeights tail = { b, row_scales, tail_params, args.k, coarse_bits, fine_bits };
      gemv_body<A, B, D>(tail, a, d, bias, gather, params, output_tile_idx, input_tile_idx);
    } else {
      gemv_body<A, B, D>(weights, a, d, bias, gather, params, output_tile_idx, input_tile_idx);
    }
    return;
  }
  GemvOperands<A, B, D> ops = { b, a, d, bias, gather };
  let Tile = GemvTile(NUM_SIMDGROUPS * ROWS_PER_LANE, GROUP_LANES);
  let tile = OutputTile.make<INPUT_ROW_TILE, ROWS_PER_LANE>(Tile, FULL_TILE, output_tile_idx, input_tile_idx, args.n);
  float result[INPUT_ROW_TILE][ROWS_PER_LANE] = {};
  if (quantized) {
    QuantBSource.accumulate(result, weights, ops, params, Tile, tile, INPUT_ALIGNED, FULL_TILE);
  } else {
    FullPrecisionBSource.accumulate(result, ops, params, tile, INPUT_ALIGNED, FULL_TILE);
  }
  Reduce.run(result);
  Epilogue.store(result, ops, params, tile, FULL_TILE);
}

static const uint GEMV_INT8_SIMDGROUPS = 8;
static const uint GEMV_INT8_RUN = 32;

groupshared float gemv_int8_partials[2 * GEMV_THREADS];

// The value of invocation ^ span: a shuffle within a subgroup, through shared memory across narrower subgroups.
float gemv_int8_exchange(float value, uint span, uint invocation) {
  if (span < WaveGetLaneCount()) {
    return shuffle_xor(value, span);
  }
  gemv_int8_partials[invocation] = value;
  GroupMemoryBarrierWithGroupSync();
  let partner = gemv_int8_partials[invocation ^ span];
  GroupMemoryBarrierWithGroupSync();
  return partner;
}

[[Variants("B", "float, bf16")]]
[[Variants("D", "float, bf16")]]
[[Variants("TRELLIS", "false, true")]]
[[Kernel]]
[[Precondition("new", "TRELLIS || (b_prologue != GemmBPrologueKind::FullPrecision && [32, 64, 128].contains(&group_size))")]]
[[Precondition("new", "(TRELLIS && quantization_mode == QuantizationMode::U8) || quantization_mode == QuantizationMode::U4 || (quantization_mode == QuantizationMode::U8 && b_prologue == GemmBPrologueKind::ScaleSymmetricDequant) || (quantization_mode == QuantizationMode::U2 && b_prologue == GemmBPrologueKind::ScaleBiasDequant && group_size == 128)")]]
[[Precondition("new", "!TRELLIS || (b_prologue == GemmBPrologueKind::FullPrecision && group_size == 128 && !signed_codes)")]]
[[Precondition("new", "[1, 2, 4, 8, 16].contains(&ROWS) && (1..=8).contains(&INPUT_ROWS) && (!gathered || INPUT_ROWS == 1)")]]
[[Precondition("new", "!has_rht || INPUT_ROWS == 1 && ROWS >= 4")]]
[[Precondition("encode", "args.k.is_multiple_of(if TRELLIS { 32 } else { 128 })")]]
[[Precondition("encode", "!has_rht || args.n.is_multiple_of(32)")]]
func GemvInt8<B: IStorageFloat, D: IStorageFloat, let TRELLIS: bool>(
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
  [[Groups("args.m.div_ceil(INPUT_ROWS)")]] uint input_tile,
  [[Groups("args.n.div_ceil(8 * ROWS)")]] uint output_tile,
  [[Threads("256")]] uint tid,
  [[Specialize]] bool has_scale,
  [[Specialize]] bool has_bias,
  [[Specialize]] bool has_soft_cap,
  [[Specialize]] GemmBPrologueKind b_prologue,
  [[Specialize]] QuantizationMode quantization_mode,
  [[Specialize]] bool signed_codes,
  [[Specialize]] uint group_size,
  [[Specialize]] uint ROWS,
  [[Specialize]] uint INPUT_ROWS,
  [[Specialize]] GemmBLayout b_layout,
  [[Specialize]] bool unsigned_dot,
  [[Specialize]] bool gathered,
  [[Specialize]] bool has_rht,
  [[Specialize]] uint vector_width,
  [[Specialize]] uint transition_bits,
  [[Specialize]] uint restart_columns,
) {
  let k = args.k;
  let n = args.n;
  let m = args.m;
  let d_row_stride = args.d_row_stride;
  let invocation = subgroup_invocation();
  let u4 = quantization_mode == QuantizationMode.U4;
  let scale_bias = b_prologue == GemmBPrologueKind.ScaleBiasDequant;
  Int8Weights<B, TRELLIS> int8 = {
    gemm_weights<B>(b, scales, biases, zero_points, group_size, args, quantization_mode, signed_codes, b_prologue,
      b_layout),
    { Ptr<uint8_t, Access.Read>(b), row_scales, a_scales, column_group_sums, codebook, vector_width, transition_bits,
      restart_columns, row_bytes, k }
  };
  let params = gemm_params(args, has_scale, has_bias && !has_rht, has_soft_cap, gathered);
  let split = INPUT_ROWS == 1 || ROWS >= 8;
  let held = split ? (INPUT_ROWS > 1 ? 2u : 1u) : ROWS;
  let parts = held * SIMD_SIZE / ROWS;
  let slot = invocation / parts;
  let part = invocation % parts;
  let first_row = output_tile * GEMV_INT8_SIMDGROUPS * ROWS + slot * held;
  let first_input = input_tile * INPUT_ROWS;
  uint rows[4];
  [ForceUnroll]
  for (uint R = 0; R < 4; R++) {
    let clamped_row = min(first_row + R, n - 1);
    rows[R] = gathered && R < held ? params.gathered_row(gather[first_input * n + clamped_row]) : clamped_row;
  }
  let codes = Ptr<uint8_t, Access.Read>(a);
  float sums[4][GEMV_MAX_INPUT_ROWS];
  [ForceUnroll]
  for (uint R = 0; R < 4; R++) {
    [ForceUnroll]
    for (uint I = 0; I < GEMV_MAX_INPUT_ROWS; I++) {
      sums[R][I] = 0.0;
    }
  }
  for (uint run = part; run < k / GEMV_INT8_RUN; run += parts) {
    let column = run * GEMV_INT8_RUN;
    let group = column / group_size;
    let head = scale_bias && column % group_size == 0;
    WeightGroup metadata[4];
    uint words[4][8];
    uint code_sums[4];
    [ForceUnroll]
    for (uint R = 0; R < 4; R++) {
      if (R < held) {
        metadata[R] = int8.metadata(rows[R], group);
        int8.words(rows[R], column, words[R]);
        code_sums[R] = unsigned_dot ? unsigned_codes(words[R], u4, signed_codes) : 0u;
      }
    }
    [ForceUnroll]
    for (uint I = 0; I < GEMV_MAX_INPUT_ROWS; I++) {
      let input = first_input + I;
      if (I < INPUT_ROWS && (I == 0 || input < m)) {
        uint activation[8];
        gemv_int8_words(codes, input * k + column, GEMV_INT8_RUN, false, activation);
        let scale = int8.activation_scale(a_scales, input, column, k);
        let group_sum = head ? a_group_sums[input * (k / group_size) + group] : 0;
        let activation_sum = unsigned_dot ? int(biased_activations(activation)) - 128 * int(GEMV_INT8_RUN) : 0;
        [ForceUnroll]
        for (uint R = 0; R < 4; R++) {
          if (R < held) {
            var dot = 0;
            if (unsigned_dot) {
              var products = 0u;
              [unroll]
              for (uint word = 0; word < 8; word++) {
                products = udot_u8x4(activation[word], words[R][word], products);
              }
              dot = int(products) - 128 * int(code_sums[R]) - int(metadata[R].zero_point) * activation_sum;
            } else {
              [unroll]
              for (uint word = 0; word < 4; word++) {
                if (u4) {
                  let centered = centered_u4(words[R][word], metadata[R].zero_point, signed_codes);
                  dot += dot_i8x4(activation[2 * word], centered.x) + dot_i8x4(activation[2 * word + 1], centered.y);
                } else {
                  dot += dot_i8x4(activation[word], centered_u8(words[R][word], metadata[R].zero_point, signed_codes))
                    + dot_i8x4(activation[4 + word], centered_u8(words[R][4 + word], metadata[R].zero_point, signed_codes));
                }
              }
            }
            sums[R][I] = int8_fold(sums[R][I], scale, metadata[R], dot, head, group_sum);
          }
        }
      }
    }
  }
  if (!split) {
    // One butterfly reduces every sum: while a lane holds more values than the step's span it keeps half of them and
    // adds the partner's copy of that half, otherwise it adds the partner's values, so lane I * 4 + R ends with the
    // total of sums[R][I]. Bounded by the maxima, not the specialized tile: some compilers miscompile subgroup
    // operations in loops whose trip count is a specialization constant.
    float values[4 * GEMV_MAX_INPUT_ROWS];
    [ForceUnroll]
    for (uint v = 0; v < 4 * GEMV_MAX_INPUT_ROWS; v++) {
      values[v] = v / 4 < INPUT_ROWS && v % 4 < ROWS ? sums[v % 4][v / 4] : 0.0;
    }
    [ForceUnroll]
    for (uint span = SIMD_SIZE / 2; span > 0; span /= 2) {
      let halve = 4 * INPUT_ROWS > span;
      let upper = halve && (part & span) != 0;
      [ForceUnroll]
      for (uint v = 0; v < SIMD_SIZE / 2; v++) {
        if (v < span && v < 4 * INPUT_ROWS) {
          let sent = halve && !upper ? values[v + span] : values[v];
          values[v] = (upper ? values[v + span] : values[v]) + gemv_int8_exchange(sent, span, invocation);
        }
      }
    }
    let value = values[0];
    let input = first_input + part / 4;
    let row = first_row + part % 4;
    if (part / 4 < INPUT_ROWS && part % 4 < ROWS && input < m && row < n) {
      let projected = int8.output(value, input, row);
      let bias_value = has_bias ? bias[row].toFloat() : 0.0;
      d[input * d_row_stride + row] = D.fromFloat(gemm_output(projected, bias_value, params));
    }
    return;
  }
  let row_local = slot * held + part;
  let output_row = first_row + part;
  [ForceUnroll]
  for (uint I = 0; I < GEMV_MAX_INPUT_ROWS; I++) {
    if (I < INPUT_ROWS) {
      let input = first_input + I;
      [ForceUnroll]
      for (uint R = 0; R < 4; R++) {
        if (R < held) {
          gemv_int8_partials[(slot * held + R) * parts + part] = sums[R][I];
        }
      }
      GroupMemoryBarrierWithGroupSync();
      var stored = 0.0;
      if (part < held && output_row < n && (I == 0 || input < m)) {
        var total = 0.0;
        for (uint other = 0; other < parts; other++) {
          total += gemv_int8_partials[row_local * parts + other];
        }
        let weight_row = gathered ? params.gathered_row(gather[input * n + output_row]) : output_row;
        total = int8.output(total, input, weight_row);
        let bias_value = params.has_bias ? bias[output_row].toFloat() : 0.0;
        let output = D.fromFloat(gemm_output(total, bias_value, params));
        if (!has_rht && (!gathered || params.gathers(gather[input * n + output_row]))) {
          d[input * d_row_stride + output_row] = output;
        }
        stored = output.toFloat();
      }
      if (I == 0 && has_rht) {
        GroupMemoryBarrierWithGroupSync();
        if (part < held) {
          gemv_int8_partials[row_local] = stored;
        }
        GroupMemoryBarrierWithGroupSync();
        let rows = GEMV_INT8_SIMDGROUPS * ROWS;
        let column = output_tile * rows + invocation;
        let value = hadamard_transform<GEMV_THREADS>(invocation < rows ? gemv_int8_partials[invocation] : 0.0);
        if (invocation < rows && column < n) {
          var output = value * hadamard_sign(rht_factors, column);
          if (has_bias) {
            output = D.fromFloat(output).toFloat() + bias[column].toFloat();
          }
          d[input * d_row_stride + column] = D.fromFloat(output);
        }
      } else if (I + 1 < INPUT_ROWS) {
        GroupMemoryBarrierWithGroupSync();
      }
    }
  }
}
