import definitions;
import common.activation;
import common.hadamard;
import common.workgroup_reduction;
import generated.activation_type;
import generated.moe;
import matmul.common.trellis;

static const uint MOE_THREADS = 256;
static const uint MOE_MAX_ROUTED = 1024;
// Each invocation reduces 32 columns of a row at a time: 16 bytes of 4-bit weights.
static const uint MOE_CHUNK = 32;
static const float FP4_VALUES[8] = { 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 };

groupshared float moe_gating[MOE_MAX_ROUTED];
groupshared float moe_scores[MOE_MAX_ROUTED];
groupshared uint moe_ranks[MOE_MAX_ROUTED];
groupshared float moe_rows[64];
// Lavapipe runs a loop body once more with every invocation inactive and does not mask its uniform loads, so the
// entry after a token's last active expert must also name a valid expert.
groupshared uint moe_slot_experts[MOE_THREADS + 1];

float e4m3(uint bits) {
  let exponent = (bits >> 3) & 15;
  let mantissa = bits & 7;
  var value = exponent == 0 ? float(mantissa) / 512.0 : float(8 + mantissa) * exp2(float(int(exponent) - 10));
  if (exponent == 15 && mantissa == 7) {
    value = asfloat(0x7FC00000u);
  }
  return (bits & 128) == 0 ? value : -value;
}

// One expert projection of `rows` x `cols` weights in the layout of `format`.
struct Projection {
  Ptr<uint8_t, Access.Read> weights;
  Ptr<uint8_t, Access.Read> scales;
  Ptr<uint8_t, Access.Read> zero_points;
  Ptr<float, Access.Read> global_scales;
  Ptr<float, Access.Read> codebook;
  uint expert;
  uint rows;
  uint cols;

  // This invocation's share of the dot product of a weight row with x[x_base..x_base + cols].
  float dot<T : IStorageFloat>(Ptr<T, Access.Read> x, uint x_base, uint row, uint lane, uint lanes, MoeExpertFormat format) {
    var sum = 0.0;
    for (uint column = lane * MOE_CHUNK; column < cols; column += lanes * MOE_CHUNK) {
      switch (format) {
      case MoeExpertFormat.MiraiM:
        sum += mirai_m_chunk(x, x_base, row, column);
        break;
      case MoeExpertFormat.MiraiS:
        sum += mirai_s_chunk(x, x_base, row, column);
        break;
      case MoeExpertFormat.Nvfp4:
        sum += nvfp4_chunk(x, x_base, row, column);
        break;
      }
    }
    return format == MoeExpertFormat.MiraiS ? sum * Ptr<float, Access.Read>(scales)[expert * rows + row] : sum;
  }

  uint4 packed_chunk(uint row, uint column) {
    return load_aligned<uint4, 4>(weights, (expert * rows + row) * (cols / 2) + column / 2);
  }

  // Unsigned 4-bit weights with a bf16 scale and a 4-bit zero point per 64 columns, both padded to 4 rows.
  float mirai_m_chunk<T : IStorageFloat>(Ptr<T, Access.Read> x, uint x_base, uint row, uint column) {
    let words = packed_chunk(row, column);
    var weighted = 0.0;
    var total = 0.0;
    [ForceUnroll]
    for (uint i = 0; i < MOE_CHUNK; i++) {
      let value = x[x_base + column + i].toFloat();
      weighted = fma(float((words[i / 8] >> (4 * (i % 8))) & 15), value, weighted);
      total += value;
    }
    let padded_rows = (rows + 3) & ~3u;
    let parameter = expert * ((cols + 63) / 64) * padded_rows + column / 64 * padded_rows + row;
    let scale = Ptr<bf16, Access.Read>(scales)[parameter].toFloat();
    let zero_point = float((uint(zero_points[parameter / 2]) >> (4 * (row % 2))) & 15);
    return scale * fma(-zero_point, total, weighted);
  }

  // Signed e2m1 weights with an e4m3 scale per 16 columns and an f32 scale per expert.
  float nvfp4_chunk<T : IStorageFloat>(Ptr<T, Access.Read> x, uint x_base, uint row, uint column) {
    let words = packed_chunk(row, column);
    var sum = 0.0;
    [ForceUnroll]
    for (uint group = 0; group < 2; group++) {
      var dot = 0.0;
      [ForceUnroll]
      for (uint i = 0; i < 16; i++) {
        let nibble = (words[group * 2 + i / 8] >> (4 * (i % 8))) & 15;
        let weight = (nibble & 8) == 0 ? FP4_VALUES[nibble & 7] : -FP4_VALUES[nibble & 7];
        dot = fma(weight, x[x_base + column + group * 16 + i].toFloat(), dot);
      }
      sum = fma(dot, e4m3(uint(scales[(expert * rows + row) * (cols / 16) + column / 16 + group])), sum);
    }
    return sum * global_scales[expert];
  }

  // Trellis codes, two columns per 16-bit state, at the expert's (byte offset, transition bits) entry.
  float mirai_s_chunk<T : IStorageFloat>(Ptr<T, Access.Read> x, uint x_base, uint row, uint column) {
    let table = Ptr<uint, Access.Read>(zero_points);
    let transition_bits = table[2 * expert + 1];
    let block_bits = 16 + (cols / 2 - 1) * transition_bits;
    let row_base = table[2 * expert] + row * ((block_bits + 7) / 8);
    let scale = codebook[0];
    var sum = 0.0;
    for (uint state_index = 0; state_index < MOE_CHUNK / 2; state_index++) {
      let start = block_bits - 16 - (column / 2 + state_index) * transition_bits;
      let byte = row_base + start / 8;
      var bits = uint(weights[byte]) | (uint(weights[byte + 1]) << 8);
      // Byte-aligned states end in their second byte, which may be the last one of the codes.
      if (start % 8 != 0) {
        bits |= uint(weights[byte + 2]) << 16;
      }
      let levels = biased_weights(final_fold(hash_without_final_fold((bits >> (start % 8)) & 0xFFFF)));
      [ForceUnroll]
      for (uint i = 0; i < 2; i++) {
        let level = float(int((levels >> (8 * i)) & 0xFF) - int(TRELLIS_LEVEL_BIAS));
        let weight = fma(scale, level, codebook[1 + (state_index * 2 + i) % 4]);
        sum = fma(weight, x[x_base + column + state_index * 2 + i].toFloat(), sum);
      }
    }
    return sum;
  }
}

Projection expert_projection(
  uint expert,
  uint num_shared,
  uint rows,
  uint cols,
  Ptr<uint8_t, Access.Read> routed_weights,
  Ptr<uint8_t, Access.Read> routed_scales,
  Ptr<uint8_t, Access.Read> routed_zero_points,
  Ptr<float, Access.Read> routed_global_scales,
  Ptr<uint8_t, Access.Read> shared_weights,
  Ptr<uint8_t, Access.Read> shared_scales,
  Ptr<uint8_t, Access.Read> shared_zero_points,
  Ptr<float, Access.Read> shared_global_scales,
  Ptr<float, Access.Read> codebook,
) {
  let shared = expert < num_shared;
  return {
    shared ? shared_weights : routed_weights,
    shared ? shared_scales : routed_scales,
    shared ? shared_zero_points : routed_zero_points,
    shared ? shared_global_scales : routed_global_scales,
    codebook,
    shared ? expert : expert - num_shared,
    rows,
    cols,
  };
}

[[Kernel]]
func MoeRouterLogits(
  Ptr<bf16, Access.Read> input,
  Ptr<bf16, Access.Read> router_weights,
  [[Optional("has_router_bias")]] Ptr<bf16, Access.Read> router_bias,
  Ptr<float, Access.ReadWrite> logits,
  uint batch,
  uint model_dim,
  uint num_routed,
  [[Groups("num_routed.div_ceil(8)")]] uint expert_group,
  [[Groups("batch")]] uint token,
  [[Threads("256")]] uint tid,
  [[Specialize]] bool has_router_bias,
) {
  let expert = expert_group * 8 + tid / 32;
  let lane = tid % 32;
  var sum = 0.0;
  if (expert < num_routed) {
    for (uint column = lane * 8; column < model_dim; column += 32 * 8) {
      [ForceUnroll]
      for (uint i = 0; i < 8; i++) {
        sum = fma(input[token * model_dim + column + i].toFloat(), router_weights[expert * model_dim + column + i].toFloat(), sum);
      }
    }
  }
  sum = segment_reduce<Sum<float>, MOE_THREADS>(sum, 32);
  if (lane == 0 && expert < num_routed) {
    logits[token * num_routed + expert] = has_router_bias ? sum + router_bias[expert].toFloat() : sum;
  }
}

// Writes each token's active experts (shared first) and their output weights.
[[Kernel]]
func MoeSelectExperts(
  Ptr<bf16, Access.Read> input,
  Ptr<float, Access.Read> logits,
  [[Optional("routing_mode != MoeRoutingMode::Softmax && routing_mode != MoeRoutingMode::Sigmoid")]]
  Ptr<float, Access.Read> expert_bias,
  [[Optional("has_shared_gate")]] Ptr<bf16, Access.Read> gate_weights,
  Ptr<uint, Access.ReadWrite> expert_ids,
  Ptr<float, Access.ReadWrite> expert_scores,
  uint batch,
  uint model_dim,
  uint num_shared,
  uint num_routed,
  uint num_routed_active,
  float weight_scale,
  [[Groups("batch")]] uint token,
  [[Threads("256")]] uint tid,
  [[Specialize]] MoeRoutingMode routing_mode,
  [[Specialize]] bool has_shared_gate,
) {
  let output = token * (num_shared + num_routed_active);
  var shared_score = 1.0;
  if (has_shared_gate) {
    var dot = 0.0;
    for (uint column = tid; column < model_dim; column += MOE_THREADS) {
      dot = fma(input[token * model_dim + column].toFloat(), gate_weights[column].toFloat(), dot);
    }
    shared_score = sigmoid(workgroup_reduce<Sum<float>, MOE_THREADS>(dot));
  }
  for (uint expert = tid; expert < num_shared; expert += MOE_THREADS) {
    expert_ids[output + expert] = expert;
    expert_scores[output + expert] = shared_score;
  }

  for (uint expert = tid; expert < num_routed; expert += MOE_THREADS) {
    let logit = logits[token * num_routed + expert];
    let score = routing_mode == MoeRoutingMode.Softmax ? logit : sigmoid(logit);
    let bias = routing_mode == MoeRoutingMode.Softmax || routing_mode == MoeRoutingMode.Sigmoid ? 0.0 : expert_bias[expert];
    moe_gating[expert] = routing_mode == MoeRoutingMode.SigmoidBiasWeights ? score : score + bias;
    moe_scores[expert] = routing_mode == MoeRoutingMode.SigmoidBiasGating ? score : score + bias;
  }
  GroupMemoryBarrierWithGroupSync();
  // The rank of an expert is the number of experts ahead of it: higher gating first, then the lower index.
  // Every expert stores its rank, and invocation r then finds the expert of rank r: the Adreno 850 driver loses
  // stores to a winners array indexed by rank across the following barrier.
  for (uint expert = tid; expert < num_routed; expert += MOE_THREADS) {
    let gating = moe_gating[expert];
    var rank = 0u;
    for (uint other = 0; other < num_routed; other++) {
      let other_gating = moe_gating[other];
      rank += other_gating > gating || (other_gating == gating && other < expert) ? 1u : 0u;
    }
    moe_ranks[expert] = rank;
  }
  GroupMemoryBarrierWithGroupSync();
  let is_winner_rank = tid < num_routed_active;
  var winner = 0u;
  for (uint expert = 0; is_winner_rank && expert < num_routed; expert++) {
    winner = moe_ranks[expert] == tid ? expert : winner;
  }
  let score = is_winner_rank ? moe_scores[winner] : NEGATIVE_INFINITY;
  let softmax = routing_mode == MoeRoutingMode.Softmax;
  let top_score = workgroup_reduce<Max<float>, MOE_THREADS>(score);
  let weight = is_winner_rank ? (softmax ? exp(score - top_score) : score) : 0.0;
  let denominator = workgroup_reduce<Sum<float>, MOE_THREADS>(weight) + (softmax ? 0.0 : 1e-6);
  if (is_winner_rank) {
    expert_ids[output + num_shared + tid] = num_shared + winner;
    expert_scores[output + num_shared + tid] = weight / denominator * weight_scale;
  }
}

// Multiplies each row by signs, applies the normalized Hadamard transform of the whole row, and rounds to bf16.
[[Variants("T", "float, bf16")]]
[[Kernel]]
[[Precondition("encode", "dimension.is_power_of_two() && dimension <= 2048")]]
func MoeRotate<T : IStorageFloat>(
  Ptr<T, Access.Read> input,
  Ptr<int, Access.Read> signs,
  Ptr<T, Access.ReadWrite> output,
  uint rows,
  uint dimension,
  [[Groups("rows")]] uint row,
  [[Threads("256")]] uint tid,
) {
  typealias S = WorkgroupScratch<float, 2048>;
  for (uint i = tid; i < dimension; i += MOE_THREADS) {
    S.data[i] = input[row * dimension + i].toFloat() * float(signs[i]);
  }
  GroupMemoryBarrierWithGroupSync();
  for (uint stride = 1; stride < dimension; stride <<= 1) {
    for (uint pair = tid; pair < dimension / 2; pair += MOE_THREADS) {
      let low = ((pair & ~(stride - 1)) << 1) | (pair & (stride - 1));
      let a = S.data[low];
      let b = S.data[low | stride];
      S.data[low] = a + b;
      S.data[low | stride] = a - b;
    }
    GroupMemoryBarrierWithGroupSync();
  }
  let normalization = 1.0 / sqrt(float(dimension));
  for (uint i = tid; i < dimension; i += MOE_THREADS) {
    output[row * dimension + i] = T.fromFloat(round_to<bf16>(S.data[i] * normalization));
  }
}

// One workgroup computes 32 hidden values of one active expert of one token from 32 up and 32 gate rows.
[[Kernel]]
func MoeUpGate(
  Ptr<bf16, Access.Read> input,
  Ptr<uint, Access.Read> expert_ids,
  Ptr<uint8_t, Access.Read> routed_weights,
  Ptr<uint8_t, Access.Read> routed_scales,
  [[Optional("format != MoeExpertFormat::Nvfp4")]] Ptr<uint8_t, Access.Read> routed_zero_points,
  [[Optional("format == MoeExpertFormat::Nvfp4")]] Ptr<float, Access.Read> routed_global_scales,
  [[Optional("num_shared > 0")]] Ptr<uint8_t, Access.Read> shared_weights,
  [[Optional("num_shared > 0")]] Ptr<uint8_t, Access.Read> shared_scales,
  [[Optional("num_shared > 0 && format != MoeExpertFormat::Nvfp4")]] Ptr<uint8_t, Access.Read> shared_zero_points,
  [[Optional("num_shared > 0 && format == MoeExpertFormat::Nvfp4")]] Ptr<float, Access.Read> shared_global_scales,
  [[Optional("format == MoeExpertFormat::MiraiM")]] Ptr<int, Access.Read> up_output_signs,
  [[Optional("format != MoeExpertFormat::Nvfp4")]] Ptr<int, Access.Read> down_input_signs,
  [[Optional("format == MoeExpertFormat::MiraiS")]] Ptr<float, Access.Read> codebooks,
  Ptr<float, Access.ReadWrite> hidden,
  uint batch,
  uint model_dim,
  uint hidden_dim,
  uint num_shared,
  uint num_active,
  float alpha,
  float gate_min,
  float gate_max,
  float up_min,
  float up_max,
  float gate_soft_cap,
  float up_soft_cap,
  [[Groups("hidden_dim / 32")]] uint hidden_block,
  [[Groups("num_active")]] uint slot,
  [[Groups("batch")]] uint token,
  [[Threads("256")]] uint tid,
  [[Specialize]] MoeExpertFormat format,
  [[Specialize]] ActivationType act_type,
  [[Specialize]] bool has_gate_soft_cap,
  [[Specialize]] bool has_up_soft_cap,
) {
  // Rows 0..31 are up rows and rows 32..63 the matching gate rows; four invocations share each row.
  let local_row = tid / 4;
  let column = hidden_block * 32 + tid % 32;
  let row = (local_row < 32 ? 0 : hidden_dim) + hidden_block * 32 + local_row % 32;
  let projection = expert_projection(
    expert_ids[token * num_active + slot], num_shared, 2 * hidden_dim, model_dim, routed_weights, routed_scales,
    routed_zero_points, routed_global_scales, shared_weights, shared_scales, shared_zero_points, shared_global_scales,
    codebooks
  );
  let sum = segment_reduce<Sum<float>, MOE_THREADS>(projection.dot(input, token * model_dim, row, tid % 4, 4, format), 4);
  if (tid % 4 == 0) {
    moe_rows[local_row] = sum;
  }
  GroupMemoryBarrierWithGroupSync();
  if (format == MoeExpertFormat.MiraiM) {
    let rotated = hadamard_transform<MOE_THREADS>(tid < 64 ? moe_rows[tid] : 0.0);
    if (tid < 64) {
      moe_rows[tid] = rotated * float(up_output_signs[(tid < 32 ? 0 : hidden_dim) + column]);
    }
    GroupMemoryBarrierWithGroupSync();
  }

  var value = 0.0;
  if (tid < 32) {
    let up = has_up_soft_cap ? apply_soft_cap(clamp(moe_rows[tid], up_min, up_max), up_soft_cap)
                             : clamp(moe_rows[tid], up_min, up_max);
    let gate = clamp(moe_rows[32 + tid], gate_min, gate_max);
    let activated = has_gate_soft_cap ? apply_soft_cap(gate, gate_soft_cap) * sigmoid(alpha * gate)
                                      : activate(gate, act_type, alpha);
    value = format == MoeExpertFormat.MiraiM ? up * activated * float(down_input_signs[column])
                                              : round_to<bf16>(up * activated);
  }
  if (format == MoeExpertFormat.MiraiM) {
    value = hadamard_transform<MOE_THREADS>(value);
  }
  if (tid < 32) {
    hidden[(token * num_active + slot) * hidden_dim + column] = value;
  }
}

// One workgroup computes 32 output channels of one token, summing every active expert's down projection.
[[Kernel]]
func MoeDown(
  Ptr<float, Access.Read> hidden,
  Ptr<uint, Access.Read> expert_ids,
  Ptr<float, Access.Read> expert_scores,
  Ptr<uint8_t, Access.Read> routed_weights,
  Ptr<uint8_t, Access.Read> routed_scales,
  [[Optional("format != MoeExpertFormat::Nvfp4")]] Ptr<uint8_t, Access.Read> routed_zero_points,
  [[Optional("format == MoeExpertFormat::Nvfp4")]] Ptr<float, Access.Read> routed_global_scales,
  [[Optional("num_shared > 0")]] Ptr<uint8_t, Access.Read> shared_weights,
  [[Optional("num_shared > 0")]] Ptr<uint8_t, Access.Read> shared_scales,
  [[Optional("num_shared > 0 && format != MoeExpertFormat::Nvfp4")]] Ptr<uint8_t, Access.Read> shared_zero_points,
  [[Optional("num_shared > 0 && format == MoeExpertFormat::Nvfp4")]] Ptr<float, Access.Read> shared_global_scales,
  [[Optional("format == MoeExpertFormat::MiraiM")]] Ptr<int, Access.Read> down_output_signs,
  [[Optional("format == MoeExpertFormat::MiraiS")]] Ptr<float, Access.Read> codebooks,
  Ptr<bf16, Access.ReadWrite> output,
  uint batch,
  uint model_dim,
  uint hidden_dim,
  uint num_shared,
  uint num_active,
  [[Groups("model_dim / 32")]] uint model_block,
  [[Groups("batch")]] uint token,
  [[Threads("256")]] uint tid,
  [[Specialize]] MoeExpertFormat format,
) {
  let row = model_block * 32 + tid / 8;
  for (uint slot = tid; slot <= MOE_THREADS; slot += MOE_THREADS) {
    moe_slot_experts[slot] = slot < num_active ? expert_ids[token * num_active + slot] : 0;
  }
  GroupMemoryBarrierWithGroupSync();
  var sum = 0.0;
  for (uint slot = 0; slot < num_active; slot++) {
    let active = token * num_active + slot;
    let projection = expert_projection(
      moe_slot_experts[slot], num_shared, model_dim, hidden_dim, routed_weights, routed_scales, routed_zero_points,
      routed_global_scales, shared_weights, shared_scales, shared_zero_points, shared_global_scales, codebooks + 5
    );
    sum = fma(expert_scores[active], projection.dot(hidden, active * hidden_dim, row, tid % 8, 8, format), sum);
  }
  sum = segment_reduce<Sum<float>, MOE_THREADS>(sum, 8);
  if (tid % 8 == 0) {
    moe_rows[tid / 8] = sum;
  }
  GroupMemoryBarrierWithGroupSync();
  var value = tid < 32 ? moe_rows[tid] : 0.0;
  if (format == MoeExpertFormat.MiraiM) {
    value = hadamard_transform<MOE_THREADS>(value);
    value *= tid < 32 ? float(down_output_signs[model_block * 32 + tid]) : 0.0;
  }
  if (tid < 32) {
    output[token * model_dim + model_block * 32 + tid] = bf16.fromFloat(value);
  }
}
