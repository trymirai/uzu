import definitions;
import common.activation;
import common.hadamard;
import common.workgroup_reduction;
import generated.activation_type;
import generated.constants;
import generated.moe;
import matmul.common.trellis_open;

static const uint MOE_THREADS = 256;
static const uint MOE_MAX_ROUTED = 1024;
// Each invocation reduces 32 columns of a row at a time: 16 bytes of 4-bit weights.
static const uint MOE_CHUNK = 32;
static const float FP4_VALUES[8] = { 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 };

groupshared float moe_gating[MOE_MAX_ROUTED];
groupshared float moe_scores[MOE_MAX_ROUTED];
groupshared uint moe_ranks[MOE_MAX_ROUTED];
groupshared float moe_rows[64 * MOE_GROUP_TOKENS];
// The (token, slot) rows of the current work item, as indices into the expert ids, scores and hidden rows.
groupshared uint moe_work_rows[MOE_GROUP_TOKENS];
// Inclusive prefix sums of each invocation's chunk count in MoeGroupExperts.
groupshared uint moe_chunk_ends[MOE_THREADS];
// One tile of x columns per work row, eight chunks of 32 columns at most. Each chunk is padded by a float4 so that the
// chunks a subgroup reads at once fall in different shared-memory banks.
static const uint MOE_TILE_STRIDE = 8 * (MOE_CHUNK / 4 + 1);
groupshared float4 moe_x_tile[MOE_GROUP_TOKENS * MOE_TILE_STRIDE];
// Lavapipe runs a loop body once more with every invocation inactive and does not mask its uniform loads, so the
// entry after a token's last active expert must also name a valid expert.
groupshared uint moe_slot_experts[MOE_THREADS + 1];

// Float atomics are an optional Vulkan feature, so accumulate through a compare-exchange loop on the bits.
void atomic_add(Ptr<uint, Access.ReadWrite> values, uint index, float value) {
  var expected = values[index];
  for (;;) {
    uint original;
    InterlockedCompareExchange(values[index], expected, asuint(asfloat(expected) + value), original);
    if (original == expected) {
      return;
    }
    expected = original;
  }
}

// One output channel per invocation, rounded to bf16. MiraiM channels first undo the rotation of their 32-channel
// block and apply their signs; `channel` must be in bounds for every invocation.
bf16 down_output(float value, Ptr<uint, Access.Read> down_output_signs, uint channel, MoeExpertFormat format) {
  var result = value;
  if (format == MoeExpertFormat.MiraiM) {
    result = hadamard_transform<MOE_THREADS>(result) * hadamard_sign(down_output_signs, channel);
  }
  return bf16.fromFloat(result);
}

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
      let weights = chunk(row, column, format);
      [ForceUnroll]
      for (uint i = 0; i < MOE_CHUNK; i += 4) {
        let values = load_float4_aligned(x, x_base + column + i);
        [ForceUnroll]
        for (uint j = 0; j < 4; j++) {
          sum = fma(weights[i + j], values[j], sum);
        }
      }
    }
    return sum * row_scale(row, format);
  }

  // This invocation's share of the dot products of two weight rows with the x rows `moe_work_rows[token] / x_divisor`
  // of the first `count` work rows; entries from `count` on are left at zero. The workgroup stages the x rows one tile
  // of `lanes` chunks at a time, so x is read from memory once per workgroup, each weight chunk is decoded once for all
  // rows, and each staged value feeds both weight rows.
  void grouped_dot<T : IStorageFloat, let TOKENS : uint>(
    Ptr<T, Access.Read> x,
    uint x_divisor,
    uint count,
    uint2 weight_rows,
    uint lane,
    uint lanes,
    uint tid,
    MoeExpertFormat format,
    out float sums[2][TOKENS],
  ) {
    [ForceUnroll]
    for (uint token = 0; token < TOKENS; token++) {
      sums[0][token] = 0.0;
      sums[1][token] = 0.0;
    }
    let tile_float4s = lanes * MOE_CHUNK / 4;
    for (uint tile = 0; tile < cols; tile += lanes * MOE_CHUNK) {
      let column = min(tile + lane * MOE_CHUNK, cols - MOE_CHUNK);
      float weights[2][MOE_CHUNK] = { chunk(weight_rows[0], column, format), chunk(weight_rows[1], column, format) };
      for (uint index = tid; index < count * tile_float4s; index += MOE_THREADS) {
        // Clamped because lavapipe runs one more iteration unmasked, see moe_slot_experts.
        let token = min(index / tile_float4s, MOE_GROUP_TOKENS - 1);
        let offset = index % tile_float4s;
        moe_x_tile[token * MOE_TILE_STRIDE + offset + offset / 8] =
          load_float4_aligned(x, moe_work_rows[token] / x_divisor * cols + min(tile + 4 * offset, cols - 4));
      }
      GroupMemoryBarrierWithGroupSync();
      if (tile + lane * MOE_CHUNK < cols) {
        // Not force-unrolled: the Adreno 850 compiler fails on the fully unrolled block of both rows and all tokens.
        for (uint token = 0; token < TOKENS; token++) {
          if (token < count) {
            [ForceUnroll]
            for (uint i = 0; i < MOE_CHUNK / 4; i++) {
              let values = moe_x_tile[token * MOE_TILE_STRIDE + lane * (MOE_CHUNK / 4 + 1) + i];
              [ForceUnroll]
              for (uint j = 0; j < 4; j++) {
                sums[0][token] = fma(weights[0][4 * i + j], values[j], sums[0][token]);
                sums[1][token] = fma(weights[1][4 * i + j], values[j], sums[1][token]);
              }
            }
          }
        }
      }
      GroupMemoryBarrierWithGroupSync();
    }
    let scales = float2(row_scale(weight_rows[0], format), row_scale(weight_rows[1], format));
    [ForceUnroll]
    for (uint token = 0; token < TOKENS; token++) {
      sums[0][token] *= scales[0];
      sums[1][token] *= scales[1];
    }
  }

  float[MOE_CHUNK] chunk(uint row, uint column, MoeExpertFormat format) {
    if (format == MoeExpertFormat.MiraiM) {
      return mirai_m_chunk(row, column);
    }
    if (format == MoeExpertFormat.MiraiS) {
      return mirai_s_chunk(row, column);
    }
    return nvfp4_chunk(row, column);
  }

  float row_scale(uint row, MoeExpertFormat format) {
    return format == MoeExpertFormat.MiraiS ? Ptr<float, Access.Read>(scales)[expert * rows + row] : 1.0;
  }

  uint4 packed_chunk(uint row, uint column) {
    return load_aligned<uint4, 4>(weights, (expert * rows + row) * (cols / 2) + column / 2);
  }

  // Unsigned 4-bit weights with a bf16 scale and a 4-bit zero point per 64 columns, both padded to 4 rows.
  float[MOE_CHUNK] mirai_m_chunk(uint row, uint column) {
    let words = packed_chunk(row, column);
    let padded_rows = (rows + 3) & ~3u;
    let parameter = expert * ((cols + 63) / 64) * padded_rows + column / 64 * padded_rows + row;
    let scale = Ptr<bf16, Access.Read>(scales)[parameter].toFloat();
    let zero_point = float((uint(zero_points[parameter / 2]) >> (4 * (row % 2))) & 15);
    float chunk[MOE_CHUNK];
    [ForceUnroll]
    for (uint i = 0; i < MOE_CHUNK; i++) {
      chunk[i] = scale * (float((words[i / 8] >> (4 * (i % 8))) & 15) - zero_point);
    }
    return chunk;
  }

  // Signed e2m1 weights with an e4m3 scale per 16 columns and an f32 scale per expert.
  float[MOE_CHUNK] nvfp4_chunk(uint row, uint column) {
    let words = packed_chunk(row, column);
    float chunk[MOE_CHUNK];
    [ForceUnroll]
    for (uint group = 0; group < 2; group++) {
      let scale = e4m3(uint(scales[(expert * rows + row) * (cols / 16) + column / 16 + group])) * global_scales[expert];
      [ForceUnroll]
      for (uint i = 0; i < 16; i++) {
        let nibble = (words[group * 2 + i / 8] >> (4 * (i % 8))) & 15;
        chunk[group * 16 + i] = ((nibble & 8) == 0 ? FP4_VALUES[nibble & 7] : -FP4_VALUES[nibble & 7]) * scale;
      }
    }
    return chunk;
  }

  // Trellis codes, two columns per 16-bit state, at the expert's (byte offset, transition bits) entry.
  float[MOE_CHUNK] mirai_s_chunk(uint row, uint column) {
    let table = Ptr<uint, Access.Read>(zero_points);
    let transition_bits = table[2 * expert + 1];
    let block_bits = 16 + (cols / 2 - 1) * transition_bits;
    let row_base = table[2 * expert] + row * ((block_bits + 7) / 8);
    let scale = codebook[0];
    float chunk[MOE_CHUNK];
    [ForceUnroll]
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
        let level = float(int((levels >> (8 * i)) & 0xFF) - int(OPEN_TRELLIS_LEVEL_BIAS));
        chunk[state_index * 2 + i] = fma(scale, level, codebook[1 + (state_index * 2 + i) % 4]);
      }
    }
    return chunk;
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

// Lists each expert's (token, slot) rows in `routes` (`batch` entries per expert, shared experts first) and splits each
// list into chunks of at most MOE_GROUP_TOKENS rows, in expert order. A chunk is (expert, first route, row count);
// `chunk_count` receives the number of chunks. One workgroup counts the rows in shared memory.
[[Kernel]]
func MoeGroupExperts(
  Ptr<uint, Access.Read> expert_ids,
  Ptr<uint, Access.ReadWrite> routes,
  Ptr<uint, Access.ReadWrite> chunks,
  Ptr<uint, Access.ReadWrite> chunk_count,
  uint batch,
  uint num_shared,
  uint num_routed,
  uint num_routed_active,
  [[Groups("1")]] uint workgroup,
  [[Threads("256")]] uint tid,
) {
  let num_active = num_shared + num_routed_active;
  for (uint expert = tid; expert < num_routed; expert += MOE_THREADS) {
    moe_ranks[expert] = 0;
  }
  GroupMemoryBarrierWithGroupSync();
  for (uint row = tid; row < batch * num_routed_active; row += MOE_THREADS) {
    InterlockedAdd(moe_ranks[expert_ids[row / num_routed_active * num_active + num_shared + row % num_routed_active] - num_shared], 1u);
  }
  GroupMemoryBarrierWithGroupSync();

  let num_experts = num_shared + num_routed;
  let experts_per_invocation = (num_experts + MOE_THREADS - 1) / MOE_THREADS;
  let first_expert = min(tid * experts_per_invocation, num_experts);
  let end_expert = min(first_expert + experts_per_invocation, num_experts);
  var local_chunks = 0u;
  for (uint expert = first_expert; expert < end_expert; expert++) {
    let rows = expert < num_shared ? batch : moe_ranks[expert - num_shared];
    local_chunks += (rows + MOE_GROUP_TOKENS - 1) / MOE_GROUP_TOKENS;
  }
  // A shared-memory scan rather than workgroup_prefix_sum: its subgroup scan gives wrong prefixes here on the Adreno 850.
  moe_chunk_ends[tid] = local_chunks;
  GroupMemoryBarrierWithGroupSync();
  for (uint stride = 1; stride < MOE_THREADS; stride <<= 1) {
    let partner = tid >= stride ? moe_chunk_ends[tid - stride] : 0;
    GroupMemoryBarrierWithGroupSync();
    moe_chunk_ends[tid] += partner;
    GroupMemoryBarrierWithGroupSync();
  }
  var chunk = moe_chunk_ends[tid] - local_chunks;
  if (tid == MOE_THREADS - 1) {
    chunk_count[0] = moe_chunk_ends[tid];
  }
  for (uint expert = first_expert; expert < end_expert; expert++) {
    let rows = expert < num_shared ? batch : moe_ranks[expert - num_shared];
    for (uint first = 0; first < rows; first += MOE_GROUP_TOKENS) {
      chunks[3 * chunk] = expert;
      chunks[3 * chunk + 1] = expert * batch + first;
      chunks[3 * chunk + 2] = min(MOE_GROUP_TOKENS, rows - first);
      chunk++;
    }
  }
  GroupMemoryBarrierWithGroupSync();

  // The counts become each routed expert's next free route.
  for (uint expert = tid; expert < num_routed; expert += MOE_THREADS) {
    moe_ranks[expert] = 0;
  }
  GroupMemoryBarrierWithGroupSync();
  for (uint row = tid; row < batch * num_active; row += MOE_THREADS) {
    let expert = expert_ids[row];
    uint position = row / num_active;
    if (expert >= num_shared) {
      InterlockedAdd(moe_ranks[expert - num_shared], 1u, position);
    }
    routes[expert * batch + position] = row;
  }
}

// Loads the expert and the (token, slot) rows of grouped work item `work` into moe_work_rows. Returns false past the
// last chunk.
bool load_chunk(
  Ptr<uint, Access.Read> routes,
  Ptr<uint, Access.Read> chunks,
  Ptr<uint, Access.Read> chunk_count,
  uint work,
  uint tid,
  out uint expert,
  out uint count,
) {
  expert = 0;
  count = 0;
  if (work >= chunk_count[0]) {
    return false;
  }
  expert = chunks[3 * work];
  count = chunks[3 * work + 2];
  // Rows past `count` repeat the last one, so that loads for them stay in bounds.
  if (tid < MOE_GROUP_TOKENS) {
    moe_work_rows[tid] = routes[chunks[3 * work + 1] + min(tid, count - 1)];
  }
  GroupMemoryBarrierWithGroupSync();
  return true;
}

// Multiplies each row by signs, applies the normalized Hadamard transform of the whole row, and rounds to bf16.
[[Variants("T", "float, bf16")]]
[[Kernel]]
[[Precondition("encode", "dimension.is_power_of_two() && dimension <= 2048")]]
func MoeRotate<T : IStorageFloat>(
  Ptr<T, Access.Read> input,
  Ptr<uint, Access.Read> signs,
  Ptr<T, Access.ReadWrite> output,
  uint rows,
  uint dimension,
  [[Groups("rows")]] uint row,
  [[Threads("256")]] uint tid,
) {
  typealias S = WorkgroupScratch<float, 2048>;
  for (uint i = tid; i < dimension; i += MOE_THREADS) {
    S.data[i] = input[row * dimension + i].toFloat() * hadamard_sign(signs, i);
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

// Up and gate projections of one expert for the first `count` rows of moe_work_rows, activated into `hidden`.
void up_gate<let TOKENS : uint>(
  uint expert,
  uint count,
  Ptr<bf16, Access.Read> input,
  Ptr<uint8_t, Access.Read> routed_weights,
  Ptr<uint8_t, Access.Read> routed_scales,
  Ptr<uint8_t, Access.Read> routed_zero_points,
  Ptr<float, Access.Read> routed_global_scales,
  Ptr<uint8_t, Access.Read> shared_weights,
  Ptr<uint8_t, Access.Read> shared_scales,
  Ptr<uint8_t, Access.Read> shared_zero_points,
  Ptr<float, Access.Read> shared_global_scales,
  Ptr<uint, Access.Read> up_output_signs,
  Ptr<uint, Access.Read> down_input_signs,
  Ptr<float, Access.Read> codebooks,
  Ptr<float, Access.ReadWrite> hidden,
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
  uint hidden_block,
  uint tid,
  MoeExpertFormat format,
  ActivationType act_type,
  bool has_gate_soft_cap,
  bool has_up_soft_cap,
) {
  let projection = expert_projection(
    expert, num_shared, 2 * hidden_dim, model_dim, routed_weights, routed_scales, routed_zero_points,
    routed_global_scales, shared_weights, shared_scales, shared_zero_points, shared_global_scales, codebooks
  );
  if (TOKENS == 1) {
    // Rows 0..31 of the workgroup are up rows and rows 32..63 the matching gate rows; four invocations share each row.
    let local_row = tid / 4;
    let row = (local_row < 32 ? 0 : hidden_dim) + hidden_block * 32 + local_row % 32;
    let sum = segment_reduce<Sum<float>, MOE_THREADS>(
      projection.dot(input, moe_work_rows[0] / num_active * model_dim, row, tid % 4, 4, format), 4
    );
    if (tid % 4 == 0) {
      moe_rows[local_row] = sum;
    }
  } else {
    // Eight invocations share the up and gate rows of each hidden column.
    let column = tid / 8;
    let row = hidden_block * 32 + column;
    float sums[2][TOKENS];
    projection.grouped_dot(input, num_active, count, uint2(row, hidden_dim + row), tid % 8, 8, tid, format, sums);
    [ForceUnroll]
    for (uint token = 0; token < TOKENS; token++) {
      if (token < count) {
        [ForceUnroll]
        for (uint half = 0; half < 2; half++) {
          let sum = segment_reduce<Sum<float>, MOE_THREADS>(sums[half][token], 8);
          if (tid % 8 == 0) {
            moe_rows[token * 64 + half * 32 + column] = sum;
          }
        }
      }
    }
  }
  GroupMemoryBarrierWithGroupSync();
  if (format == MoeExpertFormat.MiraiM) {
    // Four work rows of 64 projections per pass.
    for (uint first = 0; first < count * 64; first += MOE_THREADS) {
      let index = first + tid;
      let valid = index < count * 64;
      let rotated = hadamard_transform<MOE_THREADS>(valid ? moe_rows[min(index, count * 64 - 1)] : 0.0);
      if (valid) {
        moe_rows[index] = rotated * hadamard_sign(up_output_signs, (index % 64 < 32 ? 0 : hidden_dim) + hidden_block * 32 + index % 32);
      }
    }
    GroupMemoryBarrierWithGroupSync();
  }

  // Eight work rows of 32 hidden values per pass.
  for (uint first = 0; first < count * 32; first += MOE_THREADS) {
    let index = first + tid;
    let valid = index < count * 32;
    let token = min(index / 32, count - 1);
    let column = hidden_block * 32 + index % 32;
    var value = 0.0;
    if (valid) {
      let up_row = clamp(moe_rows[token * 64 + index % 32], up_min, up_max);
      let up = has_up_soft_cap ? apply_soft_cap(up_row, up_soft_cap) : up_row;
      let gate = clamp(moe_rows[token * 64 + 32 + index % 32], gate_min, gate_max);
      let activated = has_gate_soft_cap ? apply_soft_cap(gate, gate_soft_cap) * sigmoid(alpha * gate)
                                        : activate(gate, act_type, alpha);
      value = format == MoeExpertFormat.MiraiM ? up * activated * hadamard_sign(down_input_signs, column)
                                                : round_to<bf16>(up * activated);
    }
    if (format == MoeExpertFormat.MiraiM) {
      value = hadamard_transform<MOE_THREADS>(value);
    }
    if (valid) {
      hidden[moe_work_rows[token] * hidden_dim + column] = value;
    }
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
  [[Optional("format == MoeExpertFormat::MiraiM")]] Ptr<uint, Access.Read> up_output_signs,
  [[Optional("format != MoeExpertFormat::Nvfp4")]] Ptr<uint, Access.Read> down_input_signs,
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
  let work_row = token * num_active + slot;
  if (tid == 0) {
    moe_work_rows[0] = work_row;
  }
  GroupMemoryBarrierWithGroupSync();
  up_gate<1>(
    expert_ids[work_row], 1, input, routed_weights, routed_scales, routed_zero_points, routed_global_scales,
    shared_weights, shared_scales, shared_zero_points, shared_global_scales, up_output_signs, down_input_signs,
    codebooks, hidden, model_dim, hidden_dim, num_shared, num_active, alpha, gate_min, gate_max, up_min, up_max,
    gate_soft_cap, up_soft_cap, hidden_block, tid, format, act_type, has_gate_soft_cap, has_up_soft_cap
  );
}

// One workgroup computes 32 hidden values of one expert for one chunk of up to MOE_GROUP_TOKENS routed rows.
[[Kernel]]
func MoeUpGateGrouped(
  Ptr<bf16, Access.Read> input,
  Ptr<uint, Access.Read> routes,
  Ptr<uint, Access.Read> chunks,
  Ptr<uint, Access.Read> chunk_count,
  Ptr<uint8_t, Access.Read> routed_weights,
  Ptr<uint8_t, Access.Read> routed_scales,
  [[Optional("format != MoeExpertFormat::Nvfp4")]] Ptr<uint8_t, Access.Read> routed_zero_points,
  [[Optional("format == MoeExpertFormat::Nvfp4")]] Ptr<float, Access.Read> routed_global_scales,
  [[Optional("num_shared > 0")]] Ptr<uint8_t, Access.Read> shared_weights,
  [[Optional("num_shared > 0")]] Ptr<uint8_t, Access.Read> shared_scales,
  [[Optional("num_shared > 0 && format != MoeExpertFormat::Nvfp4")]] Ptr<uint8_t, Access.Read> shared_zero_points,
  [[Optional("num_shared > 0 && format == MoeExpertFormat::Nvfp4")]] Ptr<float, Access.Read> shared_global_scales,
  [[Optional("format == MoeExpertFormat::MiraiM")]] Ptr<uint, Access.Read> up_output_signs,
  [[Optional("format != MoeExpertFormat::Nvfp4")]] Ptr<uint, Access.Read> down_input_signs,
  [[Optional("format == MoeExpertFormat::MiraiS")]] Ptr<float, Access.Read> codebooks,
  Ptr<float, Access.ReadWrite> hidden,
  uint max_chunks,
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
  [[Groups("max_chunks")]] uint work,
  [[Threads("256")]] uint tid,
  [[Specialize]] MoeExpertFormat format,
  [[Specialize]] ActivationType act_type,
  [[Specialize]] bool has_gate_soft_cap,
  [[Specialize]] bool has_up_soft_cap,
) {
  uint expert;
  uint count;
  if (!load_chunk(routes, chunks, chunk_count, work, tid, expert, count)) {
    return;
  }
  up_gate<MOE_GROUP_TOKENS>(
    expert, count, input, routed_weights, routed_scales, routed_zero_points, routed_global_scales, shared_weights,
    shared_scales, shared_zero_points, shared_global_scales, up_output_signs, down_input_signs, codebooks, hidden,
    model_dim, hidden_dim, num_shared, num_active, alpha, gate_min, gate_max, up_min, up_max, gate_soft_cap,
    up_soft_cap, hidden_block, tid, format, act_type, has_gate_soft_cap, has_up_soft_cap
  );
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
  [[Optional("format == MoeExpertFormat::MiraiM")]] Ptr<uint, Access.Read> down_output_signs,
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
  let value = down_output(tid < 32 ? moe_rows[tid] : 0.0, down_output_signs, model_block * 32 + tid % 32, format);
  if (tid < 32) {
    output[token * model_dim + model_block * 32 + tid] = value;
  }
}

// One workgroup adds 64 output channels of one expert's weighted down projection for one chunk of routed rows to
// each row's token in `accumulators` (f32 bits).
[[Kernel]]
func MoeDownGrouped(
  Ptr<float, Access.Read> hidden,
  Ptr<uint, Access.Read> routes,
  Ptr<uint, Access.Read> chunks,
  Ptr<uint, Access.Read> chunk_count,
  Ptr<float, Access.Read> expert_scores,
  Ptr<uint8_t, Access.Read> routed_weights,
  Ptr<uint8_t, Access.Read> routed_scales,
  [[Optional("format != MoeExpertFormat::Nvfp4")]] Ptr<uint8_t, Access.Read> routed_zero_points,
  [[Optional("format == MoeExpertFormat::Nvfp4")]] Ptr<float, Access.Read> routed_global_scales,
  [[Optional("num_shared > 0")]] Ptr<uint8_t, Access.Read> shared_weights,
  [[Optional("num_shared > 0")]] Ptr<uint8_t, Access.Read> shared_scales,
  [[Optional("num_shared > 0 && format != MoeExpertFormat::Nvfp4")]] Ptr<uint8_t, Access.Read> shared_zero_points,
  [[Optional("num_shared > 0 && format == MoeExpertFormat::Nvfp4")]] Ptr<float, Access.Read> shared_global_scales,
  [[Optional("format == MoeExpertFormat::MiraiS")]] Ptr<float, Access.Read> codebooks,
  Ptr<uint, Access.ReadWrite> accumulators,
  uint max_chunks,
  uint model_dim,
  uint hidden_dim,
  uint num_shared,
  uint num_active,
  [[Groups("model_dim.div_ceil(64)")]] uint model_block,
  [[Groups("max_chunks")]] uint work,
  [[Threads("256")]] uint tid,
  [[Specialize]] MoeExpertFormat format,
) {
  uint expert;
  uint count;
  if (!load_chunk(routes, chunks, chunk_count, work, tid, expert, count)) {
    return;
  }
  let rows = uint2(model_block * 64 + tid / 8, model_block * 64 + 32 + tid / 8);
  let projection = expert_projection(
    expert, num_shared, model_dim, hidden_dim, routed_weights, routed_scales, routed_zero_points, routed_global_scales,
    shared_weights, shared_scales, shared_zero_points, shared_global_scales, codebooks + 5
  );
  float sums[2][MOE_GROUP_TOKENS];
  // The second channel is past the end when model_dim is an odd multiple of 32; it reads the last row instead.
  projection.grouped_dot(hidden, 1, count, min(rows, uint2(model_dim - 1)), tid % 8, 8, tid, format, sums);
  [ForceUnroll]
  for (uint token = 0; token < MOE_GROUP_TOKENS; token++) {
    if (token < count) {
      [ForceUnroll]
      for (uint half = 0; half < 2; half++) {
        let sum = segment_reduce<Sum<float>, MOE_THREADS>(sums[half][token], 8);
        if (tid % 8 == 0 && rows[half] < model_dim) {
          let work_row = moe_work_rows[token];
          atomic_add(accumulators, work_row / num_active * model_dim + rows[half], expert_scores[work_row] * sum);
        }
      }
    }
  }
}

// Rounds each token's accumulated expert outputs to bf16, through the output transform of `format`. One workgroup
// covers eight 32-channel blocks of one token.
[[Kernel]]
func MoeOutput(
  Ptr<float, Access.Read> accumulators,
  [[Optional("format == MoeExpertFormat::MiraiM")]] Ptr<uint, Access.Read> down_output_signs,
  Ptr<bf16, Access.ReadWrite> output,
  uint batch,
  uint model_dim,
  [[Groups("model_dim.div_ceil(256)")]] uint channel_group,
  [[Groups("batch")]] uint token,
  [[Threads("256")]] uint tid,
  [[Specialize]] MoeExpertFormat format,
) {
  let channel = channel_group * MOE_THREADS + tid;
  let valid = channel < model_dim;
  let clamped = min(channel, model_dim - 1);
  let value = down_output(valid ? accumulators[token * model_dim + clamped] : 0.0, down_output_signs, clamped, format);
  if (valid) {
    output[token * model_dim + channel] = value;
  }
}
