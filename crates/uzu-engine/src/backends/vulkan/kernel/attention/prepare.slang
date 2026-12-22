import definitions;
import attention.attention;
import common.workgroup_reduction;
import generated.kv_layout;
import generated.qkv_norm;
import generated.rope;
import generated.trie;

groupshared float prepare_pooled_key[2][ATTENTION_DIMS * SIMD_SIZE];

// A head's input channel as float: the ElementT-rounded block mean when pooling keys, the projected row otherwise.
float prepare_input<ElementT : IStorageFloat>(
    Ptr<ElementT, Access.Read> qkvg,
    uint local_head,
    uint row,
    uint channel,
    bool is_pooled_key
) {
  if (is_pooled_key) {
    return prepare_pooled_key[local_head][channel];
  }
  return qkvg[row + channel].toFloat();
}

float prepare_norm<ElementT : IStorageFloat>(
    float value,
    uint channel,
    float row_scale,
    Ptr<float, Access.Read> scales,
    bool has_scales,
    bool enabled,
    bool full_layer,
    float scale_offset
) {
  if (!enabled) {
    return value;
  }
  let normalized = value * row_scale;
  if (!has_scales) {
    return ElementT.fromFloat(normalized).toFloat();
  }
  let scale = scales[channel] + scale_offset;
  if (full_layer) {
    return ElementT.fromFloat(normalized * scale).toFloat();
  }
  return ElementT.fromFloat(ElementT.fromFloat(normalized).toFloat() * ElementT.fromFloat(scale).toFloat()).toFloat();
}

[[Variants("ElementT", "float, bf16")]]
[[Kernel]]
[[Public]]
[[Precondition("new", "HEAD_DIM == 64 || HEAD_DIM == 128 || HEAD_DIM == 256 || HEAD_DIM == 512")]]
[[Precondition("new", "num_kv_heads > 0 && backend_opaque_layout == 0")]]
[[Precondition("encode", "num_q_heads.is_multiple_of(num_kv_heads)")]]
func AttentionPrepare<ElementT : IStorageFloat>(
    Ptr<ElementT, Access.Read> qkvg,
    [[Optional("has_queries")]] Ptr<int8_t, Access.ReadWrite> q_codes,
    [[Optional("has_queries")]] Ptr<bf16, Access.ReadWrite> q_scales,
    [[Optional("append_kv")]] Ptr<int8_t, Access.ReadWrite> k_codes,
    [[Optional("append_kv")]] Ptr<bf16, Access.ReadWrite> k_scales,
    [[Optional("append_kv && !pool_keys")]] Ptr<uint8_t, Access.ReadWrite> v_codes,
    [[Optional("append_kv && !pool_keys")]] Ptr<bf16, Access.ReadWrite> v_scales,
    [[Optional("rope_kind != RoPEKind::None")]] Ptr<float, Access.Read> rope_inverse_frequencies,
    [[Optional("has_query_norm_scales")]] Ptr<float, Access.Read> query_norm_scales,
    [[Optional("has_key_norm_scales")]] Ptr<float, Access.Read> key_norm_scales,
    [[Optional("has_value_norm_scales")]] Ptr<float, Access.Read> value_norm_scales,
    [[Optional("pool_keys")]] Ptr<int, Access.Read> block_token_rows,
    [[Optional("pool_keys")]] Ptr<ElementT, Access.ReadWrite> raw_keys,
    QKVNormParams norm_params,
    uint num_q_heads,
    [[Optional("rope_kind != RoPEKind::None")]] uint rope_dim,
    [[Optional("rope_kind != RoPEKind::None")]] float rope_scale,
    [[Optional("rope_kind != RoPEKind::None")]] uint rope_position_offset,
    [
      [Optional("rope_kind == RoPEKind::ContiguousGrid || rope_kind == RoPEKind::InterleavedGrid")]
    ] RoPEGridParams rope_grid,
    uint kv_token_offset,
    uint input_row_stride,
    uint suffix_length,
    [[Optional("pool_keys")]] uint prefix_tokens,
    [[Optional("has_log_scaling")]] uint log_scaling_position_offset,
    [[Optional("has_trie")]] Ptr<TrieNode, Access.Read> trie,
    [[Optional("pool_keys && (rope_kind == RoPEKind::ContiguousGrid || rope_kind == RoPEKind::InterleavedGrid)")]] Ptr<uint, Access.ReadWrite> raw_rope_coordinates,
    [[Optional("has_relative_bias")]] Ptr<float, Access.Read> relative_profiles,
    [[Optional("has_relative_bias")]] Ptr<bf16, Access.ReadWrite> relative_logits,
    [[Groups("suffix_length")]] uint token,
    [[Groups("(num_q_heads + num_kv_heads * (if pool_keys { 1 } else { 2 })).div_ceil(2)")]] uint head_pair,
    [[Threads("64")]] uint tid,
    [[Specialize]] uint HEAD_DIM,
    [[Specialize]] RoPEKind rope_kind,
    [[Specialize]] uint num_kv_heads,
    [[Specialize]] uint backend_opaque_layout,
    [[Specialize]] bool append_kv,
    [[Specialize]] bool has_queries,
    [[Specialize]] bool has_query_norm_scales,
    [[Specialize]] bool has_key_norm_scales,
    [[Specialize]] bool has_value_norm_scales,
    [[Specialize]] bool pool_keys,
    [[Specialize]] uint compression_ratio,
    [[Specialize]] bool has_trie,
    [[Specialize]] bool has_relative_bias,
    [[Specialize]] [[Optional("has_relative_bias")]] uint relative_channels,
    [[Specialize]] [[Optional("has_relative_bias")]] uint relative_extent,
    [[Specialize]] [[Optional("has_relative_bias")]] uint relative_offset,
    [[Specialize]] [[Optional("has_relative_bias")]] float relative_clip_threshold,
    [[Specialize]] [[Optional("has_relative_bias")]] float relative_clip_epsilon,
    [[Specialize]] bool has_log_scaling,
    [[Specialize]] [[Optional("has_log_scaling")]] float log_scaling_alpha,
    [[Specialize]] [[Optional("has_log_scaling")]] uint log_scaling_position_floor,
) {
  static_assert(SIMD_SIZE == 32, "logical 32-lane segments inside Threads(64)");
  let invocation = subgroup_invocation();
  let local_head = invocation / SIMD_SIZE;
  let lane = invocation % SIMD_SIZE;
  let head = head_pair * 2u + local_head;
  let total_heads = num_q_heads + num_kv_heads * (pool_keys ? 1u : 2u);
  let head_in_range = head < total_heads;
  let is_query = head_in_range && has_queries && head < num_q_heads;
  var active = head_in_range && (append_kv || is_query);
  let is_key = active && !is_query && head < num_q_heads + num_kv_heads;
  let is_pooled_key = pool_keys && is_key;
  let dims = HEAD_DIM / SIMD_SIZE;
  let first = lane * dims;
  let norm = is_query ? 0u : is_key ? 1u : 2u;
  let op = norm_params.op[norm];
  let enabled = op != uint(QKVL2Op::None);
  let full_layer = norm_params.full_layer[norm] != 0;
  let scale_offset = norm_params.scale_offset[norm];
  let has_scales = is_query ? has_query_norm_scales : is_key ? has_key_norm_scales : has_value_norm_scales;
  let scales = is_query ? query_norm_scales : is_key ? key_norm_scales : value_norm_scales;
  let row = active ? (token * input_row_stride + head * HEAD_DIM) : 0u;
  let token_height = has_trie ? trie[token].height : token;
  let has_mrope = rope_kind == RoPEKind.ContiguousGrid || rope_kind == RoPEKind.InterleavedGrid;
  if (is_pooled_key) {
    // One key head: cached partial block, then one raw row per draft node.
    if (has_mrope && lane == 0) {
      let coordinates = mrope_coordinates(rope_grid, rope_position_offset, token_height);
      for (uint axis = 0; axis < 3; axis++) {
        raw_rope_coordinates[(compression_ratio - 1 + token) * 3 + axis] = coordinates[axis];
      }
    }
    let block_start = prefix_tokens - prefix_tokens % compression_ratio;
    let raw_base = (compression_ratio - 1 + token) * HEAD_DIM + first;
    let completes_block = (prefix_tokens + token_height + 1) % compression_ratio == 0;
    if (!completes_block) {
      let kv_row = (kv_token_offset + token) * num_kv_heads + head - num_q_heads;
      for (uint a = 0; a < dims; a++) {
        raw_keys[raw_base + a] = qkvg[row + first + a];
        k_codes[kv_row * HEAD_DIM + first + a] = int8_t(0);
      }
      if (lane == 0) {
        k_scales[kv_row] = bf16.fromFloat(1.0);
      }
      active = false;
    } else {
      let head_offset = head * HEAD_DIM;
      for (uint a = 0; a < dims; a++) {
        let channel = first + a;
        raw_keys[raw_base + a] = qkvg[row + channel];
        var sum = 0.0;
        for (uint i = 0; i < compression_ratio; i++) {
          let slot = uint(block_token_rows[token * compression_ratio + i]);
          if (slot >= prefix_tokens) {
            sum += qkvg[(slot - prefix_tokens) * input_row_stride + head_offset + channel].toFloat();
          } else {
            sum += raw_keys[(slot - block_start) * HEAD_DIM + channel].toFloat();
          }
        }
        prepare_pooled_key[local_head][channel] = ElementT.fromFloat(sum / float(compression_ratio)).toFloat();
      }
    }
  }
  if (pool_keys) {
    GroupMemoryBarrierWithGroupSync();
  }

  var row_scale = 1.0;
  var squares = 0.0;
  if (active && enabled) {
    for (uint base = 4 * lane; base < HEAD_DIM; base += 4 * SIMD_SIZE) {
      [unroll]
      for (uint i = 0; i < 4; i++) {
        let value = prepare_input(qkvg, local_head, row, base + i, is_pooled_key);
        squares += value * value;
      }
    }
  }
  let sum_squares = segment_reduce<Sum<float>, 64>(squares, SIMD_SIZE);
  if (active && enabled) {
    let epsilon = norm_params.epsilon[norm];
    row_scale = op == uint(QKVL2Op::Clip) ? min(1.0, norm_params.clip_threshold[norm] / (sqrt(sum_squares) + epsilon))
                                          : rsqrt(sum_squares / float(HEAD_DIM) + epsilon);
  }

  // Trie nodes sit at their depth below the root, not at their row in the suffix.
  let has_rope = rope_kind != RoPEKind.None;
  var rope_position = !has_rope ? 0 : is_pooled_key
    ? max(prefix_tokens + token_height + 1, compression_ratio) - compression_ratio
    : rope_position_offset + token_height;
  var grid_row = 0u;
  var grid_column = 0u;
  if (active && has_mrope) {
    let is_cached_block_start = is_pooled_key && rope_position < prefix_tokens;
    let coordinates = is_cached_block_start
      ? uint3(raw_rope_coordinates[0], raw_rope_coordinates[1], raw_rope_coordinates[2])
      : mrope_coordinates(rope_grid, rope_position_offset, is_pooled_key ? rope_position - prefix_tokens : token_height);
    rope_position = coordinates.x;
    grid_column = coordinates.y;
    grid_row = coordinates.z;
  }

  let has_adjacent_pairs = rope_kind == RoPEKind.ContiguousGrid && rope_grid.has_adjacent_pairs != 0;
  float values[ATTENTION_DIMS];
  for (uint a = 0; a < dims; a++) {
    values[a] = 0.0;
    if (active) {
      let channel = first + a;
      let input = prepare_input(qkvg, local_head, row, channel, is_pooled_key);
      var element = prepare_norm<ElementT>(input, channel, row_scale, scales, has_scales, enabled, full_layer, scale_offset);
      if (has_rope && (is_query || is_key) && channel < rope_dim) {
        let half = rope_dim / 2;
        var paired_channel = channel < half ? channel + half : channel - half;
        var rope_channel = channel;
        if (has_adjacent_pairs) {
          // Adjacent channels (2i, 2i + 1) rotate like channels (i, i + half)
          paired_channel = channel ^ 1;
          rope_channel = channel / 2 + channel % 2 * half;
        }
        let paired_input = prepare_input(qkvg, local_head, row, paired_channel, is_pooled_key);
        let paired = prepare_norm<ElementT>(
            paired_input, paired_channel, row_scale, scales, has_scales, enabled, full_layer, scale_offset
        );
        var position = rope_position;
        if (has_mrope) {
          position += mrope_axis_offset(
              rope_channel % half,
              half,
              grid_row,
              grid_column,
              rope_grid.height_pairs,
              rope_grid.width_pairs,
              rope_kind == RoPEKind.InterleavedGrid
          );
        }
        let rotated = rope_rotate(element, paired, rope_inverse_frequencies, rope_scale, position, rope_channel, rope_dim);
        element = ElementT.fromFloat(rotated).toFloat();
      }
      values[a] = element;
    }
  }
  attention_rotate<64>(values, dims, lane);
  int codes[ATTENTION_DIMS];
  let scale = attention_quantize<64>(values, dims, codes);
  var log_scale = 1.0;
  if (has_log_scaling && is_query) {
    let position = float(log_scaling_position_offset + token_height + 1);
    log_scale += log_scaling_alpha * log(max(position / float(log_scaling_position_floor), 1.0));
  }

  if (active) {
    if (is_query) {
      let query_row = head * suffix_length + token;
      for (uint a = 0; a < dims; a++) {
        q_codes[query_row * HEAD_DIM + first + a] = int8_t(codes[a]);
      }
      if (lane == 0) {
        q_scales[query_row] = bf16.fromFloat(scale.toFloat() * log_scale);
      }
    } else {
      let kv_row = (kv_token_offset + token) * num_kv_heads + head - num_q_heads - (is_key ? 0 : num_kv_heads);
      if (is_key) {
        for (uint a = 0; a < dims; a++) {
          k_codes[kv_row * HEAD_DIM + first + a] = int8_t(codes[a]);
        }
        if (lane == 0) {
          k_scales[kv_row] = scale;
        }
      } else {
        for (uint a = 0; a < dims; a++) {
          v_codes[kv_row * HEAD_DIM + first + a] = uint8_t(codes[a] + int(V_CODE_BIAS));
        }
        if (lane == 0) {
          v_scales[kv_row] = scale;
        }
      }
    }
  }
  if (has_relative_bias) {
    let states = token * input_row_stride + relative_offset + head * relative_channels;
    var squares = 0.0;
    if (is_query) {
      for (uint channel = lane; channel < relative_channels; channel += SIMD_SIZE) {
        let state = qkvg[states + channel].toFloat();
        squares = fma(state, state, squares);
      }
    }
    let norm = sqrt(segment_reduce<Sum<float>, 64>(squares, SIMD_SIZE));
    if (is_query) {
      let factor = min(relative_clip_threshold / (norm + relative_clip_epsilon), 1.0) * log_scale;
      let logits = (token * num_q_heads + head) * relative_extent;
      for (uint distance = lane; distance < relative_extent; distance += SIMD_SIZE) {
        var logit = 0.0;
        for (uint channel = 0; channel < relative_channels; channel++) {
          logit = fma(
            qkvg[states + channel].toFloat() * factor,
            relative_profiles[channel * relative_extent + distance],
            logit
          );
        }
        relative_logits[logits + distance] = bf16.fromFloat(logit);
      }
    }
  }
}
