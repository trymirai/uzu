import definitions;
import common.activation;
import attention.attention;
import attention.mask;
import common.workgroup_reduction;
import generated.constants;
import generated.kv_layout;
import generated.ring;
import generated.trie;

uint4 attention_code_words<T>(Ptr<T, Access.Read> codes, uint element, uint count) {
  if (count == 16) {
    return load_aligned<uint4, 16>(codes, element);
  }
  if (count == 8) {
    return uint4(load_aligned<uint2, 8>(codes, element), 0, 0);
  }
  if (count == 4) {
    return uint4(load_aligned<uint, 4>(codes, element), 0, 0, 0);
  }
  return uint4(uint(load_aligned<uint16_t, 2>(codes, element)), 0, 0, 0);
}

float attention_key_code(uint4 words, uint index) {
  return float(asint(words[index / 4] << (24 - 8 * (index % 4))) >> 24);
}

float attention_value_code(uint4 words, uint index) {
  return float(int((words[index / 4] >> (8 * (index % 4))) & 0xffu) - int(V_CODE_BIAS));
}

[[Kernel]]
[[Precondition("new", "HEAD_DIM == 64 || HEAD_DIM == 128 || HEAD_DIM == 256 || HEAD_DIM == 512")]]
[[Precondition("new", "!is_sparse || compression_ratio > 0")]]
[[Precondition("encode", "gqa_factor > 0")]]
[[Precondition("encode", "suffix_length <= sequence_length")]]
func AttentionTwoPass1(
  Ptr<int8_t, Access.Read> q_codes,
  Ptr<bf16, Access.Read> q_scales,
  Ptr<int8_t, Access.Read> k_codes,
  Ptr<bf16, Access.Read> k_scales,
  Ptr<uint8_t, Access.Read> v_codes,
  Ptr<bf16, Access.Read> v_scales,
  Ptr<float, Access.ReadWrite> out,
  Ptr<float, Access.ReadWrite> sums,
  Ptr<float, Access.ReadWrite> maxs,
  uint gqa_factor,
  uint num_kv_heads,
  uint sequence_length,
  [[Optional("is_kv_cache_ring")]] RingParams ring_params,
  float scale,
  [[Optional("is_trie")]] Ptr<TrieNode, Access.Read> trie,
  [[Optional("is_sliding_window")]] uint sliding_window_size,
  [[Optional("has_relative_bias")]] Ptr<bf16, Access.Read> relative_logits,
  [[Optional("has_relative_bias")]] uint relative_extent,
  [[Optional("is_sparse")]] Ptr<int, Access.Read> selected_blocks,
  [[Optional("is_sparse")]] uint blocks_per_query,
  uint num_heads,
  uint suffix_length,
  uint blocks,
  [[Groups("num_heads.div_ceil(crate::backends::vulkan::gpu_types::constants::ATTENTION_TWO_PASS_SIMDGROUPS)")]] uint head_group,
  [[Groups("suffix_length")]] uint query,
  [[Groups("blocks")]] uint block,
  [[Threads("256")]] uint tid,
  [[Specialize]] uint HEAD_DIM,
  [[Specialize]] bool is_kv_cache_ring,
  [[Specialize]] bool is_causal,
  [[Specialize]] bool is_trie,
  [[Specialize]] bool is_sliding_window,
  [[Specialize]] bool has_relative_bias,
  [[Specialize]] bool is_sparse,
  [[Specialize]] uint compression_ratio,
) {
  static_assert(ATTENTION_TWO_PASS_SIMDGROUPS * SIMD_SIZE == 256, "a simdgroup per head in Threads(256)");
  let invocation = subgroup_invocation();
  let simdgroup = invocation / SIMD_SIZE;
  let lane = invocation % SIMD_SIZE;
  let elements = HEAD_DIM / SIMD_SIZE;
  let head = head_group * ATTENTION_TWO_PASS_SIMDGROUPS + simdgroup;
  let active = head < num_heads;
  let kv_head = (active ? head : 0) / gqa_factor;
  let q_offset = head * suffix_length + query;
  let mask = AttentionMask(
    sequence_length, suffix_length, ring_params, trie, sliding_window_size, is_kv_cache_ring, is_causal, is_trie,
    is_sliding_window
  );
  let sparse = SparseKeys(
    selected_blocks, is_sparse ? blocks_per_query : 0u, is_sparse ? compression_ratio : 1u, trie, suffix_length,
    mask.prefix_length, query, is_trie, is_sparse
  );
  let query_position = mask.query_position(query);
  let first = lane * elements;

  float o[ATTENTION_DIMS];
  var query_scale = 0.0;
  var query_words = uint4(0);
  if (active) {
    query_words = attention_code_words(q_codes, q_offset * HEAD_DIM + first, elements);
    query_scale = scale * q_scales[q_offset].toFloat();
  }
  for (uint i = 0; i < elements; i++) {
    o[i] = 0.0;
  }
  var max_score = NEGATIVE_INFINITY;
  var sum_exp_score = 0.0;

  let key_limit = is_sparse ? sparse.key_count() : sequence_length;
  for (uint key = block; key < key_limit; key += blocks) {
    var slot = key;
    var attends = false;
    if (is_sparse) {
      slot = sparse.slot(key);
      attends = slot != uint(NO_KEY_SLOT);
    } else {
      attends = mask.admits(key, query, query_position);
    }
    if (attends) {
      let row = slot * num_kv_heads + kv_head;
      let key_words = attention_code_words(k_codes, row * HEAD_DIM + first, elements);
      var dot = 0;
      if (elements == 2u) {
        dot = dot_i8x4(query_words.x & 0xffffu, key_words.x & 0xffffu);
      } else {
        for (uint w = 0; w < elements / 4u; w++) {
          dot += dot_i8x4(query_words[w], key_words[w]);
        }
      }
      dot = segment_reduce<Sum<int>, ATTENTION_TWO_PASS_SIMDGROUPS * SIMD_SIZE>(dot, SIMD_SIZE);
      var score = float(dot) * query_scale * k_scales[row].toFloat();
      if (has_relative_bias && active) {
        score += relative_bias(
          relative_logits, relative_extent, query, head, num_heads, query_position, mask.key_position(key)
        );
      }

      let new_max = max(max_score, score);
      let factor = exp(max_score - new_max);
      let exp_score = exp(score - new_max);
      max_score = new_max;
      sum_exp_score = sum_exp_score * factor + exp_score;

      let value_weight = exp_score * v_scales[row].toFloat();
      let value_words = attention_code_words(v_codes, row * HEAD_DIM + first, elements);
      for (uint j = 0; j < elements; j++) {
        o[j] = o[j] * factor + value_weight * attention_value_code(value_words, j);
      }
    }
  }

  if (active) {
    let partial = q_offset * blocks + block;
    if (lane == 0) {
      sums[partial] = sum_exp_score;
      maxs[partial] = max_score;
    }
    for (uint i = 0; i < elements; i++) {
      out[partial * HEAD_DIM + first + i] = o[i];
    }
  }
}

[[Variants("T", "float, bf16")]]
[[Kernel]]
[[Precondition("new", "HEAD_DIM == 64 || HEAD_DIM == 128 || HEAD_DIM == 256 || HEAD_DIM == 512")]]
[[Precondition("encode", "blocks > 0")]]
func AttentionTwoPass2<T: IStorageFloat>(
  Ptr<float, Access.Read> partials,
  Ptr<float, Access.Read> sums,
  Ptr<float, Access.Read> maxs,
  Ptr<T, Access.ReadWrite> out,
  [[Optional("has_sinks")]] Ptr<T, Access.Read> sinks,
  [[Optional("has_gate")]] Ptr<T, Access.Read> gate,
  uint num_heads,
  uint suffix_length,
  [[Optional("has_gate")]] uint gate_row_stride,
  uint sink_row_stride,
  uint blocks,
  [[Groups("num_heads.div_ceil(2)")]] uint head_pair,
  [[Groups("suffix_length")]] uint query,
  [[Threads("64")]] uint tid,
  [[Specialize]] uint HEAD_DIM,
  [[Specialize]] bool has_sinks,
  [[Specialize]] bool has_gate,
) {
  let invocation = subgroup_invocation();
  let local_head = invocation / SIMD_SIZE;
  let lane = invocation % SIMD_SIZE;
  let head = head_pair * 2u + local_head;
  let active = head < num_heads;
  let dims = HEAD_DIM / SIMD_SIZE;
  let first = lane * dims;
  let base = (head * suffix_length + query) * blocks;
  float values[ATTENTION_DIMS];
  for (uint a = 0; a < dims; a++) {
    values[a] = 0.0;
  }
  if (active) {
    var sink = NEGATIVE_INFINITY;
    if (has_sinks) {
      sink = sinks[query * sink_row_stride + head].toFloat();
    }
    var new_max = sink;
    for (uint block = 0; block < blocks; block++) {
      new_max = max(new_max, maxs[base + block]);
    }
    var sum_exp_score = has_sinks ? exp(sink - new_max) : 0.0;
    for (uint block = 0; block < blocks; block++) {
      let block_max = maxs[base + block];
      let factor = block_max == NEGATIVE_INFINITY ? 0.0 : exp(block_max - new_max);
      sum_exp_score = fma(sums[base + block], factor, sum_exp_score);
      for (uint a = 0; a < dims; a++) {
        values[a] = fma(partials[(base + block) * HEAD_DIM + first + a], factor, values[a]);
      }
    }
    for (uint a = 0; a < dims; a++) {
      values[a] = sum_exp_score > 0.0 ? values[a] / sum_exp_score : 0.0;
    }
  }
  attention_unrotate<64>(values, dims, lane);

  if (active) {
    for (uint a = 0; a < dims; a++) {
      let channel = first + a;
      var result = T.fromFloat(values[a]);
      if (has_gate) {
        let gate_value = gate[query * gate_row_stride + head * HEAD_DIM + channel].toFloat();
        result = T.fromFloat(result.toFloat() * sigmoid(gate_value));
      }
      out[(query * num_heads + head) * HEAD_DIM + channel] = result;
    }
  }
}
