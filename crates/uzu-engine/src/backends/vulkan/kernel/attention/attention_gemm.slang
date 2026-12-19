import definitions;
import attention.mask;
import common.workgroup_reduction;
import generated.constants;
import generated.kv_layout;
import generated.ring;
import generated.trie;

static const uint GEMM_THREADS = 256;
static const uint GEMM_ROW_LANES = 8;
static const uint GEMM_VALUE_KEYS = ATTENTION_GEMM_BLOCK_KEYS / 2;
static const float GEMM_LOG2E = 1.4426950408889634;

struct AttentionGemmShared<let HEAD_DIM : uint> {
  static const uint QUADS = HEAD_DIM / 16;
  static const uint ROW_QUADS = QUADS + 1;
  static const uint KEY_QUADS = ATTENTION_GEMM_BLOCK_KEYS * ROW_QUADS;
  static const uint VAL_QUADS = GEMM_VALUE_KEYS * HEAD_DIM / 4;
  static const uint BLOCK_QUADS = KEY_QUADS > VAL_QUADS ? KEY_QUADS : VAL_QUADS;
  static groupshared uint4 queries[ATTENTION_GEMM_QUERIES * ROW_QUADS];
  static groupshared uint4 block[BLOCK_QUADS];
  static groupshared float weights[ATTENTION_GEMM_QUERIES * ATTENTION_GEMM_BLOCK_KEYS];
  static groupshared float scales[ATTENTION_GEMM_BLOCK_KEYS];
}

void attention_gemm_stage<T, let HEAD_DIM : uint>(
  Ptr<T, Access.Read> codes,
  Ptr<bf16, Access.Read> scales,
  uint head,
  uint num_kv_heads,
  uint first_row,
  uint rows,
  uint valid_rows,
  uint invocation,
  bool values,
  bool is_sparse,
  SparseKeys sparse
) {
  typealias Shared = AttentionGemmShared<HEAD_DIM>;
  let quads = HEAD_DIM / 16;
  for (uint chunk = invocation; chunk < rows * quads; chunk += GEMM_THREADS) {
    let row = chunk / quads;
    let column = chunk % quads;
    let key = first_row + row;
    var slot = key;
    var valid = key < valid_rows;
    if (is_sparse) {
      slot = sparse.slot(key);
      valid = slot != uint(NO_KEY_SLOT);
    }
    var words = uint4(0);
    if (valid) {
      words = load_aligned<uint4, 16>(codes, (slot * num_kv_heads + head) * HEAD_DIM + 16 * column);
    }
    if (values) {
      [unroll]
      for (uint word = 0; word < 4; word++) {
        let centered = (int4(words[word] >> uint4(0, 8, 16, 24)) & 0xff) - int(V_CODE_BIAS);
        Shared.block[row * (HEAD_DIM / 4) + 4 * column + word] = asuint(float4(centered));
      }
    } else {
      Shared.block[row * (quads + 1) + column] = words;
    }
  }
  if (invocation < rows) {
    let key = first_row + invocation;
    var slot = key;
    var valid = key < valid_rows;
    if (is_sparse) {
      slot = sparse.slot(key);
      valid = slot != uint(NO_KEY_SLOT);
    }
    var scale = 0.0;
    if (valid) {
      scale = scales[slot * num_kv_heads + head].toFloat();
    }
    Shared.scales[invocation] = scale;
  }
}

[[Variants("HEAD_DIM", "64, 128, 256")]]
[[Kernel]]
[[Precondition("new", "!is_sparse || compression_ratio > 0")]]
[[Precondition("encode", "gqa_factor > 0 && num_heads == gqa_factor * num_kv_heads")]]
[[Precondition("encode", "suffix_length <= sequence_length")]]
[[Precondition("encode", "!is_sparse || gqa_factor <= crate::backends::vulkan::gpu_types::constants::ATTENTION_GEMM_QUERIES")]]
func AttentionGemm<let HEAD_DIM : uint>(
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
  [[Groups("if is_sparse { suffix_length } else { (gqa_factor * suffix_length).div_ceil(crate::backends::vulkan::gpu_types::constants::ATTENTION_GEMM_QUERIES) }")]] uint tile,
  [[Groups("num_kv_heads")]] uint kv_head,
  [[Groups("blocks")]] uint split,
  [[Threads("256")]] uint tid,
  [[Specialize]] bool is_kv_cache_ring,
  [[Specialize]] bool is_causal,
  [[Specialize]] bool is_trie,
  [[Specialize]] bool is_sliding_window,
  [[Specialize]] bool has_relative_bias,
  [[Specialize]] bool is_sparse,
  [[Specialize]] uint compression_ratio,
) {
  typealias Shared = AttentionGemmShared<HEAD_DIM>;
  static_assert(GEMM_THREADS == ATTENTION_GEMM_QUERIES * GEMM_ROW_LANES, "GEMM_ROW_LANES invocations a query row");
  static_assert(Shared.KEY_QUADS <= Shared.VAL_QUADS || HEAD_DIM != 256, "key rows fit at HEAD_DIM=256");
  static_assert(
    HEAD_DIM != 256 ||
    16 * (ATTENTION_GEMM_QUERIES * Shared.ROW_QUADS + Shared.BLOCK_QUADS) +
        4 * (ATTENTION_GEMM_QUERIES * ATTENTION_GEMM_BLOCK_KEYS + ATTENTION_GEMM_BLOCK_KEYS + GEMM_THREADS) ==
      ATTENTION_GEMM_SHARED_BYTES,
    "the shared memory bound checked by the host at HEAD_DIM=256"
  );
  let invocation = subgroup_invocation();
  let row = invocation / GEMM_ROW_LANES;
  let lane = invocation % GEMM_ROW_LANES;
  let quads = HEAD_DIM / 16;
  let row_quads = quads + 1;
  let grouped_rows = gqa_factor * suffix_length;
  let first_row = tile * ATTENTION_GEMM_QUERIES;
  let dense_group_row = first_row + row;
  let valid_query = is_sparse ? (row < gqa_factor) : (dense_group_row < grouped_rows);
  let query = is_sparse ? tile : (min(dense_group_row, grouped_rows - 1) % suffix_length);
  let group_row = is_sparse ? (min(row, gqa_factor - 1u) * suffix_length + query) : dense_group_row;
  let head = kv_head * gqa_factor + min(group_row, grouped_rows - 1) / suffix_length;
  let mask = AttentionMask(
    sequence_length, suffix_length, ring_params, trie, sliding_window_size, is_kv_cache_ring, is_causal, is_trie,
    is_sliding_window
  );
  let sparse = SparseKeys(
    selected_blocks, is_sparse ? blocks_per_query : 0u, is_sparse ? compression_ratio : 1u, trie, suffix_length,
    mask.prefix_length, query, is_trie, is_sparse
  );
  let query_position = mask.query_position(query);
  let query_rows = kv_head * grouped_rows;

  for (uint chunk = invocation; chunk < ATTENTION_GEMM_QUERIES * quads; chunk += GEMM_THREADS) {
    let chunk_row = chunk / quads;
    let column = chunk % quads;
    var words = uint4(0);
    let has_row = is_sparse ? (chunk_row < gqa_factor) : (first_row + chunk_row < grouped_rows);
    if (has_row) {
      let local_row = is_sparse ? (chunk_row * suffix_length + query) : (first_row + chunk_row);
      words = load_aligned<uint4, 16>(q_codes, (query_rows + local_row) * HEAD_DIM + 16 * column);
    }
    Shared.queries[chunk_row * row_quads + column] = words;
  }
  var query_scale = 0.0;
  if (valid_query) {
    query_scale = scale * GEMM_LOG2E * q_scales[query_rows + group_row].toFloat();
  }

  var row_max = NEGATIVE_INFINITY;
  var row_sum = 0.0;
  float output[HEAD_DIM / GEMM_ROW_LANES];
  [unroll]
  for (uint i = 0; i < HEAD_DIM / GEMM_ROW_LANES; i++) {
    output[i] = 0.0;
  }

  let total_keys = is_sparse ? sparse.key_count() : sequence_length;
  var key_blocks = (total_keys + ATTENTION_GEMM_BLOCK_KEYS - 1) / ATTENTION_GEMM_BLOCK_KEYS;
  if (!is_sparse && is_causal) {
    let last_row = min(first_row + ATTENTION_GEMM_QUERIES, grouped_rows) - 1;
    let last_query =
      first_row / suffix_length == last_row / suffix_length ? last_row % suffix_length : suffix_length - 1;
    key_blocks = min(key_blocks, (mask.prefix_length + last_query) / ATTENTION_GEMM_BLOCK_KEYS + 1);
  }
  for (uint block = split; block < key_blocks; block += blocks) {
    let first_key = block * ATTENTION_GEMM_BLOCK_KEYS;
    GroupMemoryBarrierWithGroupSync();
    attention_gemm_stage<int8_t, HEAD_DIM>(
      k_codes, k_scales, kv_head, num_kv_heads, first_key, ATTENTION_GEMM_BLOCK_KEYS, sequence_length, invocation,
      false, is_sparse, sparse
    );
    GroupMemoryBarrierWithGroupSync();

    int dots[ATTENTION_GEMM_BLOCK_KEYS / GEMM_ROW_LANES];
    [unroll]
    for (uint j = 0; j < ATTENTION_GEMM_BLOCK_KEYS / GEMM_ROW_LANES; j++) {
      dots[j] = 0;
    }
    for (uint quad = 0; quad < quads; quad++) {
      let q = Shared.queries[row * row_quads + quad];
      [unroll]
      for (uint j = 0; j < ATTENTION_GEMM_BLOCK_KEYS / GEMM_ROW_LANES; j++) {
        let k = Shared.block[(lane + GEMM_ROW_LANES * j) * row_quads + quad];
        dots[j] += dot_i8x4(q.x, k.x) + dot_i8x4(q.y, k.y) + dot_i8x4(q.z, k.z) + dot_i8x4(q.w, k.w);
      }
    }

    float scores[ATTENTION_GEMM_BLOCK_KEYS / GEMM_ROW_LANES];
    bool used[ATTENTION_GEMM_BLOCK_KEYS / GEMM_ROW_LANES];
    var block_max = NEGATIVE_INFINITY;
    [unroll]
    for (uint j = 0; j < ATTENTION_GEMM_BLOCK_KEYS / GEMM_ROW_LANES; j++) {
      let column = lane + GEMM_ROW_LANES * j;
      let key = first_key + column;
      if (is_sparse) {
        used[j] = valid_query && sparse.slot(key) != uint(NO_KEY_SLOT);
      } else {
        used[j] = valid_query && key < sequence_length;
        if (used[j]) {
          used[j] = mask.admits(key, query, query_position);
        }
      }
      scores[j] = used[j] ? float(dots[j]) * query_scale * Shared.scales[column] : NEGATIVE_INFINITY;
      if (has_relative_bias && used[j]) {
        scores[j] += GEMM_LOG2E * relative_bias(
          relative_logits, relative_extent, query, head, num_heads, query_position, mask.key_position(key)
        );
      }
      block_max = max(block_max, scores[j]);
    }
    block_max = segment_reduce<Max<float>, GEMM_THREADS>(block_max, GEMM_ROW_LANES);
    let new_max = max(row_max, block_max);
    let factor = new_max == NEGATIVE_INFINITY ? 0.0 : exp2(row_max - new_max);
    row_max = new_max;
    var block_sum = 0.0;
    [unroll]
    for (uint j = 0; j < ATTENTION_GEMM_BLOCK_KEYS / GEMM_ROW_LANES; j++) {
      let weight = used[j] ? exp2(scores[j] - new_max) : 0.0;
      Shared.weights[row * ATTENTION_GEMM_BLOCK_KEYS + lane + GEMM_ROW_LANES * j] = weight;
      block_sum += weight;
    }
    row_sum = row_sum * factor + segment_reduce<Sum<float>, GEMM_THREADS>(block_sum, GEMM_ROW_LANES);
    [unroll]
    for (uint i = 0; i < HEAD_DIM / GEMM_ROW_LANES; i++) {
      output[i] *= factor;
    }

    for (uint first_value = 0; first_value < ATTENTION_GEMM_BLOCK_KEYS; first_value += GEMM_VALUE_KEYS) {
      GroupMemoryBarrierWithGroupSync();
      attention_gemm_stage<uint8_t, HEAD_DIM>(
        v_codes, v_scales, kv_head, num_kv_heads, first_key + first_value, GEMM_VALUE_KEYS, sequence_length,
        invocation, true, is_sparse, sparse
      );
      GroupMemoryBarrierWithGroupSync();

      for (uint key = 0; key < GEMM_VALUE_KEYS; key++) {
        let weight =
          Shared.weights[row * ATTENTION_GEMM_BLOCK_KEYS + first_value + key] * Shared.scales[key];
        [unroll]
        for (uint m = 0; m < HEAD_DIM / (4 * GEMM_ROW_LANES); m++) {
          let values = asfloat(Shared.block[key * (HEAD_DIM / 4) + lane + GEMM_ROW_LANES * m]);
          [unroll]
          for (uint e = 0; e < 4; e++) {
            output[4 * m + e] += weight * values[e];
          }
        }
      }
    }
  }

  if (valid_query) {
    let partial = (query_rows + group_row) * blocks + split;
    if (lane == 0) {
      sums[partial] = row_sum;
      maxs[partial] = row_max / GEMM_LOG2E;
    }
    [unroll]
    for (uint m = 0; m < HEAD_DIM / (4 * GEMM_ROW_LANES); m++) {
      [unroll]
      for (uint e = 0; e < 4; e++) {
        out[partial * HEAD_DIM + 4 * (lane + GEMM_ROW_LANES * m) + e] = output[4 * m + e];
      }
    }
  }
}
