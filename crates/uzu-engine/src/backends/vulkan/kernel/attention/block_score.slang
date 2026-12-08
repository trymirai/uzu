import definitions;
import generated.trie;

static const uint BLOCK_SCORE_QUERIES = 8;
static const uint BLOCK_SCORE_KEYS = 32;
static const uint BLOCK_SCORE_THREADS = BLOCK_SCORE_QUERIES * BLOCK_SCORE_KEYS;

struct BlockScoreShared<let HEAD_DIM : uint> {
  static const uint QUADS = HEAD_DIM / 16;
  static const uint ROW_QUADS = QUADS + 1;
  static groupshared uint4 queries[BLOCK_SCORE_QUERIES * ROW_QUADS];
  static groupshared uint4 keys[BLOCK_SCORE_KEYS * ROW_QUADS];
  static groupshared float query_scales[BLOCK_SCORE_QUERIES];
  static groupshared float key_scales[BLOCK_SCORE_KEYS];
}

uint block_score_key_slot(
  uint candidate_block,
  uint cached_blocks,
  uint cached_block_row,
  uint compression_ratio,
  uint prefix_tokens,
  bool is_trie
) {
  if (candidate_block < cached_blocks) {
    return cached_block_row + candidate_block;
  }
  if (is_trie) {
    return candidate_block - cached_blocks;
  }
  return (candidate_block + 1u) * compression_ratio - 1u - prefix_tokens;
}

[[Variants("HEAD_DIM", "64, 128, 256, 512")]]
[[Kernel]]
[[Precondition("new", "num_heads > 0 && compression_ratio > 0")]]
func AttentionBlockScore<let HEAD_DIM : uint>(
  Ptr<int8_t, Access.Read> query_codes,
  Ptr<bf16, Access.Read> query_scales,
  Ptr<int8_t, Access.Read> key_codes,
  Ptr<bf16, Access.Read> key_scales,
  Ptr<bf16, Access.ReadWrite> scores,
  uint first_row,
  uint row_count,
  uint query_rows,
  uint prefix_tokens,
  uint cached_block_row,
  uint candidate_blocks,
  [[Optional("is_trie")]] Ptr<TrieNode, Access.Read> trie,
  [[Groups("row_count.div_ceil(8)")]] uint row_group,
  [[Groups("candidate_blocks.div_ceil(32)")]] uint block_group,
  [[Threads("256")]] uint tid,
  [[Specialize]] uint num_heads,
  [[Specialize]] uint compression_ratio,
  [[Specialize]] bool is_trie,
) {
  typealias Shared = BlockScoreShared<HEAD_DIM>;
  static_assert(BLOCK_SCORE_THREADS == 256, "Threads(256)");
  let quads = HEAD_DIM / 16u;
  let row_quads = quads + 1u;
  let first_q = row_group * BLOCK_SCORE_QUERIES;
  let first_k = block_group * BLOCK_SCORE_KEYS;
  let cached_blocks = prefix_tokens / compression_ratio;

  for (uint chunk = tid; chunk < BLOCK_SCORE_KEYS * quads; chunk += BLOCK_SCORE_THREADS) {
    let local_k = chunk / quads;
    let col = chunk % quads;
    let candidate = first_k + local_k;
    var words = uint4(0);
    if (candidate < candidate_blocks) {
      let slot = block_score_key_slot(
        candidate, cached_blocks, cached_block_row, compression_ratio, prefix_tokens, is_trie
      );
      words = load_aligned<uint4, 16>(key_codes, slot * HEAD_DIM + 16u * col);
    }
    Shared.keys[local_k * row_quads + col] = words;
  }
  if (tid < BLOCK_SCORE_KEYS) {
    let candidate = first_k + tid;
    var k_scale = 0.0;
    if (candidate < candidate_blocks) {
      let slot = block_score_key_slot(
        candidate, cached_blocks, cached_block_row, compression_ratio, prefix_tokens, is_trie
      );
      k_scale = key_scales[slot].toFloat();
    }
    Shared.key_scales[tid] = k_scale;
  }

  let q_local = tid / BLOCK_SCORE_KEYS;
  let k_local = tid % BLOCK_SCORE_KEYS;
  let q_row = first_q + q_local;
  let key = first_k + k_local;
  var head_sum = 0.0;

  for (uint head = 0u; head < num_heads; head++) {
    GroupMemoryBarrierWithGroupSync();
    let head_rows = head * query_rows + first_row;
    for (uint chunk = tid; chunk < BLOCK_SCORE_QUERIES * quads; chunk += BLOCK_SCORE_THREADS) {
      let local_q = chunk / quads;
      let col = chunk % quads;
      var words = uint4(0);
      if (first_q + local_q < row_count) {
        words = load_aligned<uint4, 16>(query_codes, (head_rows + first_q + local_q) * HEAD_DIM + 16u * col);
      }
      Shared.queries[local_q * row_quads + col] = words;
    }
    if (tid < BLOCK_SCORE_QUERIES) {
      var q_scale = 0.0;
      if (first_q + tid < row_count) {
        q_scale = query_scales[head_rows + first_q + tid].toFloat();
      }
      Shared.query_scales[tid] = q_scale;
    }
    GroupMemoryBarrierWithGroupSync();

    var dot = 0;
    for (uint quad = 0u; quad < quads; quad++) {
      let q_words = Shared.queries[q_local * row_quads + quad];
      let k_words = Shared.keys[k_local * row_quads + quad];
      dot += dot_i8x4(q_words.x, k_words.x) + dot_i8x4(q_words.y, k_words.y) + dot_i8x4(q_words.z, k_words.z) +
             dot_i8x4(q_words.w, k_words.w);
    }
    head_sum += max(Shared.query_scales[q_local] * float(dot), 0.0);
  }

  if (q_row < row_count && key < candidate_blocks) {
    var visible = key < (prefix_tokens + first_row + q_row + 1u) / compression_ratio;
    if (is_trie && key >= cached_blocks) {
      let node = trie[key - cached_blocks];
      let query = first_row + q_row;
      visible = (prefix_tokens + node.height + 1u) % compression_ratio == 0u && query >= node.trie_start &&
                query <= node.trie_end;
    }
    scores[q_row * candidate_blocks + key] =
      bf16.fromFloat(visible ? head_sum * Shared.key_scales[k_local] : NEGATIVE_INFINITY);
  }
}
