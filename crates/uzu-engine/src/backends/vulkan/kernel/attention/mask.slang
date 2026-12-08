import definitions;
import generated.kv_layout;
import generated.ring;
import generated.trie;

public struct AttentionMask {
  RingParams ring_params;
  Ptr<TrieNode, Access.Read> trie;
  uint sliding_window_size;
  public uint prefix_length;
  uint suffix_position;
  bool is_kv_cache_ring;
  bool is_causal;
  bool is_trie;
  bool is_sliding_window;

  public __init(
    uint sequence_length,
    uint suffix_length,
    RingParams ring_params,
    Ptr<TrieNode, Access.Read> trie,
    uint sliding_window_size,
    bool is_kv_cache_ring,
    bool is_causal,
    bool is_trie,
    bool is_sliding_window
  ) {
    this.ring_params = ring_params;
    this.trie = trie;
    this.sliding_window_size = sliding_window_size;
    this.prefix_length = sequence_length - suffix_length;
    this.suffix_position = is_kv_cache_ring ? ring_params.ring_length : prefix_length;
    this.is_kv_cache_ring = is_kv_cache_ring;
    this.is_causal = is_causal;
    this.is_trie = is_trie;
    this.is_sliding_window = is_sliding_window;
  }

  public uint query_position(uint query) {
    return suffix_position + (is_trie ? trie[query].height : query);
  }

  // In the frame of `query_position`.
  public uint key_position(uint key) {
    if (key >= prefix_length) {
      let in_suffix = key - prefix_length;
      return suffix_position + (is_trie ? trie[in_suffix].height : in_suffix);
    }
    return is_kv_cache_ring ? (prefix_length + key - ring_params.ring_offset) % prefix_length : key;
  }

  public bool admits(uint key, uint query, uint query_position) {
    if (!is_trie && !is_kv_cache_ring && !is_sliding_window) {
      return !is_causal || key <= prefix_length + query;
    }
    var use_key = true;
    let key_position = key_position(key);
    if (key >= prefix_length) {
      let in_suffix = key - prefix_length;
      if (is_causal) {
        if (is_trie) {
          let node = trie[in_suffix];
          use_key = query >= node.trie_start && query <= node.trie_end;
        } else {
          use_key = in_suffix <= query;
        }
      }
    } else if (is_kv_cache_ring) {
      use_key = key_position < ring_params.ring_length;
    }
    if (is_sliding_window) {
      if (is_causal) {
        use_key = use_key && key_position <= query_position && query_position - key_position < sliding_window_size;
      } else if (key_position <= query_position) {
        use_key = use_key && query_position - key_position <= sliding_window_size / 2;
      } else {
        use_key = use_key && key_position - query_position <= sliding_window_size / 2;
      }
    }
    return use_key;
  }
}

// The logit `relative_logits` adds for `query_position` attending to a key at `key_position`.
public float relative_bias(
  Ptr<bf16, Access.Read> relative_logits,
  uint relative_extent,
  uint token,
  uint head,
  uint num_heads,
  uint query_position,
  uint key_position
) {
  // Keys after the query wrap to huge distances.
  let distance = query_position - key_position;
  return distance < relative_extent ? relative_logits[(token * num_heads + head) * relative_extent + distance].toFloat()
                                    : 0.0;
}
public struct SparseKeys {
  Ptr<int, Access.Read> selected_blocks;
  Ptr<TrieNode, Access.Read> trie;
  uint blocks_per_query;
  uint compression_ratio;
  uint block_keys;
  uint contiguous_blocks;
  uint prefix_length;
  uint suffix_length;
  uint query;
  uint partial_count;
  uint block_ids_offset;
  uint draft_rows_offset;
  uint partial_offset;
  bool is_trie;

  public __init(
    Ptr<int, Access.Read> selected_blocks,
    uint blocks_per_query,
    uint compression_ratio,
    Ptr<TrieNode, Access.Read> trie,
    uint suffix_length,
    uint prefix_length,
    uint query,
    bool is_trie,
    bool enabled
  ) {
    this.selected_blocks = selected_blocks;
    this.trie = trie;
    this.blocks_per_query = blocks_per_query;
    this.compression_ratio = compression_ratio;
    this.block_keys = blocks_per_query * compression_ratio;
    this.prefix_length = prefix_length;
    this.suffix_length = suffix_length;
    this.query = query;
    this.is_trie = is_trie;
    if (enabled) {
      let ratio = max(compression_ratio, 1u);
      let tokens = prefix_length + (is_trie ? trie[query].height : query) + 1u;
      this.contiguous_blocks = (is_trie ? prefix_length : tokens) / ratio;
      this.partial_count = tokens % ratio;
      this.block_ids_offset = query * blocks_per_query;
      this.draft_rows_offset = suffix_length * blocks_per_query;
      this.partial_offset = this.draft_rows_offset + query * ratio + ratio - this.partial_count;
    } else {
      this.contiguous_blocks = 0u;
      this.partial_count = 0u;
      this.block_ids_offset = 0u;
      this.draft_rows_offset = 0u;
      this.partial_offset = 0u;
    }
  }

  public uint key_count() {
    return block_keys + partial_count;
  }

  public uint slot(uint key) {
    let ratio = max(compression_ratio, 1u);
    if (key < block_keys) {
      let block = uint(selected_blocks[block_ids_offset + key / ratio]);
      if (block < contiguous_blocks) {
        return block * ratio + key % ratio;
      }
      if (is_trie && block >= contiguous_blocks && block - contiguous_blocks < suffix_length) {
        let node_index = block - contiguous_blocks;
        let node = trie[node_index];
        if ((prefix_length + node.height + 1u) % ratio == 0u && query >= node.trie_start && query <= node.trie_end) {
          return uint(selected_blocks[draft_rows_offset + node_index * ratio + key % ratio]);
        }
      }
      return uint(NO_KEY_SLOT);
    }
    if (key - block_keys < partial_count) {
      return uint(selected_blocks[partial_offset + (key - block_keys)]);
    }
    return uint(NO_KEY_SLOT);
  }
}
