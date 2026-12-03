import definitions;
import generated.trie;

[[Kernel]]
[[Precondition("encode", "compression_ratio > 0")]]
func PrepareDraftBlocks(
  [[Optional("has_trie")]] Ptr<TrieNode, Access.Read> trie,
  Ptr<int, Access.ReadWrite> block_token_rows,
  uint node_count,
  uint prefix_tokens,
  uint compression_ratio,
  [[Groups("node_count.div_ceil(128)")]] uint group_index,
  [[Threads("128")]] uint thread_index,
  [[Specialize]] bool has_trie,
) {
  let node_index = group_index * 128u + thread_index;
  if (node_index >= node_count) {
    return;
  }

  let height = has_trie ? trie[node_index].height : node_index;
  var ancestor_index = int(node_index);
  var token_position = int(prefix_tokens + height);
  for (int block_offset = int(compression_ratio) - 1; block_offset >= 0; --block_offset, --token_position) {
    var token_row = max(token_position, -1);
    if (has_trie && token_position >= int(prefix_tokens)) {
      token_row = int(prefix_tokens) + ancestor_index;
      ancestor_index = trie[uint(ancestor_index)].parent;
    }
    block_token_rows[node_index * compression_ratio + uint(block_offset)] = token_row;
  }
}
