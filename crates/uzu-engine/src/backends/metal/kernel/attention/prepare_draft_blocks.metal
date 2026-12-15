#include <metal_stdlib>
#include "../common/defines.h"
#include "../common/dsl.h"
#include "../common/mega.h"
#include "../generated/attention.h"
#include "../generated/trie.h"

using uzu::attention::PREPARE_DRAFT_BLOCKS_THREADS;

KERNEL(PrepareDraftBlocks)(
    const device uzu::trie::TrieNode* trie OPTIONAL(has_trie),
    device int* block_token_rows,
    const constant uint& node_count,
    const constant uint& prefix_tokens,
    const constant uint& compression_ratio,
    // Counts the threadgroups that have stored their rows.
    device atomic_uint* completion OPTIONAL(publish_completion),
    const bool has_trie SPECIALIZE,
    const bool publish_completion SPECIALIZE,
    const uint group_index GROUPS(node_count.div_ceil(PREPARE_DRAFT_BLOCKS_THREADS)),
    const uint thread_index THREADS(PREPARE_DRAFT_BLOCKS_THREADS)
) {
  const uint node_index = group_index * PREPARE_DRAFT_BLOCKS_THREADS + thread_index;
  if (node_index < node_count) {
    const uint height = has_trie ? trie[node_index].height : node_index;

    int ancestor_index = int(node_index);
    int token_position = int(prefix_tokens + height);
    for (int block_offset = int(compression_ratio) - 1; block_offset >= 0; --block_offset, --token_position) {
      int token_row = max(token_position, -1);
      if (has_trie && token_position >= int(prefix_tokens)) {
        token_row = int(prefix_tokens) + ancestor_index;
        ancestor_index = trie[ancestor_index].parent;
      }
      block_token_rows[node_index * compression_ratio + uint(block_offset)] = token_row;
    }
  }

  if (publish_completion) {
    threadgroup_publish(completion, thread_index == 0);
  }
}
