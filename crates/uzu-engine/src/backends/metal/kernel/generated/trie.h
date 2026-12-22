// Auto-generated from gpu_types/trie - do not edit manually
#pragma once

#include <metal_stdlib>
using namespace metal;

namespace uzu::trie {
typedef struct {
  uint32_t trie_start;
  uint32_t trie_end;
  uint32_t height;
  int32_t parent;
  float acceptance_probability;
} TrieNode;
} // namespace uzu::trie
