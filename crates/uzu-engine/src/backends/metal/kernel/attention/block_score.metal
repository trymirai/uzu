#include <metal_stdlib>
#include "../common/defines.h"
#include "../common/dsl.h"
#include "../common/thread_context.h"
#include "../common/mega.h"
#include "block_score.h"

#define THREADS_PER_TG 256

UZU_CONST uint NUM_SIMDGROUPS = THREADS_PER_TG / METAL_SIMD_SIZE;

template <uint NUM_HEADS, uint HEAD_DIM, bool USE_MXU>
VARIANTS(NUM_HEADS, 4)
VARIANTS(HEAD_DIM, 128)
VARIANTS(USE_MXU, false, true)
KERNEL(AttentionBlockScore)(
    const device int8_t* query_codes,
    const device bfloat* query_scales,
    const device int8_t* key_codes,
    const device bfloat* key_scales,
    device half* scores,
    const constant uint& first_row,
    const constant uint& row_count,
    const constant uint& query_rows,
    const constant uint& prefix_tokens,
    const constant uint& cached_block_row,
    const constant uint& rows_per_group,
    const constant uint& blocks_per_group,
    const constant uint& candidate_blocks,
    device uint* selected OPTIONAL(has_selection),
    device atomic_uint* arrivals OPTIONAL(has_selection),
    device atomic_uint* row_histograms OPTIONAL(has_selection),
    const constant uint& blocks_per_query OPTIONAL(has_selection),
    const constant uint& max_selectors OPTIONAL(has_selection),
    const device uzu::trie::TrieNode* trie OPTIONAL(is_trie),
    const uint compression_ratio SPECIALIZE,
    const bool is_trie SPECIALIZE,
    const bool has_selection SPECIALIZE,
    threadgroup uint histogram_words OPTIONAL(has_selection)[2048],
    threadgroup uint simdgroup_totals[2 * NUM_SIMDGROUPS],
    threadgroup uint chosen[2],
    threadgroup uint& arrival,
    const ThreadContext thread_context,
    const uint row_group_index GROUPS(row_count.div_ceil(rows_per_group)),
    const uint block_group_index GROUPS(candidate_blocks.div_ceil(blocks_per_group)),
    const uint thread_index THREADS(THREADS_PER_TG)
) {
  score_block_group<NUM_HEADS, HEAD_DIM, USE_MXU, NUM_SIMDGROUPS>(
      query_codes,
      query_scales,
      key_codes,
      key_scales,
      scores,
      first_row,
      row_count,
      query_rows,
      prefix_tokens,
      cached_block_row,
      rows_per_group,
      blocks_per_group,
      candidate_blocks,
      trie,
      compression_ratio,
      is_trie,
      has_selection,
      row_group_index,
      block_group_index,
      thread_context.simdgroup_index,
      thread_context.simd_lane_id
  );

  if (!has_selection)
    return;
  threadgroup atomic_uint* histograms = reinterpret_cast<threadgroup atomic_uint*>(histogram_words);
  // Each block group adds its keys to the rows' high-byte histograms; the last one of a row group to finish selects.
  threadgroup_barrier(mem_flags::mem_device);
  const uint row_start = row_group_index * rows_per_group;
  const uint row_end = min(row_start + rows_per_group, row_count);
  add_to_row_histograms<NUM_SIMDGROUPS>(
      scores,
      row_histograms,
      histograms,
      row_start,
      row_end,
      block_group_index,
      blocks_per_group,
      candidate_blocks,
      thread_context.simdgroup_index,
      thread_context.simd_lane_id
  );
  threadgroup_barrier(mem_flags::mem_device);
  if (thread_index == 0)
    arrival = atomic_fetch_add_explicit(&arrivals[row_group_index], 1u, memory_order_acq_rel, mem_flags::mem_device);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // The last block groups to arrive select, one row each in turn, after every block group of the row group arrived.
  const uint block_groups = div_ceil(candidate_blocks, blocks_per_group);
  const uint selectors = min(min(block_groups, row_end - row_start), max_selectors);
  const uint selector = block_groups - 1 - arrival;
  if (selector >= selectors)
    return;
  if (selector == 0)
    threadgroup_barrier(mem_flags::mem_device);
  else
    grid_wait(&arrivals[row_group_index], block_groups, thread_context.simdgroup_index, thread_context.simd_lane_id);
  const SelectCtx select{
      histograms,
      simdgroup_totals,
      chosen,
      thread_index,
      thread_context.simdgroup_index,
      thread_context.simd_lane_id
  };
  for (uint row = row_start + selector; row < row_end; row += selectors)
    select_row<THREADS_PER_TG>(
        select,
        reinterpret_cast<const coherent(device) device half*>(scores) + size_t(row) * candidate_blocks,
        row_histograms + row * SELECT_BUCKETS,
        candidate_blocks,
        blocks_per_query,
        selected + size_t(row) * blocks_per_query
    );
}
