#include <metal_stdlib>
#include "../common/defines.h"
#include "../common/dsl.h"
#include "../common/integral_constant.h"
#include "../common/mega.h"
#include "../common/thread_context.h"
#include "../generated/attention.h"
#include "../generated/ring.h"
#include "../generated/trie.h"
#include "block_score.h"
#include "matrix_layout.h"
#include "matrix_mxu.h"
#include "prepare.h"
#include "rotated_output.h"

using namespace metal;

#define SPARSE_LAYER_THREADS 128

UZU_CONST uint SPARSE_LAYER_SIMDGROUPS = SPARSE_LAYER_THREADS / METAL_SIMD_SIZE;
using uzu::attention::COUNTER_STRIDE;
using uzu::attention::SparseLayerStage;

constant uzu::ring::RingParams NO_RING = {};
constant uint NO_WINDOW = 0;

// One sparse attention layer as a task graph: the indexer prepare, block scores with exact top-k selection, the
// attention prepare (both one simdgroup per token and head), the attention splits, then one merge per (row, head).
// Threadgroups claim tickets in launch order; `schedule` maps tickets to tasks as (stage, first task, task count)
// segments in a topological order. Without `select_chunks` the last block groups of a row group to arrive select its
// rows, as AttentionBlockScore does; with it, a count and a write task per (row, chunk) of its candidates select.
template <uint INDEX_HEADS, uint INDEX_HEAD_DIM, uint HEAD_DIM>
VARIANTS(INDEX_HEADS, 4)
VARIANTS(INDEX_HEAD_DIM, 128)
VARIANTS(HEAD_DIM, 256)
KERNEL(AttentionSparseLayer)(
    device int8_t* index_key_codes,
    device bfloat* index_key_scales,
    device bfloat* raw_keys,
    device uint* raw_rope_coordinates OPTIONAL(rope_kind == RoPEKind::ContiguousGrid || rope_kind == RoPEKind::InterleavedGrid),
    const device float* index_query_norm_scales OPTIONAL(index_has_query_norm_scales),
    const device float* index_key_norm_scales OPTIONAL(index_has_key_norm_scales),
    const constant uzu::qkv_norm::QKVNormParams& index_norm_params,
    device int* selected_blocks,
    // Scores, indexer queries and split partials, at the layer's offsets.
    device uchar* workspace,
    const device bfloat* qkvg,
    device int8_t* query_codes,
    device bfloat* query_scales,
    device int8_t* key_codes,
    device bfloat* key_scales,
    device uchar* value_codes,
    device bfloat* value_scales,
    const device float* rope_inverse_frequencies OPTIONAL(rope_kind != RoPEKind::None),
    const device float* query_norm_scales OPTIONAL(has_query_norm_scales),
    const device float* key_norm_scales OPTIONAL(has_key_norm_scales),
    const device float* value_norm_scales OPTIONAL(has_value_norm_scales),
    const constant uzu::qkv_norm::QKVNormParams& norm_params,
    const constant uzu::rope::RoPEGridParams& rope_grid OPTIONAL(rope_kind == RoPEKind::ContiguousGrid || rope_kind == RoPEKind::InterleavedGrid),
    const device uzu::trie::TrieNode* trie OPTIONAL(is_trie),
    device bfloat* output,
    const device bfloat* sinks OPTIONAL(has_sinks),
    const constant uzu::attention::AttnParams& params,
    const constant uzu::attention::SparseLayerParams& layer,
    const constant uint* schedule,
    const constant uint& tasks,
    // Zeroed: the counters, then one high-byte histogram per row.
    device atomic_uint* counters,
    // The arrivals of the projection and of the draft rows, then the number of them to wait for.
    device atomic_uint* projection_done OPTIONAL(inputs_in_flight),
    const bool is_trie SPECIALIZE,
    const bool partial_first SPECIALIZE,
    const uint compression_ratio SPECIALIZE,
    const bool skip_padding SPECIALIZE,
    const bool narrow_tile SPECIALIZE,
    const bool narrow_score SPECIALIZE,
    const uint32_t num_kv_heads SPECIALIZE,
    const bool has_gate SPECIALIZE,
    const bool has_sinks SPECIALIZE,
    const RoPEKind rope_kind SPECIALIZE,
    const uint32_t backend_opaque_layout SPECIALIZE,
    const bool has_query_norm_scales SPECIALIZE,
    const bool has_key_norm_scales SPECIALIZE,
    const bool has_value_norm_scales SPECIALIZE,
    const bool inputs_in_flight SPECIALIZE,
    const bool index_has_query_norm_scales SPECIALIZE,
    const bool index_has_key_norm_scales SPECIALIZE,
    threadgroup float probability_exchange[AttentionMatrixScratch<HEAD_DIM, true, SPARSE_LAYER_SIMDGROUPS, true>::EXCHANGE_FLOATS],
    threadgroup uint4 tile_scratch[AttentionMatrixScratch<HEAD_DIM, true, SPARSE_LAYER_SIMDGROUPS, true>::TILE_SCRATCH_VECTORS],
    threadgroup uint2 row_windows[AttentionMatrixScratch<HEAD_DIM, true, SPARSE_LAYER_SIMDGROUPS, true>::ROW_WINDOWS],
    threadgroup uint claimed[2],
    const ThreadContext thread_context,
    const uint worker GROUPS(tasks),
    const uint thread_index THREADS(SPARSE_LAYER_THREADS)
) {
  const uint simdgroup = thread_context.simdgroup_index;
  const uint lane = thread_context.simd_lane_id;
  const uint rows = params.q_len;
  const uint row_groups = div_ceil(rows, layer.rows_per_group);
  const uint block_groups = div_ceil(layer.candidate_blocks, layer.blocks_per_group);
  device atomic_uint* const next_ticket = counters;
  device atomic_uint* const index_prepared = counters + COUNTER_STRIDE;
  device atomic_uint* const scored = index_prepared + COUNTER_STRIDE;
  device atomic_uint* const selected = scored + row_groups * COUNTER_STRIDE;
  device atomic_uint* const attended = selected + rows * COUNTER_STRIDE;
  device atomic_uint* const prepared = attended + rows * num_kv_heads * COUNTER_STRIDE;
  device atomic_uint* const counted = prepared + COUNTER_STRIDE;
  device atomic_uint* const row_histograms = counted + rows * COUNTER_STRIDE;
  const auto publish = [&](device atomic_uint* done) { threadgroup_publish(done, thread_index == 0); };
  const auto wait_for = [&](device atomic_uint* done, uint count) { grid_wait(done, count, simdgroup, lane); };
  // The projection of qkvg and the draft rows are stored by dispatches that may still be running.
  const auto wait_for_inputs = [&]() {
    if (inputs_in_flight)
      wait_for(projection_done, atomic_load_explicit(projection_done + 1, memory_order_relaxed));
  };
  const device bfloat* const gate = qkvg + layer.gate_input_offset;
  device half* const scores = reinterpret_cast<device half*>(workspace + layer.scores_offset);
  device int8_t* const index_query_codes = reinterpret_cast<device int8_t*>(workspace + layer.index_query_codes_offset);
  device bfloat* const index_query_scales =
      reinterpret_cast<device bfloat*>(workspace + layer.index_query_scales_offset);
  device bfloat* const partial_values = reinterpret_cast<device bfloat*>(workspace + layer.partial_values_offset);
  device float* const partial_maxima = reinterpret_cast<device float*>(workspace + layer.partial_maxima_offset);
  device float* const partial_denominators =
      reinterpret_cast<device float*>(workspace + layer.partial_denominators_offset);
  device uint* const chunk_histograms = reinterpret_cast<device uint*>(workspace + layer.select_chunks_offset);
  // Scores and selection share the query staging; Matrix rewrites it.
  threadgroup atomic_uint* const histograms = reinterpret_cast<threadgroup atomic_uint*>(tile_scratch);
  threadgroup uint* const simdgroup_totals = reinterpret_cast<threadgroup uint*>(probability_exchange);
  threadgroup uint* const chosen = simdgroup_totals + 2 * SPARSE_LAYER_SIMDGROUPS;
  const SelectCtx selection{histograms, simdgroup_totals, chosen, thread_index, simdgroup, lane};

  // Each threadgroup runs one task: the next ticket, claimed once it is running, decoded into (stage, task).
  if (thread_index == 0) {
    uint ticket = atomic_fetch_add_explicit(next_ticket, 1u, memory_order_relaxed);
    uint segment = 0;
    while (ticket >= schedule[3 * segment + 2]) {
      ticket -= schedule[3 * segment + 2];
      ++segment;
    }
    claimed[0] = schedule[3 * segment];
    claimed[1] = schedule[3 * segment + 1] + ticket;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint task = claimed[1];
  switch (SparseLayerStage(claimed[0])) {
  case SparseLayerStage::IndexPrepare: {
    wait_for_inputs();
    // Index queries, then one pooled key per token.
    const uint heads = INDEX_HEADS + 1;
    const uint prepare_row = task * SPARSE_LAYER_SIMDGROUPS + simdgroup;
    if (prepare_row < rows * heads)
      prepare_head<bfloat, INDEX_HEAD_DIM, true>(
          qkvg + layer.index_input_offset,
          index_query_codes,
          index_query_scales,
          index_key_codes,
          index_key_scales,
          nullptr,
          nullptr,
          rope_inverse_frequencies,
          index_query_norm_scales,
          index_key_norm_scales,
          nullptr,
          selected_blocks + rows * layer.blocks_per_query,
          raw_keys,
          index_norm_params,
          INDEX_HEADS,
          layer.rope_dim,
          layer.rope_scale,
          layer.rope_position_offset,
          rope_grid,
          0,
          layer.input_row_stride,
          rows,
          rows * INDEX_HEADS,
          layer.prefix_tokens,
          trie,
          raw_rope_coordinates,
          rope_kind,
          1,
          0,
          true,
          true,
          index_has_query_norm_scales,
          index_has_key_norm_scales,
          false,
          true,
          compression_ratio,
          is_trie,
          reinterpret_cast<threadgroup float*>(tile_scratch) + simdgroup * INDEX_HEAD_DIM,
          prepare_row / heads,
          prepare_row % heads,
          lane
      );
    publish(index_prepared);
    break;
  }
  case SparseLayerStage::Score: {
    wait_for(index_prepared, layer.index_prepare_tasks);
    const uint row_group = task / block_groups;
    const uint block_group = task % block_groups;
    const uint row_start = row_group * layer.rows_per_group;
    const uint row_end = min(row_start + layer.rows_per_group, rows);
    score_block_group_tile<INDEX_HEADS, INDEX_HEAD_DIM, true, SPARSE_LAYER_SIMDGROUPS>(
        narrow_score,
        index_query_codes,
        index_query_scales,
        index_key_codes,
        index_key_scales,
        scores + size_t(row_start) * layer.candidate_blocks,
        row_start,
        row_end - row_start,
        rows,
        layer.prefix_tokens,
        layer.cached_block_row,
        narrow_score ? MxuFragmentOps<true, true>::FRAGMENT_ROWS : MxuFragmentOps<>::FRAGMENT_ROWS,
        layer.blocks_per_group,
        layer.candidate_blocks,
        trie,
        compression_ratio,
        is_trie,
        true,
        0,
        block_group,
        simdgroup,
        lane
    );
    threadgroup_barrier(mem_flags::mem_device);
    add_to_row_histograms<SPARSE_LAYER_SIMDGROUPS>(
        scores,
        row_histograms,
        histograms,
        row_start,
        row_end,
        block_group,
        layer.blocks_per_group,
        layer.candidate_blocks,
        simdgroup,
        lane
    );
    if (layer.select_chunks != 0) {
      publish(&scored[row_group * COUNTER_STRIDE]);
      break;
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (thread_index == 0)
      claimed[0] = atomic_fetch_add_explicit(
          &scored[row_group * COUNTER_STRIDE],
          1u,
          memory_order_acq_rel,
          mem_flags::mem_device
      );
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint selectors = min(min(block_groups, row_end - row_start), layer.max_selectors);
    const uint selector = block_groups - 1 - claimed[0];
    if (selector >= selectors)
      break;
    if (selector == 0)
      threadgroup_barrier(mem_flags::mem_device);
    else
      wait_for(&scored[row_group * COUNTER_STRIDE], block_groups);
    // First the winners above each row's k-th key's high byte, so the rows' attention can start on them early.
    threadgroup uint* const saved = reinterpret_cast<threadgroup uint*>(tile_scratch) + SELECT_BUCKETS;
    const auto select = [&](auto phase, uint row, uint i) {
      select_row<SPARSE_LAYER_THREADS, decltype(phase)::value>(
          selection,
          reinterpret_cast<const coherent(device) device half*>(scores) + size_t(row) * layer.candidate_blocks,
          row_histograms + row * SELECT_BUCKETS,
          layer.candidate_blocks,
          layer.blocks_per_query,
          reinterpret_cast<device uint*>(selected_blocks) + size_t(row) * layer.blocks_per_query,
          decltype(phase)::value == SELECT_CERTAIN ? &selected[row * COUNTER_STRIDE] : nullptr,
          saved + 2 * i
      );
    };
    for (uint row = row_start + selector, i = 0; row < row_end; row += selectors, ++i)
      select(uzu::integral_constant<uint, SELECT_CERTAIN>(), row, i);
    for (uint row = row_start + selector, i = 0; row < row_end; row += selectors, ++i) {
      select(uzu::integral_constant<uint, SELECT_REST>(), row, i);
      publish(&selected[row * COUNTER_STRIDE]);
    }
    break;
  }
  case SparseLayerStage::Prepare: {
    wait_for_inputs();
    const uint num_q_heads = params.gqa_factor * num_kv_heads;
    const uint heads = num_q_heads + 2 * num_kv_heads;
    const uint prepare_row = task * SPARSE_LAYER_SIMDGROUPS + simdgroup;
    if (prepare_row < rows * heads)
      prepare_head<bfloat, HEAD_DIM>(
          qkvg,
          query_codes,
          query_scales,
          key_codes,
          key_scales,
          value_codes,
          value_scales,
          rope_inverse_frequencies,
          query_norm_scales,
          key_norm_scales,
          value_norm_scales,
          nullptr,
          nullptr,
          norm_params,
          num_q_heads,
          layer.rope_dim,
          layer.rope_scale,
          layer.rope_position_offset,
          rope_grid,
          params.q_off,
          layer.input_row_stride,
          rows,
          params.gqa_factor * rows,
          0,
          trie,
          nullptr,
          rope_kind,
          num_kv_heads,
          backend_opaque_layout,
          true,
          true,
          has_query_norm_scales,
          has_key_norm_scales,
          has_value_norm_scales,
          false,
          compression_ratio,
          is_trie,
          nullptr,
          prepare_row / heads,
          prepare_row % heads,
          lane
      );
    publish(prepared);
    break;
  }
  case SparseLayerStage::Matrix: {
    // Tasks of a row are contiguous: (row, kv head, split).
    const uint row = task / (num_kv_heads * layer.num_splits);
    const uint kv_head = task / layer.num_splits % num_kv_heads;
    const uint split = task % layer.num_splits;
    wait_for_inputs();
    wait_for(prepared, layer.prepare_tasks);
    uint published = 0;
    attention_matrix_mxu_tile<bfloat, HEAD_DIM, SPARSE_LAYER_SIMDGROUPS, true>(
        narrow_tile,
        query_codes,
        query_scales,
        key_codes,
        key_scales,
        value_codes,
        value_scales,
        trie,
        NO_RING,
        NO_WINDOW,
        false,
        false,
        false,
        partial_values,
        partial_maxima,
        partial_denominators,
        nullptr,
        nullptr,
        0,
        nullptr,
        params,
        rows,
        layer.num_splits,
        0,
        rows,
        false,
        is_trie,
        true,
        false,
        false,
        reinterpret_cast<const coherent(device) device int*>(selected_blocks),
        layer.blocks_per_query,
        compression_ratio,
        skip_padding,
        num_kv_heads,
        probability_exchange,
        row_windows,
        tile_scratch,
        thread_context,
        split * rows + row,
        kv_head,
        partial_first,
        [&](uint block_ids_end) {
          // `published` is one more than the number of block ids that can be read: 0, then one more than the winners
          // above the k-th key's high byte (counted in the next word), then all.
          while (block_ids_end >= published) {
            const bool first = published == 0;
            wait_for(&selected[row * COUNTER_STRIDE], first ? max(layer.select_chunks, 1u) : 2);
            published = !first || layer.select_chunks != 0
                            ? UINT_MAX
                            : atomic_load_explicit(&selected[row * COUNTER_STRIDE + 1], memory_order_relaxed) + 1;
          }
        }
    );
    publish(&attended[(row * num_kv_heads + kv_head) * COUNTER_STRIDE]);
    break;
  }
  case SparseLayerStage::SelectCount: {
    const uint row = task / layer.select_chunks;
    const uint chunk = task % layer.select_chunks;
    wait_for(&scored[row / layer.rows_per_group * COUNTER_STRIDE], block_groups);
    select_chunk_count<SPARSE_LAYER_THREADS>(
        selection,
        reinterpret_cast<const coherent(device) device half*>(scores) + size_t(row) * layer.candidate_blocks,
        row_histograms + row * SELECT_BUCKETS,
        layer.candidate_blocks,
        layer.blocks_per_query,
        chunk,
        chunk_histograms + task * SELECT_CHUNK_WORDS
    );
    publish(&counted[row * COUNTER_STRIDE]);
    break;
  }
  case SparseLayerStage::SelectWrite: {
    const uint row = task / layer.select_chunks;
    const uint chunk = task % layer.select_chunks;
    wait_for(&counted[row * COUNTER_STRIDE], layer.select_chunks);
    select_chunk_write<SPARSE_LAYER_THREADS>(
        selection,
        reinterpret_cast<const coherent(device) device half*>(scores) + size_t(row) * layer.candidate_blocks,
        row_histograms + row * SELECT_BUCKETS,
        layer.candidate_blocks,
        layer.blocks_per_query,
        chunk,
        layer.select_chunks,
        chunk_histograms + row * layer.select_chunks * SELECT_CHUNK_WORDS,
        reinterpret_cast<device uint*>(selected_blocks) + size_t(row) * layer.blocks_per_query
    );
    publish(&selected[row * COUNTER_STRIDE]);
    break;
  }
  case SparseLayerStage::Combine: {
    // Tasks of a row are contiguous: (row, kv head, head in group).
    const uint row = task / (num_kv_heads * params.gqa_factor);
    const uint kv_head = task / params.gqa_factor % num_kv_heads;
    const uint grouped_row = task % params.gqa_factor * rows + row;
    float gate_values[HEAD_DIM / METAL_SIMD_SIZE] = {};
    if (has_gate) {
      wait_for_inputs();
      load_gate_values<bfloat, HEAD_DIM>(
          gate,
          params,
          layer.gate_row_stride,
          kv_head,
          grouped_row,
          thread_index,
          gate_values
      );
    }
    wait_for(&attended[(row * num_kv_heads + kv_head) * COUNTER_STRIDE], layer.num_splits);
    combine_row_splits<bfloat, HEAD_DIM, SPARSE_LAYER_THREADS>(
        reinterpret_cast<const coherent(device) device bfloat*>(partial_values),
        reinterpret_cast<const coherent(device) device float*>(partial_maxima),
        reinterpret_cast<const coherent(device) device float*>(partial_denominators),
        output,
        sinks,
        params,
        layer.padded_rows,
        num_kv_heads,
        layer.num_splits,
        has_gate,
        has_sinks,
        probability_exchange,
        grouped_row,
        kv_head,
        thread_index,
        gate_values
    );
    break;
  }
  }
}
