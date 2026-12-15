#pragma once

#include <metal_stdlib>
#include "../common/defines.h"
#include "../common/integral_constant.h"
#include "../common/mega.h"
#include "../common/top_k.h"
#include "../matmul/common/fragment.h"
#include "../matmul/common/mxu_fragment/ops.h"
#include "../matmul/common/simdgroup_fragment_ops.h"
#include "kv_layout.h"
#include "../generated/attention.h"
#include "../generated/trie.h"

using namespace metal;
using namespace uzu::matmul;
namespace kv_layout = uzu::kv_layout;

using uzu::attention::SELECT_BUCKETS;
using uzu::attention::SELECT_CHUNK_COLUMNS;
using uzu::attention::SELECT_CHUNK_WORDS;
UZU_CONST uint SELECT_VECTOR = 8;

// The threadgroup scratch and thread indices of the selection helpers.
struct SelectCtx {
  threadgroup atomic_uint* histogram;
  threadgroup uint* simdgroup_totals;
  threadgroup uint* chosen;
  uint thread_index, simdgroup, lane;
};

// A row of scores read as 16-bit keys from the 8-aligned start before it.
struct SelectKeys {
  uint leading;
  const coherent(device) device ushort* aligned;
  uint padded;

  METAL_FUNC SelectKeys(const coherent(device) device half* row, uint columns)
      : leading((reinterpret_cast<ulong>(row) / sizeof(half)) % SELECT_VECTOR),
        aligned(reinterpret_cast<const coherent(device) device ushort*>(row) - leading), padded(leading + columns) {}

  // The keys of the SELECT_VECTOR columns at `first`.
  METAL_FUNC void load(uint first, thread uint (&keys)[SELECT_VECTOR], thread bool (&valid)[SELECT_VECTOR]) const {
    if (first >= leading && first + SELECT_VECTOR <= padded) {
      const uint4 words = *reinterpret_cast<const coherent(device) device uint4*>(aligned + first);
      METAL_PRAGMA_UNROLL
      for (uint i = 0; i < SELECT_VECTOR; ++i) {
        keys[i] = top_k_16bit_key(ushort(words[i / 2] >> (16 * (i % 2))));
        valid[i] = true;
      }
    } else {
      METAL_PRAGMA_UNROLL
      for (uint i = 0; i < SELECT_VECTOR; ++i) {
        valid[i] = first + i >= leading && first + i < padded;
        keys[i] = valid[i] ? top_k_16bit_key(aligned[first + i]) : 0;
      }
    }
  }
};

template <uint THREADS>
METAL_FUNC uint2 threadgroup_prefix_sum(uint value, threadgroup uint* simdgroup_totals, uint simdgroup, uint lane) {
  const uint prefix = simd_prefix_exclusive_sum(value);
  if (lane == METAL_SIMD_SIZE - 1)
    simdgroup_totals[simdgroup] = prefix + value;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint before = 0;
  uint total = 0;
  for (uint other = 0; other < THREADS / METAL_SIMD_SIZE; ++other) {
    const uint other_total = simdgroup_totals[other];
    before += other < simdgroup ? other_total : 0;
    total += other_total;
  }
  return uint2(prefix + before, total);
}

// Thread t holds buckets 255 - t * BUCKETS_PER_THREAD downwards, so the prefix over threads counts the larger keys.
template <uint THREADS>
METAL_FUNC uint select_bucket(uint thread_index, uint i) {
  return SELECT_BUCKETS - 1 - thread_index * (SELECT_BUCKETS / THREADS) - i;
}

// The bucket holding the key of rank `rank` (0 = largest) given the threads' counts, loaded by `load_count(bucket)`;
// `rank` becomes the position inside that bucket.
template <uint THREADS, typename LoadCount>
METAL_FUNC uint choose_bucket(SelectCtx ctx, thread uint& rank, LoadCount load_count) {
  uint counts[SELECT_BUCKETS / THREADS];
  uint count = 0;
  METAL_PRAGMA_UNROLL
  for (uint i = 0; i < SELECT_BUCKETS / THREADS; ++i) {
    counts[i] = load_count(select_bucket<THREADS>(ctx.thread_index, i), i);
    count += counts[i];
  }
  uint larger = threadgroup_prefix_sum<THREADS>(count, ctx.simdgroup_totals, ctx.simdgroup, ctx.lane).x;
  METAL_PRAGMA_UNROLL
  for (uint i = 0; i < SELECT_BUCKETS / THREADS; ++i) {
    if (larger <= rank && rank < larger + counts[i]) {
      ctx.chosen[0] = select_bucket<THREADS>(ctx.thread_index, i);
      ctx.chosen[1] = rank - larger;
    }
    larger += counts[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  rank = ctx.chosen[1];
  return ctx.chosen[0];
}

// Zeroes the threadgroup histogram.
template <uint THREADS>
METAL_FUNC void clear_select_histogram(SelectCtx ctx) {
  METAL_PRAGMA_UNROLL
  for (uint i = 0; i < SELECT_BUCKETS / THREADS; ++i)
    atomic_store_explicit(&ctx.histogram[select_bucket<THREADS>(ctx.thread_index, i)], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Writes the winners among the SELECT_VECTOR * THREADS columns at `span`, in column order: slot = winners before.
// `above_before` and `ties_before` count the keys above (and with `BOUNDED` in the high byte of) and equal to the
// threshold before the span, and move past it.
template <uint THREADS, bool BOUNDED = false>
METAL_FUNC void write_span_winners(
    SelectCtx ctx,
    const SelectKeys row,
    uint span,
    uint threshold,
    uint tie_winners,
    thread uint& above_before,
    thread uint& ties_before,
    device uint* row_ids
) {
  const uint first = span + ctx.thread_index * SELECT_VECTOR;
  uint keys[SELECT_VECTOR];
  bool valid[SELECT_VECTOR];
  row.load(first, keys, valid);
  uint thread_counts = 0;
  METAL_PRAGMA_UNROLL
  for (uint i = 0; i < SELECT_VECTOR; ++i)
    thread_counts += valid[i] ? uint(keys[i] > threshold && (!BOUNDED || keys[i] >> 8 == threshold >> 8)) |
                                    uint(keys[i] == threshold) << 16
                              : 0;
  const uint2 prefix_and_total = threadgroup_prefix_sum<THREADS>(
      thread_counts,
      ctx.simdgroup_totals + span / (SELECT_VECTOR * THREADS) % 2 * (THREADS / METAL_SIMD_SIZE),
      ctx.simdgroup,
      ctx.lane
  );
  uint above_slot = above_before + (prefix_and_total.x & 0xffff);
  uint tie_rank = ties_before + (prefix_and_total.x >> 16);
  METAL_PRAGMA_UNROLL
  for (uint i = 0; i < SELECT_VECTOR; ++i) {
    const bool above = valid[i] && keys[i] > threshold && (!BOUNDED || keys[i] >> 8 == threshold >> 8);
    const bool tie = valid[i] && keys[i] == threshold;
    if (above || (tie && tie_rank < tie_winners))
      row_ids[above_slot + min(tie_rank, tie_winners)] = first + i - row.leading;
    above_slot += above;
    tie_rank += tie;
  }
  above_before += prefix_and_total.y & 0xffff;
  ties_before += prefix_and_total.y >> 16;
}

template <uint THREADS>
METAL_FUNC uint select_high_bucket(SelectCtx ctx, device atomic_uint* row_histogram, thread uint& rank) {
  return choose_bucket<THREADS>(ctx, rank, [&](uint bucket, uint) {
    return atomic_load_explicit(&row_histogram[bucket], memory_order_relaxed);
  });
}

// The threadgroup selects a row's top k exactly as unsorted RadixTopKSmall does: two 8-bit radix passes find the k-th
// largest key (the high-byte histogram comes from every block group), then the winners are written in column order,
// ties at that key taken in column order. In the two phases of an early publication the winners above the k-th key's
// high byte (`SELECT_CERTAIN`) are written first and published to `certain_done` (the counter, then their number in the
// next word); the others (`SELECT_REST`, after any number of rows' first phase) follow them. `saved` holds the two
// words of the first phase's result for the second.
UZU_CONST uint SELECT_ALL = 0;
UZU_CONST uint SELECT_CERTAIN = 1;
UZU_CONST uint SELECT_REST = 2;

template <uint THREADS, uint PHASE = SELECT_ALL>
METAL_FUNC void select_row(
    SelectCtx ctx,
    const coherent(device) device half* row_scores,
    device atomic_uint* row_histogram,
    uint columns,
    uint k,
    device uint* row_ids,
    device atomic_uint* certain_done = nullptr,
    threadgroup uint* saved = nullptr
) {
  const SelectKeys row(row_scores, columns);
  constexpr uint SPAN = SELECT_VECTOR * THREADS;
  uint rank = k - 1;
  uint high;
  if (PHASE == SELECT_REST) {
    high = saved[0];
    rank = saved[1];
  } else {
    high = select_high_bucket<THREADS>(ctx, row_histogram, rank);
  }
  if (PHASE == SELECT_CERTAIN && ctx.thread_index == 0) {
    saved[0] = high;
    saved[1] = rank;
  }
  const uint certain = PHASE != SELECT_ALL ? k - 1 - rank : 0;
  uint threshold = high << 8 | SELECT_BUCKETS - 1;
  uint tie_winners = 0;
  uint above_count = certain;
  if (PHASE != SELECT_CERTAIN) {
    clear_select_histogram<THREADS>(ctx);
    for (uint first = ctx.thread_index * SELECT_VECTOR; first < row.padded; first += SPAN) {
      uint keys[SELECT_VECTOR];
      bool valid[SELECT_VECTOR];
      row.load(first, keys, valid);
      METAL_PRAGMA_UNROLL
      for (uint i = 0; i < SELECT_VECTOR; ++i)
        if (valid[i] && keys[i] >> 8 == high)
          atomic_fetch_add_explicit(&ctx.histogram[keys[i] % SELECT_BUCKETS], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threshold = high << 8 | choose_bucket<THREADS>(ctx, rank, [&](uint bucket, uint) {
                  return atomic_load_explicit(&ctx.histogram[bucket], memory_order_relaxed);
                });
    tie_winners = rank + 1;
    above_count = k - tie_winners - certain;
    row_ids += certain;
  }
  uint above_before = 0;
  uint ties_before = 0;
  for (uint span = 0; span < row.padded; span += SPAN) {
    write_span_winners<THREADS, PHASE == SELECT_REST>(
        ctx,
        row,
        span,
        threshold,
        tie_winners,
        above_before,
        ties_before,
        row_ids
    );
    if (above_before == above_count && ties_before >= tie_winners)
      break;
  }
  if (PHASE == SELECT_CERTAIN) {
    if (ctx.thread_index == 0)
      atomic_store_explicit(certain_done + 1, certain, memory_order_relaxed);
    threadgroup_publish(certain_done, ctx.thread_index == 0);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Chunk-parallel form of select_row: independent threadgroups handle SELECT_CHUNK_COLUMNS columns of the row each.
// Every chunk publishes SELECT_CHUNK_WORDS words: its counts by low byte of the keys in the winning high bucket, then
// its number of keys above that bucket.
template <uint THREADS>
METAL_FUNC void select_chunk_count(
    SelectCtx ctx,
    const coherent(device) device half* row_scores,
    device atomic_uint* row_histogram,
    uint columns,
    uint k,
    uint chunk,
    device uint* chunk_histogram
) {
  const SelectKeys row(row_scores, columns);
  constexpr uint SPAN = SELECT_VECTOR * THREADS;
  uint rank = k - 1;
  const uint high = select_high_bucket<THREADS>(ctx, row_histogram, rank);
  clear_select_histogram<THREADS>(ctx);
  uint above = 0;
  for (uint span = chunk * SELECT_CHUNK_COLUMNS; span < min((chunk + 1) * SELECT_CHUNK_COLUMNS, row.padded);
       span += SPAN) {
    uint keys[SELECT_VECTOR];
    bool valid[SELECT_VECTOR];
    row.load(span + ctx.thread_index * SELECT_VECTOR, keys, valid);
    METAL_PRAGMA_UNROLL
    for (uint i = 0; i < SELECT_VECTOR; ++i) {
      if (valid[i] && keys[i] >> 8 == high)
        atomic_fetch_add_explicit(&ctx.histogram[keys[i] % SELECT_BUCKETS], 1u, memory_order_relaxed);
      above += valid[i] && keys[i] >> 8 > high;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint above_total = threadgroup_prefix_sum<THREADS>(above, ctx.simdgroup_totals, ctx.simdgroup, ctx.lane).y;
  METAL_PRAGMA_UNROLL
  for (uint i = 0; i < SELECT_BUCKETS / THREADS; ++i) {
    const uint bucket = select_bucket<THREADS>(ctx.thread_index, i);
    chunk_histogram[bucket] = atomic_load_explicit(&ctx.histogram[bucket], memory_order_relaxed);
  }
  if (ctx.thread_index == 0)
    chunk_histogram[SELECT_BUCKETS] = above_total;
}

// Second step of the chunk-parallel selection, after every chunk of the row counted: the row's threshold and tie
// quota come from the chunks' counts, the chunks before this one give the winners and ties before it, and this chunk
// writes its winners to their final slots.
template <uint THREADS>
METAL_FUNC void select_chunk_write(
    SelectCtx ctx,
    const coherent(device) device half* row_scores,
    device atomic_uint* row_histogram,
    uint columns,
    uint k,
    uint chunk,
    uint chunks,
    const coherent(device) device uint* chunk_histograms,
    device uint* row_ids
) {
  const SelectKeys row(row_scores, columns);
  constexpr uint SPAN = SELECT_VECTOR * THREADS;
  constexpr uint BUCKETS_PER_THREAD = SELECT_BUCKETS / THREADS;
  uint rank = k - 1;
  const uint high = select_high_bucket<THREADS>(ctx, row_histogram, rank);
  uint totals[BUCKETS_PER_THREAD] = {};
  uint before[BUCKETS_PER_THREAD] = {};
  for (uint other = 0; other < chunks; ++other) {
    METAL_PRAGMA_UNROLL
    for (uint i = 0; i < BUCKETS_PER_THREAD; ++i) {
      const uint count = chunk_histograms[other * SELECT_CHUNK_WORDS + select_bucket<THREADS>(ctx.thread_index, i)];
      totals[i] += count;
      before[i] += other < chunk ? count : 0;
    }
  }
  if (ctx.thread_index == 0) {
    atomic_store_explicit(&ctx.histogram[0], 0u, memory_order_relaxed);
    atomic_store_explicit(&ctx.histogram[1], 0u, memory_order_relaxed);
  }
  const uint low = choose_bucket<THREADS>(ctx, rank, [&](uint, uint i) { return totals[i]; });
  uint above_part = 0;
  uint ties_part = 0;
  METAL_PRAGMA_UNROLL
  for (uint i = 0; i < BUCKETS_PER_THREAD; ++i) {
    const uint bucket = select_bucket<THREADS>(ctx.thread_index, i);
    above_part += bucket > low ? before[i] : 0;
    ties_part += bucket == low ? before[i] : 0;
  }
  for (uint other = ctx.thread_index; other < chunk; other += THREADS)
    above_part += chunk_histograms[other * SELECT_CHUNK_WORDS + SELECT_BUCKETS];
  atomic_fetch_add_explicit(&ctx.histogram[0], above_part, memory_order_relaxed);
  atomic_fetch_add_explicit(&ctx.histogram[1], ties_part, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint above_before = atomic_load_explicit(&ctx.histogram[0], memory_order_relaxed);
  uint ties_before = atomic_load_explicit(&ctx.histogram[1], memory_order_relaxed);
  for (uint span = chunk * SELECT_CHUNK_COLUMNS; span < min((chunk + 1) * SELECT_CHUNK_COLUMNS, row.padded);
       span += SPAN) {
    write_span_winners<THREADS>(ctx, row, span, high << 8 | low, rank + 1, above_before, ties_before, row_ids);
  }
}

// NARROW (Apple11+): the queries and dots use the 8-row MXU tile; keys keep their 16x16 fragments.
template <uint NUM_HEADS, uint HEAD_DIM, bool USE_MXU, uint SIMDGROUPS, bool NARROW = false>
METAL_FUNC void score_block_group(
    const device int8_t* query_codes,
    const device bfloat* query_scales,
    const device int8_t* key_codes,
    const device bfloat* key_scales,
    device half* scores,
    uint first_row,
    uint row_count,
    uint query_rows,
    uint prefix_tokens,
    uint cached_block_row,
    uint rows_per_group,
    uint blocks_per_group,
    uint candidate_blocks,
    const device uzu::trie::TrieNode* trie,
    uint compression_ratio,
    bool is_trie,
    bool has_selection,
    uint row_group_index,
    uint block_group_index,
    uint simdgroup,
    uint lane
) {
  static_assert(!NARROW || USE_MXU, "the narrow tile is an MXU tile");
  using KeyOps = metal::conditional_t<USE_MXU, MxuFragmentOps<>, SimdgroupFragmentOps>;
  using Ops = metal::conditional_t<NARROW, MxuFragmentOps<true, true>, KeyOps>;
  constexpr int DEPTH_FRAGMENTS = HEAD_DIM / Ops::FRAGMENT_COLS;
  constexpr uint KEY_FRAGMENTS = USE_MXU ? 2 : 1;
  constexpr uint KEY_TILE = KEY_FRAGMENTS * Ops::FRAGMENT_COLS;
  constexpr int SLICE_FRAGMENTS = kv_layout::SLICE_DIMS / Ops::FRAGMENT_COLS;
  constexpr int DEPTH_SLICES = HEAD_DIM / kv_layout::SLICE_DIMS;
  constexpr ushort LANE_ROWS = 2;
  using QueryCode = typename Ops::template ThreadVector<int8_t>;
  using Code = typename KeyOps::template ThreadVector<int8_t>;
  using Queries =
      metal::conditional_t<USE_MXU, Fragment<int8_t, 1, DEPTH_FRAGMENTS, Ops>, Fragment<half, DEPTH_FRAGMENTS, 1, Ops>>;
  using Keys = metal::conditional_t<
      USE_MXU,
      OperandFragment<int8_t, DEPTH_FRAGMENTS, KEY_FRAGMENTS, KeyOps, ReadTranspose>,
      Fragment<half, KEY_FRAGMENTS, DEPTH_FRAGMENTS, Ops>>;
  using Dots =
      metal::conditional_t<USE_MXU, Fragment<int, 1, KEY_FRAGMENTS, Ops>, Fragment<float, KEY_FRAGMENTS, 1, Ops>>;

  const uint cached_blocks = prefix_tokens / compression_ratio;
  // A suffix block's key is at its last token's row.
  const auto key_slot = [&](uint candidate_block) {
    return candidate_block < cached_blocks ? cached_block_row + candidate_block
           : is_trie                       ? candidate_block - cached_blocks
                                           : (candidate_block + 1) * compression_ratio - 1 - prefix_tokens;
  };
  const uint query_bands = rows_per_group / Ops::FRAGMENT_ROWS;
  const uint query_band = simdgroup % query_bands;
  const uint simdgroup_in_band = simdgroup / query_bands;
  const uint simdgroups_per_band = SIMDGROUPS / query_bands;
  const uint query_row_base = row_group_index * rows_per_group + query_band * Ops::FRAGMENT_ROWS;
  if (!has_selection && query_row_base >= row_count)
    return;

  const short2 position = Ops::get_position(lane);
  const auto load_slice_fragments = [&](const device int8_t* first_row_codes,
                                        const device int8_t* second_row_codes,
                                        ushort slice,
                                        thread uint2(&fragments)[SLICE_FRAGMENTS]) UZU_ALWAYS_INLINE {
    const uint4 first_row_words = *reinterpret_cast<const device uint4*>(
        first_row_codes + slice * int(kv_layout::SLICE_DIMS) + position.x * int(kv_layout::LANE_COLS)
    );
    const uint4 second_row_words = *reinterpret_cast<const device uint4*>(
        second_row_codes + slice * int(kv_layout::SLICE_DIMS) + position.x * int(kv_layout::LANE_COLS)
    );
    METAL_PRAGMA_UNROLL
    for (ushort slice_fragment = 0; slice_fragment < SLICE_FRAGMENTS; ++slice_fragment)
      fragments[slice_fragment] = uint2(first_row_words[slice_fragment], second_row_words[slice_fragment]);
  };
  const auto key_column_in_tile = [](ushort column) UZU_ALWAYS_INLINE {
    return (column / Ops::THREAD_ELEMENT_COLS) * Ops::FRAGMENT_COLS + column % Ops::THREAD_ELEMENT_COLS;
  };
  uint lane_rows[LANE_ROWS];
  METAL_PRAGMA_UNROLL
  for (ushort i = 0; i < LANE_ROWS; ++i)
    lane_rows[i] = query_row_base + (USE_MXU ? position.y + i * Ops::THREAD_ELEMENT_ROW_STRIDE : position.x + i);
  // The narrow tile has the first row of each fragment only.
  const auto query_code = [](auto words) UZU_ALWAYS_INLINE {
    if constexpr (NARROW)
      return as_type<QueryCode>(words.x);
    else
      return as_type<QueryCode>(words);
  };
  const auto load_head =
      [&](ushort head, thread Queries& queries, thread float (&scales)[LANE_ROWS]) UZU_ALWAYS_INLINE {
        const size_t head_rows = size_t(head) * query_rows + first_row;
        const device int8_t* first_row_codes = query_codes + (head_rows + min(lane_rows[0], row_count - 1)) * HEAD_DIM;
        const device int8_t* second_row_codes = query_codes + (head_rows + min(lane_rows[1], row_count - 1)) * HEAD_DIM;
        if constexpr (USE_MXU) {
          METAL_PRAGMA_UNROLL
          for (ushort slice = 0; slice < DEPTH_SLICES; ++slice) {
            uint2 fragments[SLICE_FRAGMENTS];
            load_slice_fragments(first_row_codes, second_row_codes, slice, fragments);
            METAL_PRAGMA_UNROLL
            for (ushort slice_fragment = 0; slice_fragment < SLICE_FRAGMENTS; ++slice_fragment)
              queries.fragment_data[slice * SLICE_FRAGMENTS + slice_fragment] = query_code(fragments[slice_fragment]);
          }
        } else {
          METAL_PRAGMA_UNROLL
          for (ushort depth = 0; depth < DEPTH_FRAGMENTS; ++depth) {
            const int offset = depth * Ops::FRAGMENT_ROWS + position.y;
            queries.fragment_data[depth] = half2(half(first_row_codes[offset]), half(second_row_codes[offset]));
          }
        }
        METAL_PRAGMA_UNROLL
        for (ushort i = 0; i < LANE_ROWS; ++i)
          scales[i] = float(query_scales[head_rows + min(lane_rows[i], row_count - 1)]);
      };
  // MXU reloads one head at a time to stay in registers; simd keeps all heads resident.
  Queries resident_queries[USE_MXU ? 1 : NUM_HEADS];
  float resident_scales[USE_MXU ? 1 : NUM_HEADS][LANE_ROWS];
  if constexpr (!USE_MXU) {
    METAL_PRAGMA_UNROLL
    for (ushort head = 0; head < NUM_HEADS; ++head)
      load_head(head, resident_queries[head], resident_scales[head]);
  }

  const uint tile_end =
      query_row_base < row_count
          ? min((block_group_index + 1) * blocks_per_group, candidate_blocks + KEY_TILE - 1) / KEY_TILE
          : 0;
  for (uint key_tile = block_group_index * blocks_per_group / KEY_TILE + simdgroup_in_band; key_tile < tile_end;
       key_tile += simdgroups_per_band) {
    const uint key_base = key_tile * KEY_TILE;
    // Load keys: MXU zips two rows, simd reads two bytes.
    Keys keys;
    METAL_PRAGMA_UNROLL
    for (ushort key_fragment = 0; key_fragment < KEY_FRAGMENTS; ++key_fragment) {
      const uint key_candidate = key_base + key_fragment * Ops::FRAGMENT_COLS + position.y;
      const device int8_t* first_row_codes = key_codes + key_slot(min(key_candidate, candidate_blocks - 1)) * HEAD_DIM;
      if constexpr (USE_MXU) {
        const device int8_t* second_row_codes =
            key_codes + key_slot(min(key_candidate + Ops::THREAD_ELEMENT_ROW_STRIDE, candidate_blocks - 1)) * HEAD_DIM;
        METAL_PRAGMA_UNROLL
        for (ushort slice = 0; slice < DEPTH_SLICES; ++slice) {
          uint2 fragments[SLICE_FRAGMENTS];
          load_slice_fragments(first_row_codes, second_row_codes, slice, fragments);
          METAL_PRAGMA_UNROLL
          for (ushort slice_fragment = 0; slice_fragment < SLICE_FRAGMENTS; ++slice_fragment)
            keys.fragment_data[key_fragment * DEPTH_FRAGMENTS + slice * SLICE_FRAGMENTS + slice_fragment] =
                as_type<Code>(fragments[slice_fragment]);
        }
      } else {
        METAL_PRAGMA_UNROLL
        for (ushort depth = 0; depth < DEPTH_FRAGMENTS; ++depth) {
          keys.fragment_data[key_fragment * DEPTH_FRAGMENTS + depth] = half2(
              as_type<char2>(
                  *reinterpret_cast<const device ushort*>(first_row_codes + depth * Ops::FRAGMENT_COLS + position.x)
              )
          );
        }
      }
    }
    Fragment<float, Dots::ROW_FRAGMENTS, Dots::COL_FRAGMENTS, Ops> head_sums;
    head_sums.clear();
    const auto add_head = [&](thread Queries& queries, thread float (&scales)[LANE_ROWS]) UZU_ALWAYS_INLINE {
      Dots dots;
      dots.clear();
      if constexpr (USE_MXU)
        fragment_mma(dots, queries, keys);
      else
        fragment_mma(dots, keys, queries);
      head_sums.for_each_lane(
          [&](ushort row, ushort column, thread float& head_sum, thread auto& dot) UZU_ALWAYS_INLINE {
            const float factor = scales[USE_MXU ? row : column];
            // factor > 0, so factor * relu(dot) = relu(factor * dot).
            head_sum = fma(factor, max(float(dot), 0.0f), head_sum);
          },
          dots
      );
    };
    if constexpr (USE_MXU) {
      METAL_PRAGMA_NO_UNROLL
      for (ushort head = 0; head < NUM_HEADS; ++head) {
        Queries queries;
        float scales[LANE_ROWS];
        load_head(head, queries, scales);
        add_head(queries, scales);
      }
    } else {
      METAL_PRAGMA_UNROLL
      for (ushort head = 0; head < NUM_HEADS; ++head)
        add_head(resident_queries[head], resident_scales[head]);
    }
    if constexpr (USE_MXU) {
      if (key_base + KEY_TILE <= cached_blocks) {
        float key_scale_values[KEY_FRAGMENTS * Ops::THREAD_ELEMENT_COLS];
        METAL_PRAGMA_UNROLL
        for (ushort column = 0; column < KEY_FRAGMENTS * Ops::THREAD_ELEMENT_COLS; ++column)
          key_scale_values[column] =
              float(key_scales[cached_block_row + key_base + position.x + key_column_in_tile(column)]);
        device half* score_tile = scores + size_t(lane_rows[0]) * candidate_blocks + key_base + position.x;
        const size_t score_row_stride = size_t(Ops::THREAD_ELEMENT_ROW_STRIDE) * candidate_blocks;
        head_sums.for_each_lane([&](ushort row, ushort column, thread float& head_sum) UZU_ALWAYS_INLINE {
          if (lane_rows[row] < row_count)
            score_tile[row * score_row_stride + key_column_in_tile(column)] = half(head_sum * key_scale_values[column]);
        });
        continue;
      }
    }
    constexpr ushort KEYS_PER_LANE = USE_MXU ? KEY_FRAGMENTS * Ops::THREAD_ELEMENT_COLS : 1;
    float key_scale_values[KEYS_PER_LANE];
    uint first_visible[KEYS_PER_LANE];
    uint last_visible[KEYS_PER_LANE];
    METAL_PRAGMA_UNROLL
    for (ushort key_index = 0; key_index < KEYS_PER_LANE; ++key_index) {
      const uint key =
          min(key_base + (USE_MXU ? position.x + key_column_in_tile(key_index) : position.y), candidate_blocks - 1);
      key_scale_values[key_index] = float(key_scales[key_slot(key)]);
      // key < (prefix_tokens + query + 1) / compression_ratio
      first_visible[key_index] = max((key + 1) * compression_ratio - 1, prefix_tokens) - prefix_tokens;
      last_visible[key_index] = UINT_MAX;
      if (is_trie && key >= cached_blocks) {
        const auto node = trie[key - cached_blocks];
        const bool ends_block = (prefix_tokens + node.height + 1) % compression_ratio == 0;
        first_visible[key_index] = ends_block ? node.trie_start : 1;
        last_visible[key_index] = ends_block ? node.trie_end : 0;
      }
    }
    head_sums.for_each_lane([&](ushort row, ushort column, thread float& head_sum) UZU_ALWAYS_INLINE {
      const ushort key_index = USE_MXU ? column : 0;
      const uint key = key_base + (USE_MXU ? position.x + key_column_in_tile(column) : position.y);
      const uint query_row = lane_rows[USE_MXU ? row : column];
      if (query_row >= row_count || key >= candidate_blocks)
        return;
      const uint query = first_row + query_row;
      const bool visible = query >= first_visible[key_index] && query <= last_visible[key_index];
      scores[size_t(query_row) * candidate_blocks + key] =
          half(visible ? head_sum * key_scale_values[key_index] : -INFINITY);
    });
  }
}

template <uint SIMDGROUPS>
METAL_FUNC void add_to_row_histograms(
    const device half* scores,
    device atomic_uint* row_histograms,
    threadgroup atomic_uint* histograms,
    uint row_start,
    uint row_end,
    uint block_group_index,
    uint blocks_per_group,
    uint candidate_blocks,
    uint simdgroup,
    uint lane
) {
  const uint group_end = min((block_group_index + 1) * blocks_per_group, candidate_blocks);
  threadgroup atomic_uint* histogram = histograms + simdgroup * SELECT_BUCKETS;
  for (uint row = row_start + simdgroup; row < row_end; row += SIMDGROUPS) {
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint bucket = lane; bucket < SELECT_BUCKETS; bucket += METAL_SIMD_SIZE)
      atomic_store_explicit(&histogram[bucket], 0u, memory_order_relaxed);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint key = block_group_index * blocks_per_group + lane; key < group_end; key += METAL_SIMD_SIZE)
      atomic_fetch_add_explicit(
          &histogram[top_k_16bit_key(as_type<ushort>(scores[size_t(row) * candidate_blocks + key])) >> 8],
          1u,
          memory_order_relaxed
      );
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint bucket = lane; bucket < SELECT_BUCKETS; bucket += METAL_SIMD_SIZE) {
      const uint count = atomic_load_explicit(&histogram[bucket], memory_order_relaxed);
      if (count != 0)
        atomic_fetch_add_explicit(&row_histograms[row * SELECT_BUCKETS + bucket], count, memory_order_relaxed);
    }
  }
}

// Picks the tile at run time: the specialization constant leaves one of the two instantiations.
template <uint NUM_HEADS, uint HEAD_DIM, bool USE_MXU, uint SIMDGROUPS, typename... Arguments>
METAL_FUNC void score_block_group_tile(bool narrow, Arguments&&... arguments) {
  if constexpr (USE_MXU) {
    if (narrow) {
      score_block_group<NUM_HEADS, HEAD_DIM, USE_MXU, SIMDGROUPS, true>(static_cast<Arguments&&>(arguments)...);
      return;
    }
  }
  score_block_group<NUM_HEADS, HEAD_DIM, USE_MXU, SIMDGROUPS, false>(static_cast<Arguments&&>(arguments)...);
}
