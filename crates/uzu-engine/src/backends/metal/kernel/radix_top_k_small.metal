#include <metal_stdlib>
#include <metal_atomic>
#include "common/defines.h"
#include "common/dsl.h"
#include "common/thread_context.h"
#include "common/top_k.h"

using namespace metal;

#define THREADS_PER_TG 512
#define SIMDGROUPS_PER_TG (THREADS_PER_TG / METAL_SIMD_SIZE)

constant uint MAX_K = 512;
constant uint RADIX_BITS = 8;
constant uint BUCKETS = 1 << RADIX_BITS;
constant uint HISTOGRAM_REPLICAS = 8;
constant uint HISTOGRAM_SIZE = BUCKETS * HISTOGRAM_REPLICAS;
constant uint VECTOR_WIDTH = 8;
constant uint VECTORS_PER_THREAD = 2;
constant uint SCORES_PER_THREAD = VECTOR_WIDTH * VECTORS_PER_THREAD;
constant uint SCORES_PER_BLOCK = SCORES_PER_THREAD * THREADS_PER_TG;
constant uint HALF_BITS = 16;
constant uint HALF_MASK = (1 << HALF_BITS) - 1;

static_assert((THREADS_PER_TG & (THREADS_PER_TG - 1)) == 0, "the bitonic sort needs a power-of-two threadgroup");
static_assert(MAX_K <= THREADS_PER_TG, "the bitonic sort holds one winner per thread");
static_assert(2 * THREADS_PER_TG <= 2 * HISTOGRAM_SIZE, "the histograms hold the sort's double-buffered exchange");

METAL_FUNC void load_row_keys(
    const device ushort* row_scores,
    uint leading_pad,
    uint padded_columns,
    uint first_column,
    thread uint (&keys)[SCORES_PER_THREAD]
) {
  METAL_PRAGMA_UNROLL
  for (uint vector = 0; vector < VECTORS_PER_THREAD; ++vector) {
    const uint vector_column = first_column + vector * VECTOR_WIDTH;
    if ((vector_column > 0 || leading_pad == 0) && vector_column + VECTOR_WIDTH <= padded_columns) {
      const uint4 packed_scores = *reinterpret_cast<const device uint4*>(row_scores + vector_column);
      METAL_PRAGMA_UNROLL
      for (uint lane = 0; lane < VECTOR_WIDTH; ++lane) {
        keys[vector * VECTOR_WIDTH + lane] = top_k_16bit_key(ushort(packed_scores[lane / 2] >> (16 * (lane % 2))));
      }
    } else {
      for (uint lane = 0; lane < VECTOR_WIDTH; ++lane) {
        const uint position = vector_column + lane;
        keys[vector * VECTOR_WIDTH + lane] =
            position - leading_pad < padded_columns - leading_pad ? top_k_16bit_key(row_scores[position]) : 0;
      }
    }
  }
}

METAL_FUNC uint2
threadgroup_prefix_sum(uint value, threadgroup uint* simdgroup_totals, const ThreadContext thread_context) {
  const uint simd_prefix = simd_prefix_exclusive_sum(value);
  if (thread_context.simd_lane_id == METAL_SIMD_SIZE - 1) {
    simdgroup_totals[thread_context.simdgroup_index] = simd_prefix + value;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint previous_simdgroups_total = 0;
  uint total = 0;
  for (uint simdgroup = 0; simdgroup < SIMDGROUPS_PER_TG; ++simdgroup) {
    const uint simdgroup_total = simdgroup_totals[simdgroup];
    previous_simdgroups_total += simdgroup < thread_context.simdgroup_index ? simdgroup_total : 0;
    total += simdgroup_total;
  }
  return uint2(simd_prefix + previous_simdgroups_total, total);
}

// Bitonic sort, one uint per thread, descending in lid; exact for distinct values, zero padding ends up last.
// Strides below a simdgroup shuffle; larger ones ping-pong through exchange, so each costs one barrier.
METAL_FUNC uint threadgroup_sort_descending(uint value, threadgroup uint* exchange, uint lid) {
  uint exchange_offset = 0;
  for (uint size = 2; size <= THREADS_PER_TG; size *= 2) {
    for (uint stride = size / 2; stride > 0; stride /= 2) {
      uint other;
      if (stride < METAL_SIMD_SIZE) {
        other = simd_shuffle_xor(value, stride);
      } else {
        exchange[exchange_offset + lid] = value;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        other = exchange[exchange_offset + (lid ^ stride)];
        exchange_offset ^= THREADS_PER_TG;
      }
      const bool keep_larger = ((lid & stride) == 0) == ((lid & size) == 0);
      value = keep_larger ? max(value, other) : min(value, other);
    }
  }
  return value;
}

// Slice winners keep column order, so the merge breaks ties like a single pass.
template <typename T>
VARIANTS(T, bfloat, half)
REQUIRE(k > 0 && k <= MAX_K && k <= columns)
KERNEL(RadixTopKSmall)(
    const device T* input,
    device uint* output_ids,
    device float* output_scores OPTIONAL(write_scores),
    constant uint& rows,
    constant uint& columns,
    constant uint& k,
    device T* output_values OPTIONAL(write_values),
    const device uint* input_ids OPTIONAL(map_ids),
    constant uint& slices,
    const bool sorted SPECIALIZE,
    const bool write_scores SPECIALIZE,
    const bool write_values SPECIALIZE,
    const bool map_ids SPECIALIZE,
    threadgroup atomic_uint histograms[2 * HISTOGRAM_SIZE],
    threadgroup uint simdgroup_totals[2 * SIMDGROUPS_PER_TG],
    threadgroup uint& chosen_bucket,
    threadgroup uint& chosen_rank,
    threadgroup uint winner_orders[MAX_K],
    threadgroup uint winner_columns[MAX_K],
    const ThreadContext thread_context,
    const uint row GROUPS(rows),
    const uint slice GROUPS(slices),
    const uint lid THREADS(THREADS_PER_TG)
) {
  const uint slice_start = write_values ? slice * (columns / slices) : 0;
  const uint slice_length = write_values && slice + 1 < slices ? columns / slices : columns - slice_start;
  const uint output_row = write_values ? row * slices + slice : row;
  const device T* row_input = input + ulong(row) * columns + slice_start;
  const uint leading_pad = (reinterpret_cast<ulong>(row_input) / sizeof(T)) % VECTOR_WIDTH;
  const device ushort* row_scores = reinterpret_cast<const device ushort*>(row_input) - leading_pad;
  const uint padded_columns = leading_pad + slice_length;
  device uint* row_ids = output_ids + output_row * k;
  device float* row_output_scores = write_scores ? output_scores + output_row * k : nullptr;
  device T* row_output_values = write_values ? output_values + output_row * k : nullptr;
  auto emit = [&](uint slot, uint column) {
    row_ids[slot] = map_ids ? input_ids[ulong(row) * columns + column] : slice_start + column;
    if (write_scores)
      row_output_scores[slot] = float(row_input[column]);
    if (write_values)
      row_output_values[slot] = row_input[column];
  };

  for (uint index = lid; index < 2 * HISTOGRAM_SIZE; index += THREADS_PER_TG) {
    atomic_store_explicit(&histograms[index], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint threshold_key = 0;
  uint rank = k - 1;
  METAL_PRAGMA_UNROLL
  for (uint pass = 0; pass < 2; ++pass) {
    const uint shift = RADIX_BITS * (1 - pass);
    threadgroup atomic_uint* histogram = histograms + pass * HISTOGRAM_SIZE;
    for (uint first_column = lid * SCORES_PER_THREAD; first_column < padded_columns; first_column += SCORES_PER_BLOCK) {
      uint keys[SCORES_PER_THREAD];
      load_row_keys(row_scores, leading_pad, padded_columns, first_column, keys);
      METAL_PRAGMA_UNROLL
      for (uint index = 0; index < SCORES_PER_THREAD; ++index) {
        if ((keys[index] >> (shift + RADIX_BITS)) == threshold_key) {
          const uint replica = thread_context.simd_lane_id % HISTOGRAM_REPLICAS;
          const uint bucket = (keys[index] >> shift) & (BUCKETS - 1);
          atomic_fetch_add_explicit(&histogram[bucket * HISTOGRAM_REPLICAS + replica], 1u, memory_order_relaxed);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint bucket = BUCKETS - 1 - lid;
    uint count = 0;
    if (lid < BUCKETS) {
      for (uint replica = 0; replica < HISTOGRAM_REPLICAS; ++replica) {
        count += atomic_load_explicit(&histogram[bucket * HISTOGRAM_REPLICAS + replica], memory_order_relaxed);
      }
    }
    const uint larger_keys = threadgroup_prefix_sum(count, simdgroup_totals, thread_context).x;
    if (larger_keys <= rank && rank < larger_keys + count) {
      chosen_bucket = bucket;
      chosen_rank = rank - larger_keys;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threshold_key = threshold_key << RADIX_BITS | chosen_bucket;
    rank = chosen_rank;
  }

  const uint tie_winner_count = rank + 1;
  const uint above_threshold_count = k - tie_winner_count;
  uint above_threshold_before = 0;
  uint ties_before = 0;
  for (uint block = 0; block * SCORES_PER_BLOCK < padded_columns; ++block) {
    const uint first_column = block * SCORES_PER_BLOCK + lid * SCORES_PER_THREAD;
    uint keys[SCORES_PER_THREAD];
    load_row_keys(row_scores, leading_pad, padded_columns, first_column, keys);
    uint thread_above_threshold = 0;
    uint thread_ties = 0;
    METAL_PRAGMA_UNROLL
    for (uint index = 0; index < SCORES_PER_THREAD; ++index) {
      thread_above_threshold += keys[index] > threshold_key;
      thread_ties += keys[index] == threshold_key && first_column + index - leading_pad < slice_length;
    }
    const uint2 prefix_and_total = threadgroup_prefix_sum(
        thread_above_threshold | thread_ties << HALF_BITS,
        simdgroup_totals + (block % 2) * SIMDGROUPS_PER_TG,
        thread_context
    );
    uint above_threshold_slot = above_threshold_before + (prefix_and_total.x & HALF_MASK);
    uint tie_rank = ties_before + (prefix_and_total.x >> HALF_BITS);
    METAL_PRAGMA_UNROLL
    for (uint index = 0; index < SCORES_PER_THREAD; ++index) {
      const uint column = first_column + index - leading_pad;
      const bool above_threshold = keys[index] > threshold_key;
      const bool tie = keys[index] == threshold_key && column < slice_length;
      const uint slot = above_threshold_slot + min(tie_rank, tie_winner_count);
      if (above_threshold || (tie && tie_rank < tie_winner_count)) {
        if (sorted) {
          // Low half is HALF_MASK - slot, so equal keys sort by ascending slot (column order).
          winner_orders[slot] = keys[index] << HALF_BITS | (HALF_MASK - slot);
          winner_columns[slot] = column;
        } else {
          emit(slot, column);
        }
      }
      above_threshold_slot += above_threshold;
      tie_rank += tie;
    }
    above_threshold_before += prefix_and_total.y & HALF_MASK;
    ties_before += prefix_and_total.y >> HALF_BITS;
    if (above_threshold_before == above_threshold_count && ties_before >= tie_winner_count) {
      break;
    }
  }

  if (sorted) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // The histograms are dead here; the sort uses them as its double-buffered exchange.
    threadgroup uint* sort_exchange = reinterpret_cast<threadgroup uint*>(histograms);
    const uint order = threadgroup_sort_descending(lid < k ? winner_orders[lid] : 0, sort_exchange, lid);
    if (lid < k) {
      const uint slot = HALF_MASK - (order & HALF_MASK); // inverse of the order encoding in the collect loop
      emit(lid, winner_columns[slot]);
    }
  }
}
