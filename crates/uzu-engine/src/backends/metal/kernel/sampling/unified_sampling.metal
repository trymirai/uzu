#include "../common/threadgroup_reduce.h"
#include "../common/thread_context.h"
#include "../common/defines.h"
#include "../common/integral_constant.h"
#include "../common/dsl.h"
#include "../common/logit.h"
#include "../common/mega.h"
#include "../generated/sampling.h"

#include "../rng.h"

#define THREADGROUP_SIZE 1024
#define THREADGROUP_SIZE_IN_SIMDS (THREADGROUP_SIZE / METAL_SIMD_SIZE)
#define BITS_IN_U32 32

#define WORDS_PER_OFFSET 4

#define MAX_ITERS 64

using namespace uzu::sampling;

// NOTE: top_k + top_p combination is not exactly matching lalamo ("parallel" here, should be top-k then top-p)
template <typename T>
VARIANTS(T, float, bfloat)
PUBLIC KERNEL(UnifiedSampling) (
  const device T* logits,
  device uint32_t* output,
  const device uint64_t* seeds OPTIONAL(is_stochastic),
  const device uint32_t* bitmask OPTIONAL(has_bitmask),
  const constant float& temperature OPTIONAL(has_temperature),
  const constant uint32_t& top_k OPTIONAL(has_top_k),
  const constant float& top_p OPTIONAL(has_top_p),
  const constant float& min_p OPTIONAL(has_min_p),
  const constant uint32_t& vocab_size,
  const constant uint32_t& batch_size,
  device uint32_t* sync_scratch OPTIONAL(threadgroups_per_row > 1),
  const uint threadgroups_per_row SPECIALIZE,
  const bool is_stochastic SPECIALIZE,
  const bool has_bitmask SPECIALIZE,
  const bool has_temperature SPECIALIZE,
  const bool has_top_k SPECIALIZE,
  const bool has_top_p SPECIALIZE,
  const bool has_min_p SPECIALIZE,
  threadgroup Logit shared[THREADGROUP_SIZE_IN_SIMDS],
  const ThreadContext thread_context,
  uint group_idx GROUPS(batch_size * threadgroups_per_row),
  uint thread_idx THREADS(THREADGROUP_SIZE)
) {
  const bool has_filters = has_top_k || has_top_p || has_min_p;
  const uint batch_idx = group_idx / threadgroups_per_row;
  const uint split_idx = group_idx % threadgroups_per_row;
  logits += vocab_size * batch_idx;
  output += batch_idx;
  const uint num_blocks = div_ceil(vocab_size, THREADGROUP_SIZE * WORDS_PER_OFFSET);
  uint64_t rng_seed, rng_offset;
  if (is_stochastic) {
    rng_seed = seeds[batch_idx];
    rng_offset = num_blocks * thread_idx;
  }
  if (has_bitmask) {
    bitmask += div_ceil(vocab_size, BITS_IN_U32) * batch_idx;
  }
  float recip_temperature;
  if (has_temperature) {
    recip_temperature = 1.0 / temperature;
  }
  float log_min_p;
  if (has_min_p) {
    log_min_p = log(min_p);
  }

  // A block is the WORDS_PER_OFFSET logits of this thread that share one Philox call.
  auto load_block = [&](thread Logit(&block_logits)[WORDS_PER_OFFSET], const uint block_idx) UZU_ALWAYS_INLINE {
    METAL_PRAGMA_UNROLL
    for (uint word = 0; word < WORDS_PER_OFFSET; word++) {
      const uint logit_index = thread_idx + THREADGROUP_SIZE * (WORDS_PER_OFFSET * block_idx + word);
      // Tail tokens load the last logit instead of branching; they become -INFINITY below.
      const uint readable_index = min(logit_index, vocab_size - 1);
      Logit logit = Logit::load(logits, readable_index);

      if (has_bitmask) {
        bool mask = (bitmask[readable_index / BITS_IN_U32] >> (readable_index % BITS_IN_U32)) & 0b1;
        logit.value = mask ? logit.value : -INFINITY;
      }

      if (has_temperature) {
        logit.value *= recip_temperature;
      }

      block_logits[word] = {.value = logit_index < vocab_size ? logit.value : -INFINITY, .index = logit_index};
    }
  };

  float thread_pre_filter_logit_max = -INFINITY;
  float thread_pre_filter_logit_norm = 0.0;
  // A fully masked row still returns a valid index.
  Logit thread_post_gumbel_logit_max = {.value = -INFINITY, .index = thread_idx};
  Logit top2_blocks[2] = {Logit::LOWEST, Logit::LOWEST};
  float third_block_max = -INFINITY;
  const uint blocks_per_split = div_ceil(num_blocks, threadgroups_per_row);
  const uint split_end = min((split_idx + 1) * blocks_per_split, num_blocks);
  for (uint block_idx = split_idx * blocks_per_split; block_idx < split_end; block_idx++) {
    Logit block_logits[WORDS_PER_OFFSET];
    load_block(block_logits, block_idx);
    PhiloxState rng;
    if (is_stochastic && !has_top_k) {
      philox_init(&rng, rng_seed, rng_offset + block_idx);
    }

    Logit block_max = {.value = -INFINITY, .index = block_idx};
    METAL_PRAGMA_UNROLL
    for (uint word = 0; word < WORDS_PER_OFFSET; word++) {
      Logit logit = block_logits[word];
      block_max.value = max(block_max.value, logit.value);

      const float new_thread_pre_filter_logit_max = max(thread_pre_filter_logit_max, logit.value);
      if (has_top_p && logit.value != -INFINITY) {
        thread_pre_filter_logit_norm =
            thread_pre_filter_logit_norm * exp(thread_pre_filter_logit_max - new_thread_pre_filter_logit_max) +
            exp(logit.value - new_thread_pre_filter_logit_max);
      }
      thread_pre_filter_logit_max = new_thread_pre_filter_logit_max;

      if (!has_top_k) {
        if (is_stochastic) {
          logit.value += -log(-log(uniform_float(&rng)));
        }
        thread_post_gumbel_logit_max =
            logit.value > thread_post_gumbel_logit_max.value ? logit : thread_post_gumbel_logit_max;
      }
    }

    if (has_filters) {
      const bool is_new_top = block_max.value > top2_blocks[0].value;
      const Logit displaced_block = is_new_top ? top2_blocks[0] : block_max;
      top2_blocks[0] = is_new_top ? block_max : top2_blocks[0];
      third_block_max = max(third_block_max, min(displaced_block.value, top2_blocks[1].value));
      top2_blocks[1] = displaced_block.value > top2_blocks[1].value ? displaced_block : top2_blocks[1];
    }
  }

  Logit candidate_logit_post_gumbel = Logit::LOWEST;
  if (!has_top_k) {
    candidate_logit_post_gumbel = threadgroup_cooperative_reduce<SimdReduceMaxLogit, THREADGROUP_SIZE>(
        thread_post_gumbel_logit_max,
        shared,
        thread_context
    );
  }
  // Only rows without filters are split: the last threadgroup to arrive picks the row's winner.
  if (threadgroups_per_row > 1) {
    device uint32_t* row_scratch = sync_scratch + ROW_SYNC_SCRATCH_WORDS * batch_idx;
    coherent(device) device Logit* partials =
        reinterpret_cast<coherent(device) device Logit*>(row_scratch + ROW_ARRIVAL_COUNTER_WORDS);
    const uint lane = thread_context.simd_lane_id;
    if (thread_idx == 0) {
      partials[split_idx].value = candidate_logit_post_gumbel.value;
      partials[split_idx].index = candidate_logit_post_gumbel.index;
    }

    threadgroup_barrier(mem_flags::mem_device);
    if (thread_context.simdgroup_index == 0 &&
        last_producer((device atomic_uint*)row_scratch, threadgroups_per_row, lane)) {
      const Logit row_partial =
          lane < threadgroups_per_row ? Logit{partials[lane].value, partials[lane].index} : Logit::LOWEST;
      const Logit winner = SimdReduceMaxLogit::simd_reduce(row_partial);
      if (lane == 0) {
        *output = winner.index;
      }
    }
    return;
  }
  if (!has_filters) {
    if (thread_idx == 0) {
      *output = candidate_logit_post_gumbel.index;
    }
    return;
  }

  float pre_filter_logit_max;
  if (has_top_p || has_min_p) {
    pre_filter_logit_max = threadgroup_cooperative_reduce<SimdReduceMax<float>, THREADGROUP_SIZE>(
        thread_pre_filter_logit_max,
        (threadgroup float*)shared,
        thread_context
    );
  }
  float pre_filter_logit_norm;
  if (has_top_p) {
    if (thread_pre_filter_logit_norm != 0.0) {
      thread_pre_filter_logit_norm *= exp(thread_pre_filter_logit_max - pre_filter_logit_max);
    }
    pre_filter_logit_norm = threadgroup_cooperative_reduce<SimdReduceSum<float>, THREADGROUP_SIZE>(
        thread_pre_filter_logit_norm,
        (threadgroup float*)shared,
        thread_context
    );
  }
  float kth_largest_lower_bound = -INFINITY;
  if (has_top_k) {
    const uint maxima_dropped_per_simdgroup = min((top_k - 1) / THREADGROUP_SIZE_IN_SIMDS, uint(METAL_SIMD_SIZE));
    float remaining_lane_max = thread_pre_filter_logit_max;
    for (uint i = 0; i < maxima_dropped_per_simdgroup; i++) {
      remaining_lane_max = remaining_lane_max == simd_max(remaining_lane_max) ? -INFINITY : remaining_lane_max;
    }
    const float simdgroup_lower_bound = simd_max(remaining_lane_max);
    kth_largest_lower_bound = -threadgroup_cooperative_reduce<SimdReduceMax<float>, THREADGROUP_SIZE>(
        -simdgroup_lower_bound,
        (threadgroup float*)shared,
        thread_context
    );
  }

  const uint top2_block_indices[2] = {
      min(top2_blocks[0].index, top2_blocks[1].index),
      max(top2_blocks[0].index, top2_blocks[1].index),
  };

  for (int iteration = has_top_k ? -1 : 0; iteration < MAX_ITERS; iteration++) {
    const bool candidate_is_top_k_bound = iteration < 0;
    Logit candidate_logit_pre_filter = {.value = kth_largest_lower_bound, .index = Logit::LOWEST.index};
    if (!candidate_is_top_k_bound) {
      candidate_logit_pre_filter = Logit::load(logits, candidate_logit_post_gumbel.index);
      if (has_temperature) {
        candidate_logit_pre_filter.value *= recip_temperature;
      }
    }

    uint32_t thread_num_above_candidate = 0;
    float thread_mass_above_candidate = 0.0;
    Logit thread_next_candidate_logit_post_gumbel = Logit::LOWEST;
    const bool scan_top2_only = third_block_max < candidate_logit_pre_filter.value;
    const uint num_scanned_blocks = scan_top2_only ? 2 : num_blocks;
    for (uint i = 0; i < num_scanned_blocks; i++) {
      const uint block_idx = scan_top2_only ? top2_block_indices[i] : i;
      Logit block_logits[WORDS_PER_OFFSET];
      load_block(block_logits, block_idx);

      bool any_above_candidate = false;
      METAL_PRAGMA_UNROLL
      for (uint word = 0; word < WORDS_PER_OFFSET; word++) {
        any_above_candidate |= block_logits[word] > candidate_logit_pre_filter;
      }
      if (!any_above_candidate) {
        continue;
      }

      PhiloxState rng;
      if (is_stochastic) {
        philox_init(&rng, rng_seed, rng_offset + block_idx);
      }
      METAL_PRAGMA_UNROLL
      for (uint word = 0; word < WORDS_PER_OFFSET; word++) {
        Logit logit = block_logits[word];
        bool above_current_pre_filter = logit > candidate_logit_pre_filter;

        if (above_current_pre_filter) {
          if (has_top_k) {
            thread_num_above_candidate += 1;
          }
          if (has_top_p) {
            thread_mass_above_candidate += exp(logit.value - pre_filter_logit_max) / pre_filter_logit_norm;
          }
        }

        if (is_stochastic) {
          logit.value += -log(-log(uniform_float(&rng)));
        }

        if (above_current_pre_filter) {
          thread_next_candidate_logit_post_gumbel =
              logit > thread_next_candidate_logit_post_gumbel ? logit : thread_next_candidate_logit_post_gumbel;
        }
      }
    }
    uint32_t num_above_candidate;
    if (has_top_k) {
      num_above_candidate = threadgroup_cooperative_reduce<SimdReduceSum<uint32_t>, THREADGROUP_SIZE>(
          thread_num_above_candidate,
          (threadgroup uint32_t*)shared,
          thread_context
      );
    }
    float mass_above_candidate;
    if (has_top_p) {
      mass_above_candidate = threadgroup_cooperative_reduce<SimdReduceSum<float>, THREADGROUP_SIZE>(
          thread_mass_above_candidate,
          (threadgroup float*)shared,
          thread_context
      );
    }
    Logit next_candidate_logit_post_gumbel = threadgroup_cooperative_reduce<SimdReduceMaxLogit, THREADGROUP_SIZE>(
        thread_next_candidate_logit_post_gumbel,
        shared,
        thread_context
    );

    bool filters_passed = !candidate_is_top_k_bound;

    if (has_top_k && num_above_candidate >= top_k) {
      filters_passed = false;
    }
    if (has_top_p && mass_above_candidate >= top_p) {
      filters_passed = false;
    }
    if (has_min_p && candidate_logit_pre_filter.value < pre_filter_logit_max + log_min_p) {
      filters_passed = false;
    }

    if (filters_passed || iteration == MAX_ITERS - 1) {
      if (thread_idx == 0) {
        *output = candidate_logit_post_gumbel.index;
      }
      return;
    }

    candidate_logit_post_gumbel = next_candidate_logit_post_gumbel;
  }
}
