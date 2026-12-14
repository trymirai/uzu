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

template <uint THREADGROUPS_PER_ROW, typename Op>
UZU_ALWAYS_INLINE typename Op::value_type row_cooperative_reduce(
    typename Op::value_type value,
    threadgroup typename Op::value_type* shared,
    device uint32_t* sync_scratch,
    thread uint& sync_round,
    uint thread_idx,
    const ThreadContext thread_context
) {
  using Value = typename Op::value_type;
  if constexpr (THREADGROUPS_PER_ROW == 1) {
    return threadgroup_cooperative_reduce<Op, THREADGROUP_SIZE>(value, shared, thread_context);
  } else {
    device Value* partials =
        (device Value*)(sync_scratch + ROW_ARRIVAL_COUNTER_WORDS + sync_round % 2 * ROW_PARTIALS_WORDS);
    Value simd_partial = Op::simd_reduce(value);
    if (thread_context.simd_lane_id == 0) {
      partials[thread_idx / METAL_SIMD_SIZE] = simd_partial;
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (thread_context.simdgroup_index == 0 && thread_context.simd_lane_id == 0) {
      grid_publish((device atomic_uint*)sync_scratch);
    }
    sync_round += 1;
    grid_wait(
        (device atomic_uint*)sync_scratch,
        sync_round * THREADGROUPS_PER_ROW,
        thread_context.simdgroup_index,
        thread_context.simd_lane_id
    );
    return Op::simd_reduce(partials[thread_context.simd_lane_id]);
  }
}

// NOTE: top_k + top_p combination is not exactly matching lalamo ("parallel" here, should be top-k then top-p)
template <typename T, uint THREADGROUPS_PER_ROW>
VARIANTS(T, float, bfloat)
VARIANTS(THREADGROUPS_PER_ROW, 1, 4)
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
  device uint32_t* sync_scratch OPTIONAL(THREADGROUPS_PER_ROW > 1),
  const bool is_stochastic SPECIALIZE,
  const bool has_bitmask SPECIALIZE,
  const bool has_temperature SPECIALIZE,
  const bool has_top_k SPECIALIZE,
  const bool has_top_p SPECIALIZE,
  const bool has_min_p SPECIALIZE,
  threadgroup Logit shared[THREADGROUP_SIZE_IN_SIMDS],
  const ThreadContext thread_context,
  uint group_idx GROUPS(batch_size * THREADGROUPS_PER_ROW),
  uint thread_idx THREADS(THREADGROUP_SIZE / THREADGROUPS_PER_ROW)
) {
  static_assert(THREADGROUPS_PER_ROW == 1 || THREADGROUPS_PER_ROW == THREADGROUPS_PER_SPLIT_ROW);
  const uint batch_idx = group_idx / THREADGROUPS_PER_ROW;
  const uint split = group_idx % THREADGROUPS_PER_ROW;
  thread_idx += split * (THREADGROUP_SIZE / THREADGROUPS_PER_ROW);
  sync_scratch += ROW_SYNC_SCRATCH_WORDS * batch_idx;
  uint sync_round = 0;
  logits += vocab_size * batch_idx;
  output += batch_idx;
  uint64_t rng_seed, rng_offset;
  PhiloxState rng;
  if (is_stochastic) {
    rng_seed = seeds[batch_idx];
    rng_offset = div_ceil(vocab_size, THREADGROUP_SIZE * WORDS_PER_OFFSET) * thread_idx;
    philox_init(&rng, rng_seed, rng_offset);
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

  float thread_pre_filter_logit_max = -INFINITY;
  float thread_pre_filter_logit_norm = 0.0;
  Logit thread_post_gumbel_logit_max = Logit::LOWEST;
  UZU_UNROLL(4)
  for (uint32_t logit_index = thread_idx; logit_index < vocab_size; logit_index += THREADGROUP_SIZE) {
    Logit logit = Logit::load(logits, logit_index);

    if (has_bitmask) {
      bool mask = (bitmask[logit_index / BITS_IN_U32] >> (logit_index % BITS_IN_U32)) & 0b1;
      logit.value = mask ? logit.value : -INFINITY;
    }

    if (has_temperature) {
      logit.value *= recip_temperature;
    }

    if (has_top_p && logit.value != -INFINITY) {
      if (logit.value > thread_pre_filter_logit_max) {
        thread_pre_filter_logit_norm =
            thread_pre_filter_logit_norm * exp(thread_pre_filter_logit_max - logit.value) + 1.0f;
        thread_pre_filter_logit_max = logit.value;
      } else {
        thread_pre_filter_logit_norm += exp(logit.value - thread_pre_filter_logit_max);
      }
    } else if (has_min_p) {
      thread_pre_filter_logit_max = max(thread_pre_filter_logit_max, logit.value);
    }

    if (is_stochastic) {
      logit.value += -log(-log(uniform_float(&rng)));
    }

    thread_post_gumbel_logit_max = logit > thread_post_gumbel_logit_max ? logit : thread_post_gumbel_logit_max;
  }
  float pre_filter_logit_max;
  if (has_top_p || has_min_p) {
    pre_filter_logit_max = row_cooperative_reduce<THREADGROUPS_PER_ROW, SimdReduceMax<float>>(
        thread_pre_filter_logit_max,
        (threadgroup float*)shared,
        sync_scratch,
        sync_round,
        thread_idx,
        thread_context
    );
  }
  float pre_filter_logit_norm;
  if (has_top_p) {
    if (thread_pre_filter_logit_norm != 0.0) {
      thread_pre_filter_logit_norm *= exp(thread_pre_filter_logit_max - pre_filter_logit_max);
    }
    pre_filter_logit_norm = row_cooperative_reduce<THREADGROUPS_PER_ROW, SimdReduceSum<float>>(
        thread_pre_filter_logit_norm,
        (threadgroup float*)shared,
        sync_scratch,
        sync_round,
        thread_idx,
        thread_context
    );
  }
  Logit candidate_logit_post_gumbel = row_cooperative_reduce<THREADGROUPS_PER_ROW, SimdReduceMaxLogit>(
      thread_post_gumbel_logit_max,
      shared,
      sync_scratch,
      sync_round,
      thread_idx,
      thread_context
  );
  if (!has_top_k && !has_top_p && !has_min_p) {
    if (thread_idx == 0) {
      *output = candidate_logit_post_gumbel.index;
    }
    return;
  }

  for (uint32_t iteration = 0; iteration < MAX_ITERS; iteration++) {
    Logit candidate_logit_pre_filter = Logit::load(logits, candidate_logit_post_gumbel.index);
    if (has_temperature) {
      candidate_logit_pre_filter.value *= recip_temperature;
    }
    uint32_t thread_num_above_candidate = 0;
    float thread_mass_above_candidate = 0.0;
    Logit thread_next_candidate_logit_post_gumbel = Logit::LOWEST;
    UZU_UNROLL(4)
    for (uint32_t logit_index = thread_idx; logit_index < vocab_size; logit_index += THREADGROUP_SIZE) {
      Logit logit = Logit::load(logits, logit_index);

      if (has_bitmask) {
        bool mask = (bitmask[logit_index / BITS_IN_U32] >> (logit_index % BITS_IN_U32)) & 0b1;
        logit.value = mask ? logit.value : -INFINITY;
      }

      if (has_temperature) {
        logit.value *= recip_temperature;
      }

      bool above_current_pre_filter = logit > candidate_logit_pre_filter;

      if (above_current_pre_filter) {
        if (has_top_k) {
          thread_num_above_candidate += 1;
        }
        if (has_top_p) {
          thread_mass_above_candidate += exp(logit.value - pre_filter_logit_max) / pre_filter_logit_norm;
        }
      }

      if (above_current_pre_filter) {
        if (is_stochastic) {
          logit.value += target_gumbel_noise(rng_seed, logit_index, vocab_size);
        }
        thread_next_candidate_logit_post_gumbel =
            logit > thread_next_candidate_logit_post_gumbel ? logit : thread_next_candidate_logit_post_gumbel;
      }
    }
    uint32_t num_above_candidate;
    if (has_top_k) {
      num_above_candidate = row_cooperative_reduce<THREADGROUPS_PER_ROW, SimdReduceSum<uint32_t>>(
          thread_num_above_candidate,
          (threadgroup uint32_t*)shared,
          sync_scratch,
          sync_round,
          thread_idx,
          thread_context
      );
    }
    float mass_above_candidate;
    if (has_top_p) {
      mass_above_candidate = row_cooperative_reduce<THREADGROUPS_PER_ROW, SimdReduceSum<float>>(
          thread_mass_above_candidate,
          (threadgroup float*)shared,
          sync_scratch,
          sync_round,
          thread_idx,
          thread_context
      );
    }
    Logit next_candidate_logit_post_gumbel = row_cooperative_reduce<THREADGROUPS_PER_ROW, SimdReduceMaxLogit>(
        thread_next_candidate_logit_post_gumbel,
        shared,
        sync_scratch,
        sync_round,
        thread_idx,
        thread_context
    );

    bool filters_passed = true;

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
