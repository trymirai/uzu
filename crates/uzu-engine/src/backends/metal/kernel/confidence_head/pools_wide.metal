#include <metal_stdlib>
#include "../common/dsl.h"
#include "../rng.h"
#include "../weaver/weaver_frontier.h"
#include "head.h"

using namespace metal;

#define POOLS_WIDE_SHARES 4u
#define POOLS_WIDE_SHARE (CANDIDATES_MAX / POOLS_WIDE_SHARES)
#define POOLS_WIDE_COUNTERS (HEAD_THREADS / POOLS_WIDE_SHARE)

static_assert(HEAD_THREADS == CANDIDATES_MAX, "a thread per candidate for the log-sum-exp");
static_assert(POOLS_WIDE_COUNTERS == 4u, "four lanes count a candidate's rank");

struct PoolsWideMemory {
  float logits[HEAD_THREADS];
  float reduce[2u * HEAD_SIMDGROUPS];
};

// ConfidenceHeadPools spread over POOLS_WIDE_SHARES threadgroups per depth, each writing the features of a quarter
// of the candidates: every threadgroup computes the depth's log-sum-exp exactly as ConfidenceHeadPools does (same
// threads, same reductions), and four neighbouring lanes count a candidate's rank over a quarter of the pool each
// (an integer, exact in any order). The first threadgroup also resets the head step's slot rows, row slots and
// round arrival counter (the fills that precede the pools).
PUBLIC KERNEL(ConfidenceHeadPoolsWide)(
    const device float* candidate_logits,
    const device uint* candidate_ids,
    const device uint64_t* depth_seeds,
    device float* pool_features,
    device uint* slot_rows,
    device uint* row_slots,
    device uint* arrivals,
    const constant ConfidenceHeadParams& params,
    const constant uint& depths,
    const constant float& noise_scale,
    threadgroup PoolsWideMemory& memory,
    const ThreadContext context,
    const uint share GROUPS(POOLS_WIDE_SHARES),
    const uint depth GROUPS(depths),
    const uint lid THREADS(HEAD_THREADS)
) {
  const uint candidates = params.candidates;
  if (share == 0 && depth == 0) {
    for (uint index = lid; index < params.tree_slot_count; index += HEAD_THREADS) {
      slot_rows[index] = HEAD_NONE;
    }
    for (uint index = lid; index < 1u + params.tree_slot_count * params.children; index += HEAD_THREADS) {
      row_slots[index] = HEAD_NONE;
    }
    if (lid == 0) {
      arrivals[0] = 0u;
    }
  }
  const bool valid = lid < candidates;
  const float logit = valid ? candidate_logits[depth * candidates + lid] : -INFINITY;
  memory.logits[lid] = logit;
  const float log_sum = head_log_sum_exp(logit, memory.reduce, context);
  const uint candidate = share * POOLS_WIDE_SHARE + lid / POOLS_WIDE_COUNTERS;
  const uint part = lid % POOLS_WIDE_COUNTERS;
  const float value = memory.logits[candidate];
  uint rank = 0u;
  const uint first = part * POOLS_WIDE_SHARE;
  const uint last = min(first + POOLS_WIDE_SHARE, candidates);
  for (uint other = first; other < last; other += 4u) {
    const float4 others = *reinterpret_cast<const threadgroup float4*>(memory.logits + other);
    rank += uint(others.x > value) + uint(others.y > value && other + 1u < last) +
            uint(others.z > value && other + 2u < last) + uint(others.w > value && other + 3u < last);
  }
  rank += simd_shuffle_xor(rank, ushort(1));
  rank += simd_shuffle_xor(rank, ushort(2));
  if (part == 0 && candidate < candidates) {
    device float* features = pool_features + depth * POOL_FEATURES * candidates;
    features[candidate] = max(value - log_sum, HEAD_LOG_PROB_FLOOR);
    // The target's noise in units of the logits: the sampling temperature times G.
    features[candidates + candidate] =
        noise_scale *
        target_gumbel_noise(depth_seeds[depth], candidate_ids[depth * candidates + candidate], params.vocab_size);
    features[2 * candidates + candidate] = log(1.0f + float(rank));
  }
}
