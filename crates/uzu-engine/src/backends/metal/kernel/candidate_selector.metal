#include <metal_stdlib>
#include "common/defines.h"
#include "common/dsl.h"
#include "common/thread_context.h"
#include "common/threadgroup_reduce.h"
#include "generated/weaver.h"
#include "rng.h"

using namespace metal;
using namespace uzu::weaver;

#define SELECTOR_SIMDGROUPS 16
#define SELECTOR_THREADS (SELECTOR_SIMDGROUPS * METAL_SIMD_SIZE)

static_assert(SELECTOR_THREADS >= CANDIDATES_MAX, "a thread per candidate");

PUBLIC KERNEL(SelectCandidateTree)(
    const device bfloat* hidden,
    const device bfloat* predecessor_codebook,
    const device bfloat* successor_codebook,
    const device uint* candidate_ids,
    const device float* candidate_logits,
    const device uint* root_token,
    const device uint64_t* depth_seeds,
    device uint* packed_tree,
    constant const uint& tree_slot_count,
    constant const uint& depth_count,
    constant const uint& candidates,
    constant const uint& rank,
    constant const uint& vocab_size,
    constant const float& noise_scale,
    threadgroup float frontier[FRONTIER_MAX_SLOTS],
    threadgroup float reduce_float[SELECTOR_SIMDGROUPS],
    threadgroup uint reduce_slot[SELECTOR_SIMDGROUPS],
    const ThreadContext thread_context,
    const uint tid THREADS(SELECTOR_THREADS)
) {
  const uint lane = thread_context.simd_lane_id;
  const uint simdgroup = thread_context.simdgroup_index;
  uint token = root_token[0];
  uint parent = FRONTIER_NO_WINNER;
  uint depth = 0;
  float path = 0.0f;
  float edge = 0.0f;
  bool valid = true;
  for (uint slot = 0; slot < tree_slot_count; ++slot) {
    if (tid == 0) {
      packed_tree[uint(TreeIdx::TokenId) * tree_slot_count + slot] = token;
      packed_tree[uint(TreeIdx::ParentSlot) * tree_slot_count + slot] = parent;
      packed_tree[uint(TreeIdx::Depth) * tree_slot_count + slot] = depth;
      packed_tree[uint(TreeIdx::PathLogprobBits) * tree_slot_count + slot] = as_type<uint>(path);
      packed_tree[uint(TreeIdx::EdgeLogprobBits) * tree_slot_count + slot] = as_type<uint>(edge);
      packed_tree[uint(TreeIdx::Valid) * tree_slot_count + slot] = uint(valid);
    }
    threadgroup float* children = frontier + slot * candidates;
    if (valid && depth < depth_count) {
      const device bfloat* predecessor = predecessor_codebook + token * rank;
      const device bfloat* depth_hidden = hidden + depth * rank;
      const uint row = depth * candidates;
      for (uint candidate = simdgroup; candidate < candidates; candidate += SELECTOR_SIMDGROUPS) {
        const uint child = candidate_ids[row + candidate];
        const device bfloat* successor = successor_codebook + child * rank;
        float correction = 0.0f;
        for (uint component = lane; component < rank; component += METAL_SIMD_SIZE) {
          correction += float(predecessor[component]) * float(depth_hidden[component]) * float(successor[component]);
        }
        correction = simd_sum(correction);
        if (lane == 0) {
          children[candidate] = candidate_logits[row + candidate] + correction +
                                noise_scale * target_gumbel_noise(depth_seeds[depth], child, vocab_size);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const bool active = tid < candidates;
      const float score = active ? children[tid] : -INFINITY;
      const float maximum =
          threadgroup_cooperative_reduce<SimdReduceMax<float>, SELECTOR_THREADS>(score, reduce_float, thread_context);
      const float total = threadgroup_cooperative_reduce<SimdReduceSum<float>, SELECTOR_THREADS>(
          exp(score - maximum),
          reduce_float,
          thread_context
      );
      if (active)
        children[tid] = path + score - maximum - log(total);
    } else {
      for (uint candidate = tid; candidate < candidates; candidate += SELECTOR_THREADS)
        children[candidate] = -INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float best_path = -INFINITY;
    uint best = FRONTIER_NO_WINNER;
    for (uint entry = tid; entry < (slot + 1) * candidates; entry += SELECTOR_THREADS) {
      if (frontier[entry] > best_path) {
        best_path = frontier[entry];
        best = entry;
      }
    }
    path =
        threadgroup_cooperative_reduce<SimdReduceMax<float>, SELECTOR_THREADS>(best_path, reduce_float, thread_context);
    const uint group_best = simd_min(best_path == path ? best : FRONTIER_NO_WINNER);
    if (lane == 0)
      reduce_slot[simdgroup] = group_best;
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    best = simd_min(lane < SELECTOR_SIMDGROUPS ? reduce_slot[lane] : FRONTIER_NO_WINNER);
    valid = best != FRONTIER_NO_WINNER;
    if (valid) {
      parent = best / candidates;
      depth = packed_tree[uint(TreeIdx::Depth) * tree_slot_count + parent] + 1;
      token = candidate_ids[(depth - 1) * candidates + best % candidates];
      edge = path - as_type<float>(packed_tree[uint(TreeIdx::PathLogprobBits) * tree_slot_count + parent]);
      if (tid == 0)
        frontier[best] = -INFINITY;
    }
  }
}

// The selector's corrections of every node's candidates: the node's token, the draft row of its depth and the
// candidate, multiplied and summed over the rank. One thread per candidate.
PUBLIC KERNEL(CandidateSelectorResiduals)(
    const device bfloat* hidden,
    const device bfloat* predecessor_codebook,
    const device bfloat* successor_codebook,
    const device uint* node_token_ids,
    const device uint* node_metadata,
    const device uint* candidate_ids,
    device bfloat* residual_logits,
    constant const uint& rows,
    constant const uint& candidates,
    constant const uint& rank,
    const uint index AXIS(rows* candidates, 128)
) {
  const uint row = index / candidates;
  const uint depth = node_metadata[uint(MetadataIdx::Depth) * rows + row];
  const device bfloat* predecessor = predecessor_codebook + node_token_ids[row] * rank;
  const device bfloat* depth_hidden = hidden + depth * rank;
  const device bfloat* successor = successor_codebook + candidate_ids[index] * rank;
  float residual = 0.0f;
  uint component = 0;
  for (; component + 4 <= rank; component += 4) {
    const float4 query = float4(*reinterpret_cast<const device packed_bfloat4*>(predecessor + component)) *
                         float4(*reinterpret_cast<const device packed_bfloat4*>(depth_hidden + component));
    residual += dot(query, float4(*reinterpret_cast<const device packed_bfloat4*>(successor + component)));
  }
  for (; component < rank; ++component) {
    residual += float(predecessor[component]) * float(depth_hidden[component]) * float(successor[component]);
  }
  residual_logits[index] = bfloat(residual);
}
