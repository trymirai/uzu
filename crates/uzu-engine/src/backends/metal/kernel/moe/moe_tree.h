#pragma once

#include "../generated/trie.h"
#include "moe_common.h"

// The tree router chooses a common set of experts for the proposed tokens.
// Each node is weighted by the square root of its probability of being reached.
constant constexpr float TREE_KAPPA = 1e-3f;

METAL_FUNC float node_weight(const device uzu::trie::TrieNode& node) {
  float p = node.acceptance_probability;
  return isfinite(p) && p > 0 ? sqrt(p) : 0.0f;
}

// Normalize to the mass of the node's own top K.
struct TreeMass {
  float maximum, inverse;

  METAL_FUNC float value(float score) const { return exp(score - maximum) * inverse; }
};

template <typename Row>
METAL_FUNC TreeMass tree_mass(Row row, uint experts, uint k, uint lane) {
  float held[8];
  UZU_UNROLL(full)
  for (uint i = 0; i < 8; ++i) {
    const uint e = i * 32 + lane;
    held[i] = e < experts ? row[e] : -INFINITY;
  }
  float sum = 0, maximum = -INFINITY;
  for (uint rank = 0; rank < k; ++rank) {
    Logit kth = take_best(held, lane);
    if (rank == 0)
      maximum = kth.value;
    if (kth.value > -INFINITY)
      sum += exp(kth.value - maximum);
  }
  return {maximum, sum > 0 ? 1.0f / sum : 0.0f};
}

// Keep the K largest values in ascending order. Only the increase over
// the smallest one contributes to the retained mass.
template <typename Values>
METAL_FUNC float keep_top_k(Values best, uint k, float value) {
  float gain = max(value - best[0], 0.0f);
  if (gain > 0) {
    for (uint i = 0; i < k; ++i) {
      float next = i + 1 < k ? best[i + 1] : INFINITY;
      best[i] = max(best[i], min(next, value));
    }
  }
  return gain;
}

struct TreeSet {
  // The mask covers all 256 experts. Most trees fit in the short list.
  uint mask[8], list[32];
  Logit candidates[4];
  float gains[4];

  METAL_FUNC float total_gain() const { return gains[0] + gains[1] + gains[2] + gains[3]; }

  // One threadgroup owns the tree. Each thread evaluates up to two
  // experts. Score returns their log-utility, add updates the nodes owned
  // by this thread and returns the mass gained by including the winner.
  template <bool STAGED, typename Score, typename Add>
  METAL_FUNC uint grow(uint experts, uint k, float target, uint sg, uint lane, Score score, Add add) threadgroup {
    const uint tid = sg * 32 + lane;
    // The staged selector keeps the per-node cutoffs in device memory.
    // Finish reading them before the update, then publish the next cutoffs.
    constexpr auto exchange = STAGED ? mem_flags::mem_threadgroup | mem_flags::mem_device : mem_flags::mem_threadgroup;
    if (tid < 8)
      mask[tid] = 0;
    bool used[2] = {};
    float mass = 0;
    uint size = 0;
    while (k > 0 && size < experts && (size == 0 || mass < target)) {
      Logit best = {0, UINT_MAX};
      UZU_UNROLL(full)
      for (uint i = 0; i < 2; ++i) {
        const uint e = tid + i * 128;
        if (e < experts && !used[i]) {
          const float gain = score(i, e);
          if (gain > best.value)
            best = {gain, e};
        }
      }
      Logit candidate = SimdReduceMaxLogit::simd_reduce(best);
      if (lane == 0)
        candidates[sg] = candidate;
      threadgroup_barrier(exchange);

      Logit winner = candidates[0];
      UZU_UNROLL(full)
      for (uint i = 1; i < 4; ++i) {
        Logit other = candidates[i];
        if (other > winner)
          winner = other;
      }
      if (winner.value <= 0)
        break;
      uint expert = winner.index;
      used[0] |= expert == tid;
      used[1] |= expert == tid + 128;
      if (tid == 0) {
        mask[expert >> 5] |= 1u << (expert & 31);
        if (size < 32)
          list[size] = expert;
      }
      float gain = simd_sum(add(expert));
      if (lane == 0)
        gains[sg] = gain;
      threadgroup_barrier(exchange);
      mass += total_gain();
      ++size;
    }
    return size;
  }

  // Select the node's best experts within the common set, then renormalize.
  template <typename Row, typename Record>
  METAL_FUNC void route(
      Row logits,
      ExpertSlots slots,
      uint experts,
      uint k,
      uint size,
      float scale,
      uint lane,
      Record record
  ) const {
    const uint count = min(size, k);
    Logit selected = Logit::LOWEST;
    if (size <= 32) {
      uint e = lane < size ? list[lane] : UINT_MAX;
      float held = lane < size ? router_key(logits[e]) : -INFINITY;
      for (uint i = 0; i < count; ++i) {
        Logit winner = SimdReduceMaxLogit::simd_reduce({held, e});
        if (lane == i)
          selected = winner;
        if (winner.index == e)
          held = -INFINITY;
      }
    } else {
      float held[8];
      UZU_UNROLL(full)
      for (uint i = 0; i < 8; ++i) {
        uint e = i * 32 + lane;
        held[i] = e < experts && (mask[i] & (1u << lane)) ? router_key(logits[e]) : -INFINITY;
      }
      for (uint i = 0; i < count; ++i) {
        Logit winner = take_best(held, lane);
        if (lane == i)
          selected = winner;
      }
    }
    const float top = simd_broadcast_first(selected.value);
    const float weight = lane < count ? exp(selected.value - top) : 0.0f;
    const float sum = simd_sum(weight);
    const uint slot = slots.shared + lane;
    if (lane < count) {
      slots.set(slot, slots.shared + selected.index, sum > 0 ? weight * scale / sum : 0.0f);
      record(slot, selected.index);
    } else if (lane < k) {
      slots.set(slot, UINT_MAX, 0);
    }
  }
};
