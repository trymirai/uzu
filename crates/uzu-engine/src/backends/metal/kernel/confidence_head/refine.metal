#include <metal_stdlib>
#include "../common/dsl.h"
#include "../common/top_k.h"
#include "../weaver/weaver_frontier.h"
#include "head.h"

using namespace metal;

#define REFINE_LINE_BYTES 64u
#define REFINE_WEIGHT_LINES_PER_THREAD 2u

struct RefineMemory {
  float reduce[2u * HEAD_SIMDGROUPS];
  float coefficients[2];
  float node[MODEL_MAX];
  float tokens[CHILDREN_MAX * MODEL_MAX];
  float numbers[CHILDREN_MAX * SLOT_NUMBERS];
  float input[CHILDREN_MAX * HEAD_EDGE_INPUT_MAX];
  float state[CHILDREN_MAX * MODEL_MAX];
  float block[CHILDREN_MAX * MODEL_MAX];
  float raised[CHILDREN_MAX * EDGE_HIDDEN_MAX];
  float deltas[CHILDREN_MAX];
  float edges[CHILDREN_MAX];
  uint pools[CHILDREN_MAX];
  uint prefetched;
};

METAL_FUNC uint round_weight_size(ConfidenceHeadRoundWeight segment, uint width, uint pool, uint hidden) {
  const uint inputs = 3u * width + SLOT_NUMBERS;
  switch (segment) {
    case ConfidenceHeadRoundWeight::PoolEntryWeights:
      return POOL_INPUTS * pool;
    case ConfidenceHeadRoundWeight::PoolEntryBiases:
    case ConfidenceHeadRoundWeight::PoolHiddenBiases:
      return pool;
    case ConfidenceHeadRoundWeight::PoolHiddenWeights:
      return pool * pool;
    case ConfidenceHeadRoundWeight::PoolOutWeights:
      return width * 2u * pool;
    case ConfidenceHeadRoundWeight::PoolOutBiases:
    case ConfidenceHeadRoundWeight::EntryBiases:
    case ConfidenceHeadRoundWeight::DownBiases:
      return width;
    case ConfidenceHeadRoundWeight::SlotStats:
      return 2u * SLOT_NUMBERS;
    case ConfidenceHeadRoundWeight::InputNorm:
      return 2u * inputs;
    case ConfidenceHeadRoundWeight::EntryWeights:
      return width * inputs;
    case ConfidenceHeadRoundWeight::BlockNorm:
    case ConfidenceHeadRoundWeight::FinalNorm:
      return 2u * width;
    case ConfidenceHeadRoundWeight::UpWeights:
    case ConfidenceHeadRoundWeight::DownWeights:
      return hidden * width;
    case ConfidenceHeadRoundWeight::UpBiases:
      return hidden;
    case ConfidenceHeadRoundWeight::ReadoutWeights:
      return 3u * width;
    case ConfidenceHeadRoundWeight::ReadoutBiases:
      return 3u;
  }
  return 0u;
}

// The segment's parameters in the packed buffer (layout of ConfidenceHeadRoundWeight::offset).
METAL_FUNC const device bfloat* round_weights(
    const device bfloat* weights,
    ConfidenceHeadRoundWeight segment,
    uint width,
    uint pool,
    uint hidden
) {
  uint offset = 0u;
  for (uint index = 0u; index < uint(segment); ++index) {
    const uint size = round_weight_size(static_cast<ConfidenceHeadRoundWeight>(index), width, pool, hidden);
    offset += (size + ROUND_WEIGHT_ALIGN - 1u) / ROUND_WEIGHT_ALIGN * ROUND_WEIGHT_ALIGN;
  }
  return weights + offset;
}

// ConfidenceHeadEdges' refining pass (the edge scores with the tree block's shifts) with the head's parameters packed
// as for ConfidenceHeadRound and its independent loads issued first: a byte of every weight cache line, and the
// slot's scores (the last stage's inputs). Same arithmetic in the same order as ConfidenceHeadEdges with refine.
PUBLIC KERNEL(ConfidenceHeadRefine)(
    const device uint* slot_rows,
    const device bfloat* nodes,
    const device bfloat* node_shifts,
    const device bfloat* child_shifts,
    const device bfloat* token_features,
    const device float* child_numbers,
    const device uint* child_pools,
    const device float* scores,
    device uint* frontier,
    device uint* packed_tree,
    const device bfloat* weights,
    const constant ConfidenceHeadParams& params,
    const constant uint& groups,
    const uint model_dim SPECIALIZE,
    const uint pool_hidden SPECIALIZE,
    const uint edge_hidden SPECIALIZE,
    threadgroup RefineMemory& memory,
    const ThreadContext context,
    const uint group GROUPS(groups),
    const uint lid THREADS(HEAD_THREADS)
) {
  uint prefetched[REFINE_WEIGHT_LINES_PER_THREAD];
  {
    const uint weight_bytes =
        2u * uint(round_weights(weights, ConfidenceHeadRoundWeight::ReadoutBiases, model_dim, pool_hidden, edge_hidden) -
                  weights + ROUND_WEIGHT_ALIGN);
    const device uchar* weight_lines = reinterpret_cast<const device uchar*>(weights);
    METAL_PRAGMA_UNROLL
    for (uint part = 0; part < REFINE_WEIGHT_LINES_PER_THREAD; ++part) {
      prefetched[part] = weight_lines[min((lid + part * HEAD_THREADS) * REFINE_LINE_BYTES, weight_bytes - 1u)];
    }
  }
  const auto segment = [&](ConfidenceHeadRoundWeight part) {
    return round_weights(weights, part, model_dim, pool_hidden, edge_hidden);
  };
  const device bfloat* input_norm = segment(ConfidenceHeadRoundWeight::InputNorm);
  const device bfloat* entry_weights = segment(ConfidenceHeadRoundWeight::EntryWeights);
  const device bfloat* entry_biases = segment(ConfidenceHeadRoundWeight::EntryBiases);
  const device bfloat* block_norm = segment(ConfidenceHeadRoundWeight::BlockNorm);
  const device bfloat* up_weights = segment(ConfidenceHeadRoundWeight::UpWeights);
  const device bfloat* up_biases = segment(ConfidenceHeadRoundWeight::UpBiases);
  const device bfloat* down_weights = segment(ConfidenceHeadRoundWeight::DownWeights);
  const device bfloat* down_biases = segment(ConfidenceHeadRoundWeight::DownBiases);
  const device bfloat* final_norm = segment(ConfidenceHeadRoundWeight::FinalNorm);
  const device bfloat* readout_weights = segment(ConfidenceHeadRoundWeight::ReadoutWeights);
  const device bfloat* readout_biases = segment(ConfidenceHeadRoundWeight::ReadoutBiases);
  const uint tree_slot_count = params.tree_slot_count;
  const uint children = params.children;
  const uint candidates = params.candidates;
  const uint capacity = tree_slot_count * children;
  const uint slot = group;
  const uint row = slot < tree_slot_count ? slot_rows[slot] : HEAD_NONE;
  if (slot < tree_slot_count && row != HEAD_NONE) {
    const uint first_entry = slot * children;
    const uint simdgroup = context.simdgroup_index;
    const uint lane = context.simd_lane_id;
    const uint inputs = 3u * model_dim + SLOT_NUMBERS;
    const bool valid = lid < candidates;
    const float log_logit = valid ? scores[(2 * slot) * candidates + lid] : 0.0f;
    const float noise = valid ? scores[(2 * slot + 1) * candidates + lid] : 0.0f;
    if (lid < children) {
      memory.pools[lid] = child_pools[first_entry + lid];
    }
    if (lid < children * SLOT_NUMBERS) {
      memory.numbers[lid] = child_numbers[first_entry * SLOT_NUMBERS + lid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdgroup < children) {
      const uint entry = first_entry + simdgroup;
      const uint token = frontier[uint(FrontierIdx::TokenId) * capacity + entry];
      threadgroup float* line = memory.input + simdgroup * HEAD_EDGE_INPUT_MAX;
      float total = 0.0f;
      for (uint unit = lane; unit < model_dim; unit += METAL_SIMD_SIZE) {
        const float node =
            float(nodes[slot * model_dim + unit]) + float(node_shifts[row * model_dim + unit]);
        const float vector = float(token_features[token * model_dim + unit]) +
                             float(child_shifts[(1 + entry) * model_dim + unit]);
        line[unit] = node;
        line[model_dim + unit] = vector;
        line[2u * model_dim + unit] = node * vector;
        memory.tokens[simdgroup * MODEL_MAX + unit] = vector;
        if (simdgroup == 0) {
          memory.node[unit] = node;
        }
        total += node + vector + node * vector;
      }
      if (lane < SLOT_NUMBERS) {
        const float number = memory.numbers[simdgroup * SLOT_NUMBERS + lane];
        line[3u * model_dim + lane] = number;
        total += number;
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      const float mean = simd_sum(total) / float(inputs);
      float spread = 0.0f;
      for (uint column = lane; column < inputs; column += METAL_SIMD_SIZE) {
        spread += (line[column] - mean) * (line[column] - mean);
      }
      const float scale = rsqrt(simd_sum(spread) / float(inputs) + params.epsilon);
      for (uint column = lane; column < inputs; column += METAL_SIMD_SIZE) {
        line[column] = (line[column] - mean) * scale * float(input_norm[column]) + float(input_norm[inputs + column]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    head_dense(
        entry_weights,
        entry_biases,
        memory.input,
        HEAD_EDGE_INPUT_MAX,
        memory.state,
        MODEL_MAX,
        inputs,
        model_dim,
        children,
        false,
        false,
        context
    );
    head_layer_norm(
        memory.state,
        memory.block,
        MODEL_MAX,
        model_dim,
        children,
        block_norm,
        block_norm + model_dim,
        params.epsilon,
        context
    );
    head_dense(
        up_weights,
        up_biases,
        memory.block,
        MODEL_MAX,
        memory.raised,
        EDGE_HIDDEN_MAX,
        model_dim,
        edge_hidden,
        children,
        true,
        false,
        context
    );
    head_dense(
        down_weights,
        down_biases,
        memory.raised,
        EDGE_HIDDEN_MAX,
        memory.state,
        MODEL_MAX,
        edge_hidden,
        model_dim,
        children,
        false,
        true,
        context
    );
    if (simdgroup < children) {
      const threadgroup float* line = memory.state + simdgroup * MODEL_MAX;
      float total = 0.0f;
      for (uint unit = lane; unit < model_dim; unit += METAL_SIMD_SIZE) {
        total += line[unit];
      }
      const float mean = simd_sum(total) / float(model_dim);
      float spread = 0.0f;
      for (uint unit = lane; unit < model_dim; unit += METAL_SIMD_SIZE) {
        spread += (line[unit] - mean) * (line[unit] - mean);
      }
      const float scale = rsqrt(simd_sum(spread) / float(model_dim) + params.epsilon);
      float delta = 0.0f;
      for (uint unit = lane; unit < model_dim; unit += METAL_SIMD_SIZE) {
        const float normed = (line[unit] - mean) * scale * float(final_norm[unit]) + float(final_norm[model_dim + unit]);
        delta += float(readout_weights[unit]) * normed;
      }
      delta = simd_sum(delta);
      if (lane == 0) {
        memory.deltas[simdgroup] = delta + float(readout_biases[0]);
      }
    } else if (simdgroup >= CHILDREN_MAX && simdgroup < CHILDREN_MAX + 2u) {
      const uint output = simdgroup - CHILDREN_MAX;
      const float value = head_simd_dot(readout_weights + (1 + output) * model_dim, memory.node, model_dim, lane) +
                          float(readout_biases[1 + output]);
      if (lane == 0) {
        memory.coefficients[output] = min(activate_softplus(value), params.logit_cap);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float score = valid ? memory.coefficients[0] * log_logit + memory.coefficients[1] * noise : -INFINITY;
    for (uint child = 0; child < children; ++child) {
      score += memory.pools[child] == lid ? memory.deltas[child] : 0.0f;
    }
    const float log_sum = head_log_sum_exp(score, memory.reduce, context);
    for (uint child = 0; child < children; ++child) {
      if (memory.pools[child] == lid) {
        const uint entry = first_entry + child;
        const float edge = min(score - log_sum, 0.0f);
        memory.edges[child] = edge;
        frontier[uint(FrontierIdx::EdgeLogprobBits) * capacity + entry] = as_type<uint>(edge);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint other = lid; other < tree_slot_count; other += HEAD_THREADS) {
      if (packed_tree[uint(TreeIdx::ParentSlot) * tree_slot_count + other] == slot) {
        const uint token = packed_tree[uint(TreeIdx::TokenId) * tree_slot_count + other];
        for (uint child = 0; child < children; ++child) {
          if (frontier[uint(FrontierIdx::TokenId) * capacity + first_entry + child] == token) {
            packed_tree[uint(TreeIdx::EdgeLogprobBits) * tree_slot_count + other] = as_type<uint>(memory.edges[child]);
          }
        }
      }
    }
  }
  *reinterpret_cast<volatile threadgroup uint*>(&memory.prefetched) = prefetched[0] ^ prefetched[1];
}
