#include <metal_stdlib>
#include "../common/dsl.h"
#include "../common/top_k.h"
#include "../rng.h"
#include "../weaver/weaver_frontier.h"
#include "head.h"

using namespace metal;

#define ROUND_THREADS 512u
#define ROUND_SIMDGROUPS (ROUND_THREADS / METAL_SIMD_SIZE)
#define ROUND_FRONTIER_ENTRIES (FRONTIER_MAX_SLOTS / ROUND_THREADS)
#define ROUND_FAST_NODES 4u
#define ROUND_LINE_BYTES 64u
#define ROUND_WEIGHT_LINES_PER_THREAD 3u
#define ROUND_PREFETCHES (ROUND_WEIGHT_LINES_PER_THREAD + 1u)

static_assert(ROUND_THREADS == CANDIDATES_MAX, "a thread per candidate");
static_assert(ROUND_SIMDGROUPS == HEAD_SIMDGROUPS, "the edges stage's simdgroups");
static_assert(ROUND_SIMDGROUPS * CHILDREN_MAX == 2u * METAL_SIMD_SIZE, "two selection partials per lane");
static_assert(ROUND_SIMDGROUPS <= METAL_SIMD_SIZE, "a lane per simdgroup partial");
static_assert(FRONTIER_MAX_WIDTH <= ROUND_THREADS, "a thread per selected node");
static_assert(MODEL_MAX <= 2u * METAL_SIMD_SIZE, "two token feature values per lane");

struct RoundMemory {
  uint4 select_partials[ROUND_SIMDGROUPS * CHILDREN_MAX];
  uint winner_tokens[CHILDREN_MAX];
  float4 pool_entry[POOL_HIDDEN_MAX];
  float4 pool_hidden[POOL_HIDDEN_MAX * POOL_HIDDEN_MAX / 4u];
  float pool_hidden_biases[POOL_HIDDEN_MAX];
  float pool_reduce[2u * ROUND_SIMDGROUPS * POOL_HIDDEN_MAX];
  float summary[2u * POOL_HIDDEN_MAX];
  float pooled[MODEL_MAX];
  float reduce[2u * ROUND_SIMDGROUPS];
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
  uint4 frontier_partials[ROUND_SIMDGROUPS * ROUND_FAST_NODES];
  uint winner_slots[FRONTIER_MAX_WIDTH];
  uint candidate_depths[FRONTIER_MAX_WIDTH];
  uint last;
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

// One weaver round of the head in one dispatch, a threadgroup per expanded node and a thread per candidate: the
// WeaverSelect children pass, the ConfidenceHeadNodes and ConfidenceHeadEdges kernels and, when a round follows
// (params.next_rows != 0), the WeaverSelect frontier pass for it, run by the threadgroup that finishes last. Every
// value is computed with the same arithmetic as in those kernels (sums over candidates, lanes and simdgroups in the
// same order); intermediate results a stage read back from device memory are taken from threadgroup memory or
// registers instead. In a round with a head:
// - the children pass ranks a node's candidates from the pool at the node's depth, which is what the frontier pass
//   copies into node_candidate_ids / node_candidate_logits for it, so node_candidate_logits is not needed;
// - the children pass writes only the children's tokens, parents, depths and activity: the log-probabilities it also
//   wrote are overwritten by the edges stage.
// The frontier has to be device coherent: the threadgroup that runs the frontier pass reads the entries that the
// round's other threadgroups wrote in this same dispatch, and device memory is coherent only within a threadgroup by
// default, whatever the memory order of `arrivals`.
PUBLIC KERNEL(ConfidenceHeadRound)(
    const device bfloat* residual_logits,
    const device float* candidate_logits,
    const device uint* candidate_ids,
    const device uint64_t* depth_seeds,
    const device float* pool_features,
    const device bfloat* draft,
    const device bfloat* token_features,
    const device bfloat* weights,
    device uint* node_metadata,
    device uint* node_valid,
    device uint* node_token_ids,
    device uint* node_ancestor_indices,
    device uint* node_candidate_ids,
    coherent(device) device uint* frontier,
    device uint* packed_tree,
    device uint* slot_ancestors,
    device float* scores,
    device bfloat* nodes,
    device bfloat* node_inputs,
    device uint* slot_rows,
    device uint* row_slots,
    device float* child_numbers,
    device uint* child_pools,
    device bfloat* child_inputs,
    device uint* arrivals,
    const constant ConfidenceHeadRoundParams& params,
    const constant uint& rows,
    const uint model_dim SPECIALIZE,
    const uint pool_hidden SPECIALIZE,
    const uint edge_hidden SPECIALIZE,
    threadgroup RoundMemory& memory,
    const ThreadContext context,
    const uint row GROUPS(rows),
    const uint lid THREADS(ROUND_THREADS)
) {
  const uint simdgroup = context.simdgroup_index;
  const uint lane = context.simd_lane_id;
  const uint candidates = params.candidates;
  const uint children = params.children;
  const uint tree_slot_count = params.tree_slot_count;
  const uint capacity = tree_slot_count * children;
  // Prefetch: one load per cache line of the packed weights and of the candidate pool, issued before anything else,
  // so that the stages below find them in the cache instead of waiting on memory one after another (the drafter's
  // layers evict them between rounds). The loaded bytes are consumed only by a store further down.
  uint prefetched[ROUND_PREFETCHES];
  {
    const uint weight_bytes =
        2u * uint(round_weights(weights, ConfidenceHeadRoundWeight::ReadoutBiases, model_dim, pool_hidden, edge_hidden) -
                  weights + ROUND_WEIGHT_ALIGN);
    const device uchar* weight_lines = reinterpret_cast<const device uchar*>(weights);
    METAL_PRAGMA_UNROLL
    for (uint part = 0; part < ROUND_WEIGHT_LINES_PER_THREAD; ++part) {
      prefetched[part] = weight_lines[min((lid + part * ROUND_THREADS) * ROUND_LINE_BYTES, weight_bytes - 1u)];
    }
    const uint pool_bytes = 4u * params.candidate_depth_count * candidates;
    const device uchar* pool_lines = lid < ROUND_THREADS / 2u ? reinterpret_cast<const device uchar*>(candidate_logits)
                                                              : reinterpret_cast<const device uchar*>(candidate_ids);
    prefetched[ROUND_WEIGHT_LINES_PER_THREAD] =
        pool_lines[min((lid % (ROUND_THREADS / 2u)) * ROUND_LINE_BYTES, pool_bytes - 1u)];
  }
  const uint slot = node_metadata[uint(MetadataIdx::TreeSlot) * rows + row];
  if (node_valid[row] != 0u && slot < tree_slot_count) {
    const uint width = model_dim;
    const auto segment = [&](ConfidenceHeadRoundWeight part) {
      return round_weights(weights, part, model_dim, pool_hidden, edge_hidden);
    };
    const uint depth = node_metadata[uint(MetadataIdx::Depth) * rows + row];
    const uint first_entry = slot * children;

    // Inputs of every stage that do not depend on an earlier one, loaded up front.
    const bool valid = lid < candidates;
    const device float* features = pool_features + depth * POOL_FEATURES * candidates;
    const float logit =
        valid ? candidate_logits[depth * candidates + lid] + float(residual_logits[row * candidates + lid]) : -INFINITY;
    const float log_draft = valid ? features[lid] : 0.0f;
    const float noise = valid ? features[candidates + lid] : 0.0f;
    const float rank = valid ? features[2 * candidates + lid] : 0.0f;
    const uint token = valid ? candidate_ids[depth * candidates + lid] : HEAD_NONE;
    // The sampler draws argmax(l / T + G) = argmax(l + T G): children are ranked by the logits plus the noise scaled
    // by the sampling temperature `noise_scale`.
    const uint select_score =
        valid ? top_k_score_key(logit + params.noise_scale * gumbel_noise(depth_seeds[depth], token, params.vocab_size))
              : 0u;
    const uint child_depth = packed_tree[uint(TreeIdx::Depth) * tree_slot_count + slot] + 1u;
    const float parent_path = as_type<float>(packed_tree[uint(TreeIdx::PathLogprobBits) * tree_slot_count + slot]);
    // The slot's row in the tree block (the edges stage's slot_rows / row_slots): its parent's frontier entry that
    // holds its token. Loaded here, compared at the end of the edges stage.
    uint own_token = 0u;
    uint parent = 0u;
    uint sibling_token = HEAD_NONE;
    if (simdgroup == 0 && slot != 0) {
      parent = packed_tree[uint(TreeIdx::ParentSlot) * tree_slot_count + slot];
      own_token = packed_tree[uint(TreeIdx::TokenId) * tree_slot_count + slot];
      sibling_token =
          lane < children ? frontier[uint(FrontierIdx::TokenId) * capacity + parent * children + lane] : HEAD_NONE;
    }
    if (lid < POOL_HIDDEN_MAX) {
      const device bfloat* pool_entry_weights = segment(ConfidenceHeadRoundWeight::PoolEntryWeights);
      const device bfloat* pool_entry_biases = segment(ConfidenceHeadRoundWeight::PoolEntryBiases);
      const bool used = lid < pool_hidden;
      memory.pool_entry[lid] = used ? float4(
                                          float(pool_entry_weights[POOL_INPUTS * lid]),
                                          float(pool_entry_weights[POOL_INPUTS * lid + 1u]),
                                          float(pool_entry_weights[POOL_INPUTS * lid + 2u]),
                                          float(pool_entry_biases[lid])
                                      )
                                    : float4(0.0f);
      memory.pool_hidden_biases[lid] = used ? float(segment(ConfidenceHeadRoundWeight::PoolHiddenBiases)[lid]) : 0.0f;
    }
    for (uint index = lid; index < POOL_HIDDEN_MAX * POOL_HIDDEN_MAX; index += ROUND_THREADS) {
      const uint unit = index / POOL_HIDDEN_MAX;
      const uint inner = index % POOL_HIDDEN_MAX;
      reinterpret_cast<threadgroup float*>(memory.pool_hidden)[index] =
          unit < pool_hidden && inner < pool_hidden
              ? float(segment(ConfidenceHeadRoundWeight::PoolHiddenWeights)[unit * pool_hidden + inner])
              : 0.0f;
    }
    if (lid < width) {
      memory.pooled[lid] = float(draft[depth * width + lid]);
    }

    // Children: the best `children` candidates by (score, then lower token, then lower index), the order of the
    // WeaverSelect children pass. Each simdgroup keeps its best ones, then the first simdgroup picks among those.
    {
      bool open = valid;
      for (uint child = 0; child < children; ++child) {
        const uint score = open ? select_score : 0u;
        const uint candidate_token = open ? token : 0xffffffffu;
        const uint index = open ? lid : 0xffffffffu;
        const uint best_score = simd_max(score);
        const uint best_token = simd_min(score == best_score ? candidate_token : 0xffffffffu);
        const uint best_index =
            simd_min(score == best_score && candidate_token == best_token ? index : 0xffffffffu);
        if (lane == 0) {
          memory.select_partials[simdgroup * CHILDREN_MAX + child] = uint4(best_score, best_token, best_index, 0u);
        }
        open = open && index != best_index;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdgroup == 0) {
      uint4 entries[2];
      bool open[2];
      METAL_PRAGMA_UNROLL
      for (uint part = 0; part < 2u; ++part) {
        const uint position = lane + part * METAL_SIMD_SIZE;
        open[part] = position % CHILDREN_MAX < children;
        entries[part] = open[part] ? memory.select_partials[position] : uint4(0u, 0xffffffffu, 0xffffffffu, 0u);
      }
      for (uint child = 0; child < children; ++child) {
        uint4 local = uint4(0u, 0xffffffffu, 0xffffffffu, 0u);
        METAL_PRAGMA_UNROLL
        for (uint part = 0; part < 2u; ++part) {
          const uint4 entry = entries[part];
          if (open[part] && (entry.x > local.x ||
                             (entry.x == local.x && (entry.y < local.y || (entry.y == local.y && entry.z < local.z))))) {
            local = entry;
          }
        }
        const uint best_score = simd_max(local.x);
        const uint best_token = simd_min(local.x == best_score ? local.y : 0xffffffffu);
        const uint best_index = simd_min(local.x == best_score && local.y == best_token ? local.z : 0xffffffffu);
        if (lane == 0) {
          memory.winner_tokens[child] = best_token;
          const uint entry = first_entry + child;
          if (entry < capacity) {
            frontier[uint(FrontierIdx::TokenId) * capacity + entry] = best_token;
            frontier[uint(FrontierIdx::ParentSlot) * capacity + entry] = slot;
            frontier[uint(FrontierIdx::Depth) * capacity + entry] = child_depth;
            frontier[uint(FrontierIdx::Active) * capacity + entry] = 1u;
          }
        }
        METAL_PRAGMA_UNROLL
        for (uint part = 0; part < 2u; ++part) {
          open[part] = open[part] && entries[part].z != best_index;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float vectors[2] = {0.0f, 0.0f};
    if (simdgroup < children) {
      const uint child_token = memory.winner_tokens[simdgroup];
      METAL_PRAGMA_UNROLL
      for (uint part = 0; part < 2u; ++part) {
        const uint unit = lane + part * METAL_SIMD_SIZE;
        vectors[part] = unit < width ? float(token_features[child_token * width + unit]) : 0.0f;
      }
    }

    // Nodes (ConfidenceHeadNodes): its two threads per candidate, one with pool units [0, 8) and one with [8, 16),
    // become one thread with all sixteen, which reduces each unit over the same lanes and simdgroups in the same order.
    const float log_logit = logit - head_log_sum_exp<ROUND_SIMDGROUPS>(logit, memory.reduce, context);
    if (valid) {
      scores[(2 * slot) * candidates + lid] = log_logit;
      scores[(2 * slot + 1) * candidates + lid] = noise;
    }
    {
      const float floored = max(log_logit, HEAD_LOG_PROB_FLOOR);
      const float weight = valid ? exp(log_logit) : 0.0f;
      const float4 inputs = float4(log_draft, floored - log_draft, noise, 1.0f);
      float4 hidden[POOL_HIDDEN_MAX / 4u];
      METAL_PRAGMA_UNROLL
      for (uint unit = 0; unit < POOL_HIDDEN_MAX; ++unit) {
        const float value = dot(memory.pool_entry[unit], inputs);
        hidden[unit / 4u][unit % 4u] = unit < pool_hidden ? activate_silu(value) : 0.0f;
      }
      float means[POOL_HIDDEN_MAX];
      float peaks[POOL_HIDDEN_MAX];
      METAL_PRAGMA_UNROLL
      for (uint unit = 0; unit < POOL_HIDDEN_MAX; ++unit) {
        float value = memory.pool_hidden_biases[unit];
        METAL_PRAGMA_UNROLL
        for (uint quad = 0; quad < POOL_HIDDEN_MAX / 4u; ++quad) {
          value += dot(memory.pool_hidden[unit * (POOL_HIDDEN_MAX / 4u) + quad], hidden[quad]);
        }
        means[unit] = weight * value;
        peaks[unit] = valid ? value : -INFINITY;
      }
      const float mean = head_reduce<false, POOL_HIDDEN_MAX>(means, lane);
      const float peak = head_reduce<true, POOL_HIDDEN_MAX>(peaks, lane);
      const uint unit = (lane / (32u / POOL_HIDDEN_MAX)) % POOL_HIDDEN_MAX;
      if (lane % (32u / POOL_HIDDEN_MAX) == 0u && unit < pool_hidden) {
        memory.pool_reduce[(2 * simdgroup) * POOL_HIDDEN_MAX + unit] = mean;
        memory.pool_reduce[(2 * simdgroup + 1) * POOL_HIDDEN_MAX + unit] = peak;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint value_index = simdgroup; value_index < 2u * pool_hidden; value_index += ROUND_SIMDGROUPS) {
      const bool is_mean = value_index < pool_hidden;
      const uint unit = value_index % pool_hidden;
      const float part = lane < ROUND_SIMDGROUPS
                             ? memory.pool_reduce[(2 * lane + (is_mean ? 0u : 1u)) * POOL_HIDDEN_MAX + unit]
                             : (is_mean ? 0.0f : -INFINITY);
      const float value = is_mean ? simd_sum(part) : simd_max(part);
      if (lane == 0u) {
        memory.summary[value_index] = value;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    head_dense(
        segment(ConfidenceHeadRoundWeight::PoolOutWeights),
        segment(ConfidenceHeadRoundWeight::PoolOutBiases),
        memory.summary,
        0,
        memory.pooled,
        0,
        2u * pool_hidden,
        width,
        1,
        false,
        true,
        context
    );
    if (lid < width) {
      nodes[slot * width + lid] = bfloat(memory.pooled[lid]);
      node_inputs[slot * width + lid] = bfloat(memory.pooled[lid]);
    }

    // Edges (ConfidenceHeadEdges, steering pass).
    const device bfloat* slot_stats = segment(ConfidenceHeadRoundWeight::SlotStats);
    if (valid) {
      for (uint child = 0; child < children; ++child) {
        if (token == memory.winner_tokens[child]) {
          const uint entry = first_entry + child;
          const float numbers[SLOT_NUMBERS] = {log_draft, max(log_logit, HEAD_LOG_PROB_FLOOR), noise, rank};
          memory.pools[child] = lid;
          child_pools[entry] = lid;
          for (uint number = 0; number < SLOT_NUMBERS; ++number) {
            const float value =
                (numbers[number] - float(slot_stats[number])) / float(slot_stats[SLOT_NUMBERS + number]);
            memory.numbers[child * SLOT_NUMBERS + number] = value;
            child_numbers[entry * SLOT_NUMBERS + number] = value;
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint inputs = 3u * width + SLOT_NUMBERS;
    if (simdgroup < children) {
      const device bfloat* input_norm = segment(ConfidenceHeadRoundWeight::InputNorm);
      threadgroup float* line = memory.input + simdgroup * HEAD_EDGE_INPUT_MAX;
      float total = 0.0f;
      METAL_PRAGMA_UNROLL
      for (uint part = 0; part < 2u; ++part) {
        const uint unit = lane + part * METAL_SIMD_SIZE;
        if (unit < width) {
          // the node as the edges stage reads it back from `nodes`
          const float node = float(bfloat(memory.pooled[unit]));
          const float vector = vectors[part];
          line[unit] = node;
          line[width + unit] = vector;
          line[2u * width + unit] = node * vector;
          memory.tokens[simdgroup * MODEL_MAX + unit] = vector;
          if (simdgroup == 0) {
            memory.node[unit] = node;
          }
          total += node + vector + node * vector;
        }
      }
      if (lane < SLOT_NUMBERS) {
        const float number = memory.numbers[simdgroup * SLOT_NUMBERS + lane];
        line[3u * width + lane] = number;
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
        segment(ConfidenceHeadRoundWeight::EntryWeights),
        segment(ConfidenceHeadRoundWeight::EntryBiases),
        memory.input,
        HEAD_EDGE_INPUT_MAX,
        memory.state,
        MODEL_MAX,
        inputs,
        width,
        children,
        false,
        false,
        context
    );
    const device bfloat* block_norm = segment(ConfidenceHeadRoundWeight::BlockNorm);
    head_layer_norm(
        memory.state,
        memory.block,
        MODEL_MAX,
        width,
        children,
        block_norm,
        block_norm + width,
        params.epsilon,
        context
    );
    head_dense(
        segment(ConfidenceHeadRoundWeight::UpWeights),
        segment(ConfidenceHeadRoundWeight::UpBiases),
        memory.block,
        MODEL_MAX,
        memory.raised,
        EDGE_HIDDEN_MAX,
        width,
        edge_hidden,
        children,
        true,
        false,
        context
    );
    head_dense(
        segment(ConfidenceHeadRoundWeight::DownWeights),
        segment(ConfidenceHeadRoundWeight::DownBiases),
        memory.raised,
        EDGE_HIDDEN_MAX,
        memory.state,
        MODEL_MAX,
        edge_hidden,
        width,
        children,
        false,
        true,
        context
    );
    const device bfloat* readout_weights = segment(ConfidenceHeadRoundWeight::ReadoutWeights);
    const device bfloat* readout_biases = segment(ConfidenceHeadRoundWeight::ReadoutBiases);
    if (simdgroup < children) {
      const device bfloat* final_norm = segment(ConfidenceHeadRoundWeight::FinalNorm);
      const threadgroup float* line = memory.state + simdgroup * MODEL_MAX;
      float total = 0.0f;
      for (uint unit = lane; unit < width; unit += METAL_SIMD_SIZE) {
        total += line[unit];
      }
      const float mean = simd_sum(total) / float(width);
      float spread = 0.0f;
      for (uint unit = lane; unit < width; unit += METAL_SIMD_SIZE) {
        spread += (line[unit] - mean) * (line[unit] - mean);
      }
      const float scale = rsqrt(simd_sum(spread) / float(width) + params.epsilon);
      float delta = 0.0f;
      for (uint unit = lane; unit < width; unit += METAL_SIMD_SIZE) {
        const float normed = (line[unit] - mean) * scale * float(final_norm[unit]) + float(final_norm[width + unit]);
        delta += float(readout_weights[unit]) * normed;
      }
      delta = simd_sum(delta);
      if (lane == 0) {
        memory.deltas[simdgroup] = delta + float(readout_biases[0]);
      }
    } else if (simdgroup >= CHILDREN_MAX && simdgroup < CHILDREN_MAX + 2u) {
      const uint output = simdgroup - CHILDREN_MAX;
      const float value = head_simd_dot(readout_weights + (1 + output) * width, memory.node, width, lane) +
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
    const float log_sum = head_log_sum_exp<ROUND_SIMDGROUPS>(score, memory.reduce, context);
    for (uint child = 0; child < children; ++child) {
      if (memory.pools[child] == lid) {
        const uint entry = first_entry + child;
        const float edge = min(score - log_sum, 0.0f);
        memory.edges[child] = edge;
        frontier[uint(FrontierIdx::EdgeLogprobBits) * capacity + entry] = as_type<uint>(edge);
        frontier[uint(FrontierIdx::PathLogprobBits) * capacity + entry] = as_type<uint>(parent_path + edge);
        frontier[uint(FrontierIdx::PathScoreKey) * capacity + entry] = top_k_score_key(parent_path + edge);
      }
    }
    if (simdgroup == 0) {
      uint own_row = 0;
      if (slot != 0) {
        const bool hit = lane < children && sibling_token == own_token;
        own_row = simd_max(hit ? 1 + parent * children + lane : 0u);
      }
      if (lane == 0) {
        slot_rows[slot] = own_row;
        row_slots[own_row] = slot;
      }
    }
    const uint child_width = width + SLOT_NUMBERS;
    for (uint index = lid; index < children * child_width; index += ROUND_THREADS) {
      const uint child = index / child_width;
      const uint column = index % child_width;
      child_inputs[(first_entry + child) * child_width + column] = bfloat(
          column < width ? memory.tokens[child * MODEL_MAX + column]
                         : memory.numbers[child * SLOT_NUMBERS + column - width]
      );
    }
  }
  // the prefetched bytes go to a volatile slot, so that the loads above are kept where they are
  uint prefetched_bytes = 0u;
  METAL_PRAGMA_UNROLL
  for (uint part = 0; part < ROUND_PREFETCHES; ++part) {
    prefetched_bytes ^= prefetched[part];
  }
  *reinterpret_cast<volatile threadgroup uint*>(&memory.prefetched) = prefetched_bytes;

  // The next round's nodes (WeaverSelect frontier pass), chosen by the threadgroup that finishes last.
  const uint node_count = params.next_rows;
  if (node_count == 0u) {
    return;
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  if (lid == 0u) {
    device atomic_uint* arrived = reinterpret_cast<device atomic_uint*>(arrivals);
    memory.last =
        atomic_fetch_add_explicit(arrived, 1u, memory_order_acq_rel, mem_flags::mem_device) + 1u == rows ? 1u : 0u;
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  if (memory.last == 0u) {
    return;
  }
  if (lid == 0u) {
    atomic_store_explicit(reinterpret_cast<device atomic_uint*>(arrivals), 0u, memory_order_relaxed);
  }
  const uint batch_start_slot = params.next_start_slot;
  const uint ancestor_stride = params.ancestor_stride;
  if (capacity == 0 || capacity > FRONTIER_MAX_SLOTS || node_count > FRONTIER_MAX_WIDTH || ancestor_stride == 0 ||
      tree_slot_count == 0 || batch_start_slot + node_count > tree_slot_count || params.candidate_depth_count == 0 ||
      candidates == 0) {
    return;
  }
  bool entry_active[ROUND_FRONTIER_ENTRIES];
  uint4 entry_keys[ROUND_FRONTIER_ENTRIES];
  METAL_PRAGMA_UNROLL
  for (uint entry = 0; entry < ROUND_FRONTIER_ENTRIES; ++entry) {
    const uint index = lid + entry * ROUND_THREADS;
    entry_active[entry] = index < capacity && frontier[uint(FrontierIdx::Active) * capacity + index] != 0u;
    entry_keys[entry] = uint4(0u);
    if (entry_active[entry]) {
      const uint entry_depth = frontier[uint(FrontierIdx::Depth) * capacity + index];
      const uint key = frontier[uint(FrontierIdx::PathScoreKey) * capacity + index];
      const uint entry_parent = frontier[uint(FrontierIdx::ParentSlot) * capacity + index];
      const uint entry_token = frontier[uint(FrontierIdx::TokenId) * capacity + index];
      entry_keys[entry] =
          uint4(((entry_depth < params.lookahead_count ? 1u : 0u) << 31) | (key >> 1), entry_parent, entry_token, index);
    }
  }
  const auto better = [](uint4 key, uint4 best) {
    return key.x > best.x || (key.x == best.x && (key.y < best.y || (key.y == best.y && key.z < best.z)));
  };
  const auto simd_best = [](uint4 local) {
    uint4 simd;
    simd.x = simd_max(local.x);
    simd.y = simd_min(local.x == simd.x ? local.y : FRONTIER_NO_WINNER);
    simd.z = simd_min(all(local.xy == simd.xy) ? local.z : FRONTIER_NO_WINNER);
    simd.w = simd_min(all(local.xyz == simd.xyz) ? local.w : FRONTIER_NO_WINNER);
    return simd;
  };
  const uint4 none = uint4(0u, FRONTIER_NO_WINNER, FRONTIER_NO_WINNER, FRONTIER_NO_WINNER);
  if (node_count <= ROUND_FAST_NODES) {
    // The same nodes in the same order with two barriers: (key, parent, token) orders the active entries totally, so
    // the best `node_count` of all are the best `node_count` among each simdgroup's best `node_count`.
    for (uint child = 0; child < node_count; ++child) {
      uint4 local = none;
      METAL_PRAGMA_UNROLL
      for (uint entry = 0; entry < ROUND_FRONTIER_ENTRIES; ++entry) {
        if (entry_active[entry] && better(entry_keys[entry], local)) {
          local = entry_keys[entry];
        }
      }
      const uint4 simd = simd_best(local);
      if (lane == 0) {
        memory.frontier_partials[simdgroup * ROUND_FAST_NODES + child] = simd;
      }
      METAL_PRAGMA_UNROLL
      for (uint entry = 0; entry < ROUND_FRONTIER_ENTRIES; ++entry) {
        entry_active[entry] = entry_active[entry] && (lid + entry * ROUND_THREADS) != simd.w;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdgroup == 0) {
      uint4 partials[ROUND_FAST_NODES];
      bool open[ROUND_FAST_NODES];
      METAL_PRAGMA_UNROLL
      for (uint part = 0; part < ROUND_FAST_NODES; ++part) {
        open[part] = part < node_count;
        open[part] = open[part] && lane < ROUND_SIMDGROUPS;
        partials[part] = open[part] ? memory.frontier_partials[lane * ROUND_FAST_NODES + part] : none;
      }
      for (uint child = 0; child < node_count; ++child) {
        uint4 local = none;
        METAL_PRAGMA_UNROLL
        for (uint part = 0; part < ROUND_FAST_NODES; ++part) {
          if (open[part] && better(partials[part], local)) {
            local = partials[part];
          }
        }
        const uint4 selected = simd_best(local);
        if (lane == 0) {
          memory.winner_slots[child] = selected.w;
        }
        METAL_PRAGMA_UNROLL
        for (uint part = 0; part < ROUND_FAST_NODES; ++part) {
          open[part] = open[part] && partials[part].w != selected.w;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else {
    for (uint child = 0; child < node_count; ++child) {
      uint4 local = none;
      METAL_PRAGMA_UNROLL
      for (uint entry = 0; entry < ROUND_FRONTIER_ENTRIES; ++entry) {
        if (entry_active[entry] && better(entry_keys[entry], local)) {
          local = entry_keys[entry];
        }
      }
      const uint4 simd = simd_best(local);
      if (lane == 0) {
        memory.frontier_partials[simdgroup] = simd;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (simdgroup == 0) {
        const uint4 selected = simd_best(lane < ROUND_SIMDGROUPS ? memory.frontier_partials[lane] : none);
        if (lane == 0) {
          memory.winner_slots[child] = selected.w;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint selected = memory.winner_slots[child];
      METAL_PRAGMA_UNROLL
      for (uint entry = 0; entry < ROUND_FRONTIER_ENTRIES; ++entry) {
        entry_active[entry] = entry_active[entry] && (lid + entry * ROUND_THREADS) != selected;
      }
    }
  }

  if (lid < node_count) {
    const uint node = lid;
    const uint winner = memory.winner_slots[node];
    const bool real = winner != FRONTIER_NO_WINNER;
    const uint tree_slot = batch_start_slot + node;

    const uint token = real ? frontier[uint(FrontierIdx::TokenId) * capacity + winner] : 0u;
    const uint parent = real ? frontier[uint(FrontierIdx::ParentSlot) * capacity + winner] : FRONTIER_NO_WINNER;
    // One below the parent's slot, as the children pass sets it. A node's depth gives its position and its noise in the
    // target pass, so it is taken from the parent link itself and cannot disagree with it.
    const uint depth =
        real && parent < tree_slot_count ? packed_tree[uint(TreeIdx::Depth) * tree_slot_count + parent] + 1u : 0u;
    const uint cumulative_logprob = real ? frontier[uint(FrontierIdx::PathLogprobBits) * capacity + winner] : 0u;
    const uint logprob = real ? frontier[uint(FrontierIdx::EdgeLogprobBits) * capacity + winner] : 0u;

    packed_tree[uint(TreeIdx::TokenId) * tree_slot_count + tree_slot] = token;
    packed_tree[uint(TreeIdx::ParentSlot) * tree_slot_count + tree_slot] = parent;
    packed_tree[uint(TreeIdx::Depth) * tree_slot_count + tree_slot] = depth;
    packed_tree[uint(TreeIdx::PathLogprobBits) * tree_slot_count + tree_slot] = cumulative_logprob;
    packed_tree[uint(TreeIdx::EdgeLogprobBits) * tree_slot_count + tree_slot] = logprob;
    packed_tree[uint(TreeIdx::Valid) * tree_slot_count + tree_slot] = real ? 1u : 0u;

    if (real) {
      frontier[uint(FrontierIdx::Active) * capacity + winner] = 0u;
    }

    const uint parent_slot = real && parent < tree_slot_count ? parent : 0u;
    for (uint index = 0; index < ancestor_stride; ++index) {
      const uint ancestor =
          real && index + 1u <= depth
              ? (index + 1u == depth ? parent_slot : slot_ancestors[parent_slot * ancestor_stride + index])
              : 0u;
      slot_ancestors[tree_slot * ancestor_stride + index] = ancestor;
      node_ancestor_indices[node * ancestor_stride + index] = ancestor;
    }

    node_token_ids[node] = token;
    node_metadata[uint(MetadataIdx::Depth) * node_count + node] =
        depth < params.lookahead_count ? depth : PADDING_DEPTH;
    node_metadata[uint(MetadataIdx::AncestorCount) * node_count + node] = depth;
    node_metadata[uint(MetadataIdx::TreeSlot) * node_count + node] = tree_slot;
    node_valid[node] = real && depth < params.lookahead_count ? 1u : 0u;

    memory.candidate_depths[node] = depth;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint node = 0; node < node_count; ++node) {
    if (memory.candidate_depths[node] >= params.candidate_depth_count) {
      continue;
    }
    const uint source = memory.candidate_depths[node] * candidates;
    const uint destination = node * candidates;
    for (uint index = lid; index < candidates; index += ROUND_THREADS) {
      node_candidate_ids[destination + index] = candidate_ids[source + index];
    }
  }
}
