#include "../common/mega.h"
#include "../generated/matmul.h"
#include "../generated/trie.h"
#include "moe_common.h"

#define MOE_SIMDGROUPS 4

using uzu::matmul::MetalMatmul;

constexpr bool is_mxu(MetalMatmul matmul) {
  switch (matmul) {
  case MetalMatmul::Mxu16x16x16:
  case MetalMatmul::Mxu8x16x16:
    return true;
  case MetalMatmul::Simd:
  case MetalMatmul::SimdMat8x8x8:
    return false;
  }
}

constexpr uint matrix_side(MetalMatmul matmul) { return is_mxu(matmul) ? 16u : 8u; }

struct MoeShape {
  uint batch, model_dim, hidden_dim, num_shared, num_routed, num_routed_active;
  bool has_shared_gate, has_bias, group_routes, tiled_weights;
  MoeExpertFormat expert_format;
  uzu::moe::MoeRoutingMode routing_mode;
  float weight_scale;
  ExpertActivation activation;

  METAL_FUNC uint num_active() const { return num_shared + num_routed_active; }
  METAL_FUNC uint hidden_blocks() const { return hidden_dim / 32u; }
  METAL_FUNC uint hidden_ready_blocks() const {
    return expert_format == MoeExpertFormat::MiraiS ? (hidden_dim / 128u) : (hidden_dim / 32u);
  }
  METAL_FUNC uint down_block_width() const { return expert_format == MoeExpertFormat::MiraiS ? 128u : 32u; }
};

struct RouterSchedule {
  uint workers, row_tiles, token_tiles, tiles, k_splits;
};

struct MoeCtx {
  const device uint4* input_pkts;
  const constant uzu::moe::MoeWeights* w;
  const device MoeTailBitingExpert* tb_up;
  const device MoeTailBitingExpert* tb_down;
  device atomic_float* logits;
  device atomic_uint* arrivals;
  device atomic_uint* expert_counts;
  coherent(device) device uint* routed_work;
  coherent(device) device uint* grouped_pairs;
  coherent(device) device uint* expert_ids;
  coherent(device) device float* expert_scores;
  coherent(device) device bfloat* hidden_output;
  coherent(device) device uchar* rotated_input;
  coherent(device) device float2* input_scales;
  coherent(device) device float2* hidden_scales;
  coherent(device) device bfloat* up_gate_tmp;
  device atomic_float* down_accum;
  device bfloat* output;
  threadgroup float* tgm;
  MoeShape sh;

  METAL_FUNC const device uint4* router_weight_pkts() const {
    return reinterpret_cast<const device uint4*>(w->router_weights);
  }

  METAL_FUNC const coherent(device) device uint4* expert_input_pkts() const {
    return sh.expert_format == MoeExpertFormat::MiraiS
               ? reinterpret_cast<const coherent(device) device uint4*>(rotated_input)
               : reinterpret_cast<const coherent(device) device uint4*>(input_pkts);
  }

  METAL_FUNC ExpertSlice up_expert(uint e) const {
    return expert_projection<true>(*w, e, sh.num_shared, sh.model_dim, 2 * sh.hidden_dim, sh.expert_format);
  }

  METAL_FUNC ExpertSlice down_expert(uint e) const {
    return expert_projection<false>(*w, e, sh.num_shared, sh.hidden_dim, sh.model_dim, sh.expert_format);
  }

  METAL_FUNC TailBitingSlice up_tail_biting(uint e) const {
    return tail_biting_projection<true>(*w, tb_up, e, sh.num_shared, sh.model_dim, 2 * sh.hidden_dim);
  }

  METAL_FUNC TailBitingSlice down_tail_biting(uint e) const {
    return tail_biting_projection<false>(*w, tb_down, e, sh.num_shared, sh.hidden_dim, sh.model_dim);
  }

  METAL_FUNC device atomic_uint* active_expert_count() const { return expert_counts + sh.num_routed; }

  METAL_FUNC coherent(device) device uint* active_experts() const { return routed_work; }

  METAL_FUNC uint routed_chunks() const {
    if (!sh.group_routes)
      return sh.batch * sh.num_routed_active;
    return atomic_load_explicit(active_expert_count(), memory_order_relaxed);
  }

  METAL_FUNC const coherent(device) device uint4* hidden_pkts() const {
    return reinterpret_cast<const coherent(device) device uint4*>(hidden_output);
  }
};

struct BatchSync {
  alignas(64) atomic_uint pairs_ready;
  alignas(64) atomic_uint hidden_ready;
  alignas(64) atomic_uint output_ready;
  alignas(64) atomic_uint gate_up_queue;
  alignas(64) atomic_uint down_queue;
  alignas(64) atomic_uint accum_cleared;
};
static_assert(sizeof(BatchSync) == 6 * 64);

// MoeMega only runs for batch <= 32, so each shared or routed expert fits in a single <= 32-token chunk.
METAL_FUNC WorkChunk decode_shared_work(uint idx, uint blocks_per_chunk, uint batch) {
  uint expert = idx / blocks_per_chunk;
  return WorkChunk{expert, idx % blocks_per_chunk, expert, batch, false};
}

METAL_FUNC WorkChunk decode_work_chunk(uint b, uint blocks_per_chunk, MoeCtx ctx) {
  uint shared_blocks = ctx.sh.num_shared * blocks_per_chunk;
  if (b < shared_blocks)
    return decode_shared_work(b, blocks_per_chunk, ctx.sh.batch);

  uint index = (b - shared_blocks) / blocks_per_chunk;
  if (!ctx.sh.group_routes) {
    uint token = index / ctx.sh.num_routed_active, slot = ctx.sh.num_shared + index % ctx.sh.num_routed_active;
    return WorkChunk{
        ctx.expert_ids[token * ctx.sh.num_active() + slot],
        b % blocks_per_chunk,
        (token << 8) | slot,
        1,
        false
    };
  }

  uint e = ctx.active_experts()[index];
  uint count = atomic_load_explicit(ctx.expert_counts + e, memory_order_relaxed);
  return WorkChunk{ctx.sh.num_shared + e, b % blocks_per_chunk, e * ctx.sh.batch, count, true};
}

template <typename F>
METAL_FUNC void for_each_expert_block(
    MoeCtx ctx,
    uint blocks,
    uint begin,
    device atomic_uint* queue,
    uint workers,
    uint worker,
    uint sg,
    uint lane,
    F f
) {
  uint chunks = ctx.sh.num_shared + ctx.routed_chunks();
  uint end = chunks * blocks;
  if (begin >= end)
    return;
  uint total = end - begin;
  uint step = total >= workers * 32u ? min(blocks, 4u) : 1u;
  for_each_work(
      begin,
      end,
      workers,
      worker,
      step,
      [&] { return steal_threadgroup_work(queue, reinterpret_cast<threadgroup uint*>(ctx.tgm), step, sg, lane); },
      [&](uint b, bool first) {
        if (!first)
          threadgroup_barrier(mem_flags::mem_threadgroup);
        f(decode_work_chunk(b, blocks, ctx));
      }
  );
}

METAL_FUNC void write_router_logit(MoeCtx ctx, uint expert, uint token, float value, bool accumulate) {
  uint index = token * ctx.sh.num_routed + expert;
  if (accumulate)
    atomic_fetch_add_explicit(ctx.logits + index, value, memory_order_relaxed);
  else
    atomic_store_explicit(ctx.logits + index, value, memory_order_relaxed);
}

METAL_FUNC float shared_gate_logit(MoeCtx ctx, uint token, uint lane) {
  return shared_gate_logit(ctx.input_pkts + size_t(token) * (ctx.sh.model_dim / 8), *ctx.w, ctx.sh.model_dim, lane);
}

METAL_FUNC void record_routed_pair(MoeCtx ctx, uint token, uint slot, uint expert) {
  if (!ctx.sh.group_routes)
    return;
  uint pos = atomic_fetch_add_explicit(ctx.expert_counts + expert, 1u, memory_order_relaxed);
  ctx.grouped_pairs[expert * ctx.sh.batch + pos] = (token << 8) | slot;
  if (pos == 0) {
    uint index = atomic_fetch_add_explicit(ctx.active_expert_count(), 1u, memory_order_relaxed);
    ctx.active_experts()[index] = expert;
  }
}

METAL_FUNC void route_token(MoeCtx ctx, uint token, uint lane) {
  auto ids = ctx.expert_ids + token * ctx.sh.num_active();
  auto scores = ctx.expert_scores + token * ctx.sh.num_active();
  if (ctx.sh.num_shared > 0 && !ctx.sh.has_shared_gate) {
    SPECIALIZED_STRIDED_FOR(uint, s, lane, 32u, ctx.sh.num_shared) {
      ids[s] = s;
      scores[s] = 1.0f;
    }
  }

  MoeRouter router{
      ctx.sh.num_shared,
      ctx.sh.num_routed,
      ctx.sh.num_routed_active,
      ctx.sh.routing_mode,
      ctx.sh.weight_scale,
      ctx.w->expert_bias
  };
  router.select(ctx.logits + token * ctx.sh.num_routed, ids, scores, lane, [&](uint slot, uint expert) {
    record_routed_pair(ctx, token, slot, expert);
  });
}

struct TreeSetTgm {
  float w_node[16];
  float max_s[16];
  float inv_own[16];
  float kth_s[16];
  uint kth_idx[16];
  float v_next[16];
  float theta[16];
  float inv_k[16];
  float red_val[4];
  uint red_idx[4];
  uint in_s_mask[8];
  uint s_list[32];
  float w_total;
  float weighted_k;
  uint pref_len;
};

// Retained-mass floor expert-set selection across all tree nodes (runs on 1 TG = 128 threads, 2 experts/thread).
template <bool N_LE_8>
METAL_FUNC void route_tree_set(
    MoeCtx ctx,
    device BatchSync& sync,
    const device uzu::trie::TrieNode* trie,
    float mass_floor,
    device atomic_uint* prefetch_experts,
    uint sg,
    uint lane
) {
  constexpr float KAPPA = 1e-3f;
  const uint tid = sg * 32u + lane;
  const uint N = ctx.sh.batch;
  const uint E = ctx.sh.num_routed;
  const uint K = ctx.sh.num_routed_active;
  const uint k_eff = min(K, E);
  const uint num_shared = ctx.sh.num_shared;
  const uint num_active = ctx.sh.num_active();
  const device float* logits_ro = reinterpret_cast<const device float*>(ctx.logits);
  threadgroup TreeSetTgm& st = *reinterpret_cast<threadgroup TreeSetTgm*>(ctx.tgm);
  threadgroup atomic_uint* pref_tg_atomic = reinterpret_cast<threadgroup atomic_uint*>(&st.pref_len);

  auto announce_prefetch = [&](uint expert) {
    if (prefetch_experts != nullptr) {
      uint slot = atomic_fetch_add_explicit(pref_tg_atomic, 1u, memory_order_relaxed);
      if (slot < 256u) {
        atomic_exchange_explicit(prefetch_experts + slot, expert + 1u, memory_order_relaxed);
      }
    }
  };

  // Step 0: load node weights (square roots of the reach) and initialize TGM state.
  if (sg == 0u) {
    float w = lane < N ? trie[lane].acceptance_probability : 0.0f;
    w = (isfinite(w) && w > 0.0f) ? sqrt(w) : 0.0f;
    float w_sum = simd_sum(w);
    if (w_sum <= 0.0f) {
      w = lane < N ? 1.0f : 0.0f;
      w_sum = float(N);
    }
    if (lane < N) {
      st.w_node[lane] = w;
      st.theta[lane] = 0.0f;
      st.inv_k[lane] = 1.0f / KAPPA;
    }
    if (lane < 8u) {
      st.in_s_mask[lane] = 0u;
    }
    if (lane == 0u) {
      st.w_total = w_sum;
      st.weighted_k = 0.0f;
      st.pref_len = 0u;
    }
  }

  // Step 1: per-node max logit, top-K own softmax mass, (K+1)-th value v_next, and K-th threshold.
  if constexpr (N_LE_8) {
    const uint half_id = lane >> 4u;
    const uint sub_lane = lane & 15u;
    const uint n = sg * 2u + half_id;
    if (n < N) {
      const device float* row_logits = logits_ro + n * E;
      float held[16];
      float local_max = -INFINITY;
      UZU_UNROLL(full)
      for (uint i = 0; i < 16u; ++i) {
        uint e = i * 16u + sub_lane;
        float s = e < E ? row_logits[e] : -INFINITY;
        held[i] = s;
        local_max = max(local_max, s);
      }
      auto half_max = [](float v) {
        v = max(v, simd_shuffle_xor(v, 1u));
        v = max(v, simd_shuffle_xor(v, 2u));
        v = max(v, simd_shuffle_xor(v, 4u));
        v = max(v, simd_shuffle_xor(v, 8u));
        return v;
      };
      auto half_max_logit = [](Logit v) {
        UZU_UNROLL(full)
        for (uint off = 1u; off <= 8u; off <<= 1u) {
          float ov = simd_shuffle_xor(v.value, off);
          uint oi = simd_shuffle_xor(v.index, off);
          if (ov > v.value || (ov == v.value && oi < v.index)) {
            v = {ov, oi};
          }
        }
        return v;
      };
      float row_max = half_max(local_max);
      float own_exp_sum = 0.0f;
      Logit kth_winner = Logit::LOWEST;
      for (uint rank = 0; rank < k_eff; ++rank) {
        Logit best = Logit::LOWEST;
        UZU_UNROLL(full)
        for (uint i = 0; i < 16u; ++i)
          best = held[i] > best.value ? Logit{held[i], i * 16u + sub_lane} : best;
        Logit winner = half_max_logit(best);
        kth_winner = winner;
        if (winner.value > -INFINITY)
          own_exp_sum += exp(winner.value - row_max);
        UZU_UNROLL(full)
        for (uint i = 0; i < 16u; ++i)
          held[i] = (i * 16u + sub_lane == winner.index) ? -INFINITY : held[i];
      }
      float next_max = -INFINITY;
      UZU_UNROLL(full)
      for (uint i = 0; i < 16u; ++i)
        next_max = max(next_max, held[i]);
      float next_s = half_max(next_max);
      float inv_sum = own_exp_sum > 0.0f ? (1.0f / own_exp_sum) : 0.0f;
      if (sub_lane == 0u) {
        st.max_s[n] = row_max;
        st.inv_own[n] = inv_sum;
        st.kth_s[n] = kth_winner.value;
        st.kth_idx[n] = kth_winner.index;
        st.v_next[n] = isfinite(next_s) ? (exp(next_s - row_max) * inv_sum) : 0.0f;
      }
    }
  } else {
    for (uint n = sg; n < N; n += 4u) {
      const device float* row_logits = logits_ro + n * E;
      float held[8];
      float local_max = -INFINITY;
      UZU_UNROLL(full)
      for (uint i = 0; i < 8u; ++i) {
        uint e = i * 32u + lane;
        float s = e < E ? row_logits[e] : -INFINITY;
        held[i] = s;
        local_max = max(local_max, s);
      }
      float row_max = simd_max(local_max);

      float own_exp_sum = 0.0f;
      Logit kth_winner = Logit::LOWEST;
      for (uint rank = 0; rank < k_eff; ++rank) {
        Logit best = Logit::LOWEST;
        UZU_UNROLL(full)
        for (uint i = 0; i < 8u; ++i)
          best = held[i] > best.value ? Logit{held[i], i * 32u + lane} : best;
        Logit winner = SimdReduceMaxLogit::simd_reduce(best);
        kth_winner = winner;
        if (winner.value > -INFINITY)
          own_exp_sum += exp(winner.value - row_max);
        UZU_UNROLL(full)
        for (uint i = 0; i < 8u; ++i)
          held[i] = (i * 32u + lane == winner.index) ? -INFINITY : held[i];
      }
      float next_max = -INFINITY;
      UZU_UNROLL(full)
      for (uint i = 0; i < 8u; ++i)
        next_max = max(next_max, held[i]);
      float next_s = simd_max(next_max);
      float inv_sum = own_exp_sum > 0.0f ? (1.0f / own_exp_sum) : 0.0f;
      if (lane == 0u) {
        st.max_s[n] = row_max;
        st.inv_own[n] = inv_sum;
        st.kth_s[n] = kth_winner.value;
        st.kth_idx[n] = kth_winner.index;
        st.v_next[n] = isfinite(next_s) ? (exp(next_s - row_max) * inv_sum) : 0.0f;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Step 2: load expert values v0[N], v1[N] into registers (2 experts/thread) & announce mandatory experts.
  constexpr uint MAX_N = N_LE_8 ? 8u : 16u;
  const uint e0 = tid;
  const uint e1 = tid + 128u;
  const bool has0 = e0 < E;
  const bool has1 = e1 < E;
  const float w_total = st.w_total;
  const float w_target = mass_floor * w_total;
  const float mand_limit = (1.0f - mass_floor) * w_total;

  float v0[MAX_N];
  float v1[MAX_N];
  float mand0 = 0.0f;
  float mand1 = 0.0f;
  UZU_UNROLL(full)
  for (uint n = 0; n < MAX_N; ++n) {
    if (n >= N) {
      v0[n] = 0.0f;
      v1[n] = 0.0f;
      continue;
    }
    const device float* row_logits = logits_ro + n * E;
    float rm = st.max_s[n];
    float io = st.inv_own[n];
    float ks = st.kth_s[n];
    uint ki = st.kth_idx[n];
    float vn = st.v_next[n];
    float wn = st.w_node[n];
    if (has0) {
      float s = row_logits[e0];
      float v = exp(s - rm) * io;
      v0[n] = v;
      if (s > ks || (s == ks && e0 <= ki)) {
        mand0 += wn * max(v - vn, 0.0f);
      }
    } else {
      v0[n] = 0.0f;
    }
    if (has1) {
      float s = row_logits[e1];
      float v = exp(s - rm) * io;
      v1[n] = v;
      if (s > ks || (s == ks && e1 <= ki)) {
        mand1 += wn * max(v - vn, 0.0f);
      }
    } else {
      v1[n] = 0.0f;
    }
  }

  bool prefetched0 = false;
  bool prefetched1 = false;
  if (has0 && mand0 > mand_limit) {
    announce_prefetch(e0);
    prefetched0 = true;
  }
  if (has1 && mand1 > mand_limit) {
    announce_prefetch(e1);
    prefetched1 = true;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Step 3: greedy log-utility expert set growth (2 TG barriers per step, branchless native log2).
  bool in_s0 = false;
  bool in_s1 = false;
  float bk0 = 0.0f, bk1 = 0.0f, bk2 = 0.0f, bk3 = 0.0f;
  float bk4 = 0.0f, bk5 = 0.0f, bk6 = 0.0f, bk7 = 0.0f;
  float kept_mass_n = 0.0f;
  uint s_size = 0u;

  while (k_eff > 0u && (s_size == 0u || st.weighted_k < w_target)) {
    float d0 = 0.0f;
    if (has0 && !in_s0) {
      UZU_UNROLL(full)
      for (uint n = 0; n < MAX_N; ++n) {
        if (n >= N)
          break;
        float gain = max(v0[n] - st.theta[n], 0.0f);
        d0 = fma(st.w_node[n], log2(fma(gain, st.inv_k[n], 1.0f)), d0);
      }
    }
    float d1 = 0.0f;
    if (has1 && !in_s1) {
      UZU_UNROLL(full)
      for (uint n = 0; n < MAX_N; ++n) {
        if (n >= N)
          break;
        float gain = max(v1[n] - st.theta[n], 0.0f);
        d1 = fma(st.w_node[n], log2(fma(gain, st.inv_k[n], 1.0f)), d1);
      }
    }

    Logit local_best = {0.0f, 0xffffffffu};
    if (d0 > local_best.value) {
      local_best = {d0, e0};
    }
    if (d1 > local_best.value) {
      local_best = {d1, e1};
    }
    Logit sg_best = SimdReduceMaxLogit::simd_reduce(local_best);
    if (lane == 0u) {
      st.red_val[sg] = sg_best.value;
      st.red_idx[sg] = sg_best.index;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float best_d = 0.0f;
    uint best_e = 0xffffffffu;
    UZU_UNROLL(full)
    for (uint g = 0u; g < 4u; ++g) {
      float rv = st.red_val[g];
      uint ri = st.red_idx[g];
      if (rv > best_d || (rv == best_d && ri < best_e)) {
        best_d = rv;
        best_e = ri;
      }
    }
    if (best_e == 0xffffffffu || best_d <= 0.0f) {
      break;
    }

    if (has0 && e0 == best_e) {
      in_s0 = true;
      st.in_s_mask[best_e >> 5u] |= (1u << (best_e & 31u));
      if (s_size < 32u)
        st.s_list[s_size] = best_e;
      if (!prefetched0) {
        announce_prefetch(best_e);
        prefetched0 = true;
      }
    } else if (has1 && e1 == best_e) {
      in_s1 = true;
      st.in_s_mask[best_e >> 5u] |= (1u << (best_e & 31u));
      if (s_size < 32u)
        st.s_list[s_size] = best_e;
      if (!prefetched1) {
        announce_prefetch(best_e);
        prefetched1 = true;
      }
    }

    if (sg == 0u) {
      float node_w_gain = 0.0f;
      if (lane < N) {
        float c = exp(logits_ro[lane * E + best_e] - st.max_s[lane]) * st.inv_own[lane];
        float gain = max(c - bk0, 0.0f);
        if (gain > 0.0f) {
          if (k_eff == 1u) {
            bk0 = max(bk0, c);
          } else {
            bk0 = max(bk0, min(bk1, c));
            if (k_eff == 2u) {
              bk1 = max(bk1, c);
            } else {
              bk1 = max(bk1, min(bk2, c));
              if (k_eff == 3u) {
                bk2 = max(bk2, c);
              } else {
                bk2 = max(bk2, min(bk3, c));
                if (k_eff == 4u) {
                  bk3 = max(bk3, c);
                } else {
                  bk3 = max(bk3, min(bk4, c));
                  if (k_eff == 5u) {
                    bk4 = max(bk4, c);
                  } else {
                    bk4 = max(bk4, min(bk5, c));
                    if (k_eff == 6u) {
                      bk5 = max(bk5, c);
                    } else {
                      bk5 = max(bk5, min(bk6, c));
                      if (k_eff == 7u) {
                        bk6 = max(bk6, c);
                      } else {
                        bk6 = max(bk6, min(bk7, c));
                        bk7 = max(bk7, c);
                      }
                    }
                  }
                }
              }
            }
          }
          kept_mass_n += gain;
          st.theta[lane] = bk0;
          st.inv_k[lane] = 1.0f / max(kept_mass_n, KAPPA);
          node_w_gain = st.w_node[lane] * gain;
        }
      }
      float step_w_gain = simd_sum(node_w_gain);
      if (lane == 0u) {
        st.weighted_k += step_w_gain;
      }
    }
    s_size += 1u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Step 4: route each token to its top-min(k_eff, s_size) experts inside S.
  const uint k_actual = min(k_eff, s_size);
  if (N_LE_8 && s_size <= 16u) {
    const uint half_id = lane >> 4u;
    const uint sub_lane = lane & 15u;
    const uint n = sg * 2u + half_id;
    const uint my_e = sub_lane < s_size ? st.s_list[sub_lane] : 0xffffffffu;
    if (n < N) {
      auto ids = ctx.expert_ids + n * num_active;
      auto scores = ctx.expert_scores + n * num_active;
      if (num_shared > 0u && !ctx.sh.has_shared_gate) {
        for (uint s = sub_lane; s < num_shared; s += 16u) {
          ids[s] = s;
          scores[s] = 1.0f;
        }
      }
      const device float* row_logits = logits_ro + n * E;
      float held = my_e != 0xffffffffu ? row_logits[my_e] : -INFINITY;
      uint winner_id = 0u;
      float winner_key = -INFINITY;
      for (uint rank = 0; rank < k_actual; ++rank) {
        Logit v = {held, my_e};
        UZU_UNROLL(full)
        for (uint off = 1u; off <= 8u; off <<= 1u) {
          float ov = simd_shuffle_xor(v.value, off);
          uint oi = simd_shuffle_xor(v.index, off);
          if (ov > v.value || (ov == v.value && oi < v.index)) {
            v = {ov, oi};
          }
        }
        if (sub_lane == rank) {
          winner_id = v.index;
          winner_key = v.value;
        }
        held = (my_e == v.index) ? -INFINITY : held;
      }
      float max_score = sub_lane < k_actual ? winner_key : -INFINITY;
      UZU_UNROLL(full)
      for (uint off = 1u; off <= 8u; off <<= 1u)
        max_score = max(max_score, simd_shuffle_xor(max_score, off));
      float w = sub_lane < k_actual ? exp(winner_key - max_score) : 0.0f;
      float w_sum = w;
      UZU_UNROLL(full)
      for (uint off = 1u; off <= 8u; off <<= 1u)
        w_sum += simd_shuffle_xor(w_sum, off);
      if (sub_lane < k_actual) {
        uint slot = num_shared + sub_lane;
        ids[slot] = num_shared + winner_id;
        scores[slot] = w_sum > 0.0f ? (w * ctx.sh.weight_scale / w_sum) : 0.0f;
        record_routed_pair(ctx, n, slot, winner_id);
      } else if (sub_lane < K) {
        uint slot = num_shared + sub_lane;
        ids[slot] = 0xffffffffu;
        scores[slot] = 0.0f;
      }
    }
  } else if (s_size <= 32u) {
    const uint my_e = lane < s_size ? st.s_list[lane] : 0xffffffffu;
    for (uint n = sg; n < N; n += 4u) {
      auto ids = ctx.expert_ids + n * num_active;
      auto scores = ctx.expert_scores + n * num_active;
      if (num_shared > 0u && !ctx.sh.has_shared_gate) {
        SPECIALIZED_STRIDED_FOR(uint, s, lane, 32u, num_shared) {
          ids[s] = s;
          scores[s] = 1.0f;
        }
      }
      const device float* row_logits = logits_ro + n * E;
      float held = my_e != 0xffffffffu ? row_logits[my_e] : -INFINITY;
      uint winner_id = 0u;
      float winner_key = -INFINITY;
      for (uint rank = 0; rank < k_actual; ++rank) {
        Logit best = {held, my_e};
        Logit winner = SimdReduceMaxLogit::simd_reduce(best);
        if (lane == rank) {
          winner_id = winner.index;
          winner_key = winner.value;
        }
        held = (my_e == winner.index) ? -INFINITY : held;
      }
      float max_score = simd_max(lane < k_actual ? winner_key : -INFINITY);
      float w = lane < k_actual ? exp(winner_key - max_score) : 0.0f;
      float w_sum = simd_sum(w);
      if (lane < k_actual) {
        uint slot = num_shared + lane;
        ids[slot] = num_shared + winner_id;
        scores[slot] = w_sum > 0.0f ? (w * ctx.sh.weight_scale / w_sum) : 0.0f;
        record_routed_pair(ctx, n, slot, winner_id);
      } else if (lane < K) {
        uint slot = num_shared + lane;
        ids[slot] = 0xffffffffu;
        scores[slot] = 0.0f;
      }
    }
  } else {
    for (uint n = sg; n < N; n += 4u) {
      auto ids = ctx.expert_ids + n * num_active;
      auto scores = ctx.expert_scores + n * num_active;
      if (num_shared > 0u && !ctx.sh.has_shared_gate) {
        SPECIALIZED_STRIDED_FOR(uint, s, lane, 32u, num_shared) {
          ids[s] = s;
          scores[s] = 1.0f;
        }
      }
      const device float* row_logits = logits_ro + n * E;
      float held[8];
      UZU_UNROLL(full)
      for (uint i = 0; i < 8u; ++i) {
        uint e = i * 32u + lane;
        bool allowed = e < E && ((st.in_s_mask[e >> 5u] >> (e & 31u)) & 1u) != 0u;
        held[i] = allowed ? row_logits[e] : -INFINITY;
      }

      uint winner_id = 0u;
      float winner_key = -INFINITY;
      for (uint rank = 0; rank < k_actual; ++rank) {
        Logit best = Logit::LOWEST;
        UZU_UNROLL(full)
        for (uint i = 0; i < 8u; ++i)
          best = held[i] > best.value ? Logit{held[i], i * 32u + lane} : best;
        Logit winner = SimdReduceMaxLogit::simd_reduce(best);
        if (lane == rank) {
          winner_id = winner.index;
          winner_key = winner.value;
        }
        UZU_UNROLL(full)
        for (uint i = 0; i < 8u; ++i)
          held[i] = (i * 32u + lane == winner.index) ? -INFINITY : held[i];
      }

      float max_score = simd_max(lane < k_actual ? winner_key : -INFINITY);
      float w = lane < k_actual ? exp(winner_key - max_score) : 0.0f;
      float w_sum = simd_sum(w);
      if (lane < k_actual) {
        uint slot = num_shared + lane;
        ids[slot] = num_shared + winner_id;
        scores[slot] = w_sum > 0.0f ? (w * ctx.sh.weight_scale / w_sum) : 0.0f;
        record_routed_pair(ctx, n, slot, winner_id);
      } else if (lane < K) {
        uint slot = num_shared + lane;
        ids[slot] = 0xffffffffu;
        scores[slot] = 0.0f;
      }
    }
  }

  threadgroup_barrier(mem_flags::mem_device);
  if (sg == 0u && lane == 0u) {
    atomic_store_explicit(&sync.pairs_ready, ctx.sh.batch, memory_order_release, mem_flags::mem_device);
  }
}

// Stream shared_down (during Steps 1-2) and announced routed gate/up weights (during Step 3-4) into SLC
// using coalesced 512B BypassL1L2 loads (matching `read_ahead`: fills SLC without polluting GPU L1/L2).
METAL_FUNC void prefetch_tree_set(
    MoeCtx ctx,
    device BatchSync& sync,
    device atomic_uint* prefetch_experts,
    uint prefetcher_id,
    uint num_prefetchers,
    uint sg,
    uint lane
) {
  const uint tid = sg * 32u + lane;
  const uint N = ctx.sh.batch;
  threadgroup uint* next_e_tg = reinterpret_cast<threadgroup uint*>(ctx.tgm);
  uint cursor = 0u;
  uint4 sink = uint4(0);
  const uint total_sgs = num_prefetchers * MOE_SIMDGROUPS;
  const uint my_sg = prefetcher_id * MOE_SIMDGROUPS + sg;

  // Immediately stream shared_down into SLC while `route_tree_set` runs Steps 1-2 (before routed experts are
  // announced).
  if (ctx.sh.num_shared > 0u) {
    for (uint s = 0u; s < ctx.sh.num_shared; ++s) {
      if (ctx.sh.expert_format == MoeExpertFormat::MiraiS) {
        TailBitingSlice tb = ctx.down_tail_biting(s);
        uint total_pkts = ((tb.in_dim / 16u) * (tb.out_dim / 16u) * tb.tile_words) / 4u;
        const device uint4* pkts = reinterpret_cast<const device uint4*>(tb.codes);
        uint total_blocks = total_pkts / 32u;
        for (uint b = my_sg; b < total_blocks; b += total_sgs) {
          sink ^= load_cache_control<CachePolicy::BypassL1L2>(pkts + b * 32u + lane);
        }
      } else {
        ExpertSlice down = ctx.down_expert(s);
        uint down_blocks = (down.out_dim * down.row_u32_stride) / 128u;
        const device uint4* down_pkts = reinterpret_cast<const device uint4*>(down.w);
        for (uint b = my_sg; b < down_blocks; b += total_sgs) {
          sink ^= load_cache_control<CachePolicy::BypassL1L2>(down_pkts + b * 32u + lane);
        }
      }
    }
  }

  for (;;) {
    if (tid == 0u) {
      uint chosen = 0xfffffffeU;
      if (atomic_fetch_add_explicit(&sync.pairs_ready, 0u, memory_order_relaxed) >= N) {
        chosen = 0xffffffffu;
      } else if (cursor < 256u) {
        uint val = atomic_fetch_add_explicit(prefetch_experts + cursor, 0u, memory_order_relaxed);
        if (val != 0u) {
          chosen = val - 1u;
          cursor++;
        }
      }
      *next_e_tg = chosen;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint e = *next_e_tg;
    if (e == 0xffffffffu) {
      break;
    }
    if (e != 0xfffffffeU) {
      if (ctx.sh.expert_format == MoeExpertFormat::MiraiS) {
        TailBitingSlice tb = ctx.up_tail_biting(ctx.sh.num_shared + e);
        uint total_pkts = ((tb.in_dim / 16u) * (tb.out_dim / 16u) * tb.tile_words) / 4u;
        const device uint4* pkts = reinterpret_cast<const device uint4*>(tb.codes);
        uint total_blocks = total_pkts / 32u;
        for (uint b = my_sg; b < total_blocks; b += total_sgs) {
          sink ^= load_cache_control<CachePolicy::BypassL1L2>(pkts + b * 32u + lane);
        }
      } else {
        ExpertSlice up = ctx.up_expert(ctx.sh.num_shared + e);
        uint up_blocks = (up.out_dim * up.row_u32_stride) / 128u;
        const device uint4* up_pkts = reinterpret_cast<const device uint4*>(up.w);
        for (uint b = my_sg; b < up_blocks; b += total_sgs) {
          sink ^= load_cache_control<CachePolicy::BypassL1L2>(up_pkts + b * 32u + lane);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // Ensure compiler does not elide BypassL1L2 prefetch loads (same idiom as `read_ahead`).
  ctx.tgm[tid] = as_type<float>(sink.x ^ sink.y ^ sink.z ^ sink.w);
}

template <uint SIDE, bool N_LE_8>
METAL_FUNC void route_matrix_batch(
    MoeCtx ctx,
    device BatchSync& sync,
    RouterSchedule rs,
    bool has_tree_set,
    const device uzu::trie::TrieNode* trie,
    float mass_floor,
    uint shared_done,
    uint worker,
    uint sg,
    uint lane
) {
  MoeShape sh = ctx.sh;
  uint panels = sh.batch > SIDE ? 2u : 1u;
  uint row_groups = div_ceil(rs.row_tiles, 4u);
  uint expected = rs.row_tiles * rs.k_splits;
  ushort2 cell = lane_cell(lane);

  for (uint job = worker; job < rs.tiles * rs.k_splits; job += rs.workers) {
    uint tile = job % rs.tiles, part = job / rs.tiles;
    uint rt = (tile % row_groups) * 4 + sg;
    if (rt >= rs.row_tiles)
      continue;
    uint tok_tile = tile / row_groups, token = tok_tile * panels * SIDE;
    uint live = min(panels * SIDE, sh.batch - token);
    uint row = rt * SIDE;
    uint end_row = sh.num_routed;

    constexpr uint block_cols = SIDE == 16 ? 64u : 32u;
    uint blocks = div_ceil(sh.model_dim, block_cols);
    Tile<SIDE> sums[2] = {};
    for (uint block = part * blocks / rs.k_splits; block < (part + 1) * blocks / rs.k_splits; ++block) {
      uint k = block * block_cols, stripe = k / 256;
      uint packets = stripe_columns(sh.model_dim, stripe) / 8;
      auto w = [&](uint r, uint pkt) {
        uint expert = min(row + r, end_row - 1);
        return sh.model_dim % 256 == 0 || pkt < packets
                   ? load_cache_control<CachePolicy::BypassL1L2>(
                         ctx.router_weight_pkts() + stripe * 32 * sh.num_routed + expert * packets + pkt
                     )
                   : uint4(0);
      };
      auto x = [&](uint t, uint pkt) {
        uint tok = token + min(t, live - 1);
        return sh.model_dim % 256 == 0 || pkt < packets ? ctx.input_pkts[tok * (sh.model_dim / 8) + stripe * 32 + pkt]
                                                        : uint4(0);
      };
      router_mma(x, w, (k % 256) / 8 + cell.y, panels, lane, sums);
    }

    constexpr uint span = SIDE / 4;
    UZU_UNROLL(full)
    for (uint p = 0; p < 2; ++p) {
      if (p >= panels)
        break;
      UZU_UNROLL(full)
      for (uint i = 0; i < SIDE * SIDE / 32; ++i) {
        uint t = p * SIDE + cell.x + (i / span) * 8, expert = row + cell.y * span + i % span;
        if (t < live && expert < end_row) {
          float bias = sh.has_bias && part == 0 ? float(ctx.w->router_bias[expert]) : 0.0f;
          write_router_logit(ctx, expert, token + t, sums[p][i] + bias, rs.k_splits > 1);
        }
      }
    }
    simdgroup_barrier(mem_flags::mem_device);
    if (lane == 0)
      grid_publish(ctx.arrivals + tok_tile * 16);
  }

  uint groups = div_ceil(sh.batch, 4u), groups_per_tile = panels * SIDE / 4;
  if (has_tree_set) {
    device atomic_uint* prefetch_experts = ctx.arrivals - 256u;
    const uint selector = min(rs.tiles * rs.k_splits + shared_done, rs.workers - 1u);
    if (worker == selector) {
      if (sh.has_shared_gate) {
        for (uint token = sg; token < sh.batch; token += 4u) {
          float shared_score = sigmoid(shared_gate_logit(ctx, token, lane));
          auto ids = ctx.expert_ids + token * sh.num_active();
          auto scores = ctx.expert_scores + token * sh.num_active();
          SPECIALIZED_STRIDED_FOR(uint, s, lane, 32u, sh.num_shared) {
            ids[s] = s;
            scores[s] = shared_score;
          }
        }
      }
      for (uint tt = 0u; tt < rs.token_tiles; ++tt)
        grid_wait(ctx.arrivals + tt * 16u, expected, sg, lane);
      route_tree_set<N_LE_8>(ctx, sync, trie, mass_floor, prefetch_experts, sg, lane);
    } else if (worker > selector) {
      for (uint tt = 0u; tt < rs.token_tiles; ++tt)
        grid_wait(ctx.arrivals + tt * 16u, expected, sg, lane);
      uint num_pf = rs.workers - 1u - selector;
      uint pf_id = worker - selector - 1u;
      prefetch_tree_set(ctx, sync, prefetch_experts, pf_id, num_pf, sg, lane);
    }
    return;
  }

  for (uint group = rs.workers - 1 - worker; group < groups; group += rs.workers) {
    uint token = group * 4 + sg;
    if (sh.has_shared_gate && token < sh.batch) {
      float shared_score = sigmoid(shared_gate_logit(ctx, token, lane));
      auto ids = ctx.expert_ids + token * sh.num_active();
      auto scores = ctx.expert_scores + token * sh.num_active();
      SPECIALIZED_STRIDED_FOR(uint, s, lane, 32u, sh.num_shared) {
        ids[s] = s;
        scores[s] = shared_score;
      }
    }
    uint tile = group / groups_per_tile;
    auto arrived = ctx.arrivals + tile * 16;
    if (sg == 0 && lane == 0) {
      while (atomic_load_explicit(arrived, memory_order_relaxed) != expected) {
      }
      atomic_thread_fence(mem_flags::mem_device, memory_order_acquire, thread_scope_device);
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (token < sh.batch) {
      route_token(ctx, token, lane);
      simdgroup_barrier(mem_flags::mem_device);
      if (lane == 0)
        grid_publish(&sync.pairs_ready);
    }
  }
}

METAL_FUNC device atomic_uint* hidden_blocks_done(MoeCtx ctx, WorkChunk w) {
  // The first token and slot identify the chunk even when several tokens selected the same expert.
  uint2 pair = w.token_slot(ctx.grouped_pairs, 0);
  return ctx.arrivals + ctx.sh.batch * 16 + sizeof(BatchSync) / sizeof(atomic_uint) + pair.x * ctx.sh.num_active() +
         pair.y;
}

// Narrow Apple11+ NAX projection: multiplies R*16 output rows by up to 8 tokens at 2x rate (16 cyc/op) via
// fgemm8x16x16.
template <uint R = 1, typename XPtr, typename InputRow, typename Store>
METAL_FUNC void project_nax_narrow(
    MoeCtx ctx,
    WorkChunk w,
    ExpertSlice mat,
    XPtr input,
    uint row0,
    uint lane,
    InputRow input_row,
    Store store
) {
  ushort2 cell = lane_cell(lane);
  auto pair = w.token_slot(ctx.grouped_pairs, min(uint(cell.x), w.chunk_m - 1));
  uint input_base = input_row(pair) * mat.row_u32_stride;

  F32x4 sum[R] = {};

  auto load_group =
      [&](uint g, uint slices, thread uint4(&words)[R], thread uchar(&zp_raw)[R][2], thread bfloat4(&sc_raw)[R]) {
        UZU_UNROLL(full)
        for (uint r = 0; r < R; ++r) {
          uint base_row = row0 + r * 16;
          const device uint* tile = mat.w + size_t(g) * 8 * mat.out_dim + base_row * (slices * 4);
          if (slices == 2)
            words[r] = load_cache_control<CachePolicy::BypassL1L2>(reinterpret_cast<const device uint4*>(tile) + lane);
          else
            words[r] = uint4(
                load_cache_control<CachePolicy::BypassL1L2>(reinterpret_cast<const device uint2*>(tile) + lane),
                0u,
                0u
            );
          if (mat.expert_format != MoeExpertFormat::Nvfp4) {
            UZU_UNROLL(full)
            for (uint h = 0; h < 2; ++h)
              zp_raw[r][h] = mat.zp[g * (mat.out_dim / 2) + (base_row + cell.x + h * 8) / 2];
            sc_raw[r] =
                *reinterpret_cast<const device bfloat4*>(mat.affine_scales() + g * mat.out_dim + base_row + cell.y * 4);
          }
        }
      };

  auto consume_group = [&](uint g,
                           uint slices,
                           const thread uint4(&words)[R],
                           const thread uchar(&zp_raw)[R][2],
                           const thread bfloat4(&sc_raw)[R]) {
    BF16x8 a0[2];
    UZU_UNROLL(full)
    for (uint k = 0; k < slices; ++k)
      a0[k] = as_type<BF16x8>(input[input_base + g * 8 + k * 4 + cell.y]);
    UZU_UNROLL(full)
    for (uint r = 0; r < R; ++r) {
      uint base_row = row0 + r * 16;
      half origin[2];
      float4 scale;
      if (mat.expert_format == MoeExpertFormat::Nvfp4) {
        origin[0] = 0;
        origin[1] = 0;
        scale = float4(mat.global_scale);
      } else {
        UZU_UNROLL(full)
        for (uint h = 0; h < 2; ++h) {
          uint row = base_row + cell.x + h * 8;
          origin[h] = as_type<half>(ushort(0x6400u | ((uint(zp_raw[r][h]) >> ((row % 2) * 4)) & 15u)));
        }
        scale = float4(sc_raw[r]);
      }
      F16x8 b0[2], b1[2];
      UZU_UNROLL(full)
      for (uint k = 0; k < slices; ++k) {
        uint pkt = g * 8 + k * 4 + cell.y;
        b0[k] = mat.unpack<true>(words[r][k * 2], origin[0], base_row + cell.x, pkt);
        b1[k] = mat.unpack<true>(words[r][k * 2 + 1], origin[1], base_row + cell.x + 8, pkt);
      }
      F32x4 product = {};
      UZU_UNROLL(full)
      for (uint k = 0; k < slices; ++k) {
        product = fgemm8x16x16(a0[k].lo, F16x8(b0[k].lo, b1[k].lo), product);
        product = fgemm8x16x16(a0[k].hi, F16x8(b0[k].hi, b1[k].hi), product);
      }
      sum[r] = fma(scale, product, sum[r]);
    }
  };

  auto accumulate_group = [&](uint g, uint slices) {
    uint4 words[R];
    uchar zp_raw[R][2];
    bfloat4 sc_raw[R];
    load_group(g, slices, words, zp_raw, sc_raw);
    consume_group(g, slices, words, zp_raw, sc_raw);
  };

  uint full_groups = mat.in_dim / 64;
  if (ctx.sh.batch <= 4) {
    // Hoist 4 uint4 weight tiles (b=1) or 2 (b=2..4) + raw zp/scales back-to-back to saturate DRAM MLP.
    auto run_hoisted = [&](auto batch_tag) {
      constexpr uint B = decltype(batch_tag)::value;
      uint g = 0;
      for (; g + B <= full_groups; g += B) {
        uint4 words[B][R];
        uchar zp_raw[B][R][2];
        bfloat4 sc_raw[B][R];
        UZU_UNROLL(full)
        for (uint u = 0; u < B; ++u)
          load_group(g + u, 2, words[u], zp_raw[u], sc_raw[u]);
        UZU_UNROLL(full)
        for (uint u = 0; u < B; ++u)
          consume_group(g + u, 2, words[u], zp_raw[u], sc_raw[u]);
      }
      for (; g < full_groups; ++g)
        accumulate_group(g, 2);
    };
    if (ctx.sh.batch == 1)
      run_hoisted(integral_constant<uint, R == 1 ? 4u : 2u>{});
    else
      run_hoisted(integral_constant<uint, 2u>{});
  } else {
    UZU_UNROLL(2)
    for (uint g = 0; g < full_groups; ++g)
      accumulate_group(g, 2);
  }
  if (mat.in_dim % 64)
    accumulate_group(full_groups, 1);

  if (cell.x < w.chunk_m) {
    UZU_UNROLL(full)
    for (uint r = 0; r < R; ++r)
      store(cell.x, r * 16 + cell.y * 4, sum[r]);
  }
}

// Scalar SIMD dot product directly over MoePrepareExperts 16-row tiles (4 K-lanes per output row).
template <uint M, typename XPtr, typename InputRow, typename Emit>
METAL_FUNC void project_tiled_simd(
    ExpertSlice mat,
    XPtr input,
    const thread uint2 (&pairs)[M],
    uint row0,
    uint lane,
    InputRow input_row,
    Emit emit
) {
  ushort2 cell = lane_cell(lane);
  uint weight_rows[2] = {row0 + cell.x, row0 + cell.x + 8};
  uint input_bases[M];
  UZU_UNROLL(full)
  for (uint t = 0; t < M; ++t)
    input_bases[t] = input_row(pairs[t]) * mat.row_u32_stride;

  float2 acc[M] = {};

  auto accumulate_group = [&](uint g, uint slices) {
    const device uint* tile = mat.w + size_t(g) * 8 * mat.out_dim + row0 * (slices * 4);
    uint4 words;
    if (slices == 2)
      words = load_cache_control<CachePolicy::BypassL1L2>(reinterpret_cast<const device uint4*>(tile) + lane);
    else
      words = uint4(
          load_cache_control<CachePolicy::BypassL1L2>(reinterpret_cast<const device uint2*>(tile) + lane),
          0u,
          0u
      );
    half origin[2];
    float2 scale;
    UZU_UNROLL(full)
    for (uint h = 0; h < 2; ++h) {
      uint row = weight_rows[h];
      origin[h] = mat.origin(g, row);
      scale[h] = mat.scale(g, row);
    }
    float2 prod[M] = {};
    UZU_UNROLL(full)
    for (uint k = 0; k < slices; ++k) {
      F16x8 b0 = mat.unpack<true>(words[k * 2], origin[0], weight_rows[0], g * 8 + k * 4 + cell.y);
      F16x8 b1 = mat.unpack<true>(words[k * 2 + 1], origin[1], weight_rows[1], g * 8 + k * 4 + cell.y);
      uint pkt = g * 8 + k * 4 + cell.y;
      UZU_UNROLL(full)
      for (uint t = 0; t < M; ++t) {
        BF16x8 a = as_type<BF16x8>(input[input_bases[t] + pkt]);
        float4 alo = float4(a.lo), ahi = float4(a.hi);
        prod[t][0] += dot(alo, float4(b0.lo)) + dot(ahi, float4(b0.hi));
        prod[t][1] += dot(alo, float4(b1.lo)) + dot(ahi, float4(b1.hi));
      }
    }
    UZU_UNROLL(full)
    for (uint t = 0; t < M; ++t)
      acc[t] = fma(scale, prod[t], acc[t]);
  };
  UZU_UNROLL(2)
  for (uint g = 0; g < mat.in_dim / 64; ++g)
    accumulate_group(g, 2);
  if (mat.in_dim % 64)
    accumulate_group(mat.in_dim / 64, 1);

  UZU_UNROLL(full)
  for (uint t = 0; t < M; ++t) {
    float2 v = acc[t];
    v += simd_shuffle_xor(v, 1u);
    v += simd_shuffle_xor(v, 8u);
    if (cell.y == 0) {
      emit(t, row0 + cell.x, v[0]);
      emit(t, row0 + cell.x + 8, v[1]);
    }
  }
}

template <MetalMatmul MATMUL, typename Projection>
METAL_FUNC void project_expert_block(WorkChunk w, Projection projection) {
  // One row uses the dot product. Multiple rows share a weight tile on the matrix unit.
  if (projection.ctx.sh.batch == 1u && !is_mxu(MATMUL)) {
    projection.dot({w.token_slot(projection.ctx.grouped_pairs, 0)});
    return;
  }
  if constexpr (MATMUL == MetalMatmul::Mxu16x16x16) {
    if (projection.ctx.sh.expert_format != MoeExpertFormat::MiraiS && projection.ctx.sh.batch <= 4 && w.chunk_m == 1) {
      projection.dot({w.token_slot(projection.ctx.grouped_pairs, 0)});
      return;
    }
  }
  if constexpr (MATMUL == MetalMatmul::Mxu8x16x16) {
    if (w.chunk_m <= 8) {
      projection.matrix_narrow(w);
      return;
    }
  }
  if constexpr (is_mxu(MATMUL)) {
    if (projection.ctx.sh.batch > 16 && w.chunk_m > 16)
      projection.template matrix<2>(w);
    else
      projection.template matrix<1>(w);
    return;
  }
  if constexpr (MATMUL == MetalMatmul::SimdMat8x8x8) {
    if (w.chunk_m > 4) {
      projection.matrix_simd8(w);
      return;
    }
  }
  for (uint i = 0; i < w.chunk_m; i += 2) {
    uint2 a = w.token_slot(projection.ctx.grouped_pairs, i);
    if (i + 1 < w.chunk_m) {
      uint2 b = w.token_slot(projection.ctx.grouped_pairs, i + 1);
      projection.dot({a, b});
    } else {
      projection.dot({a});
    }
    if ((Projection::uses_shared_output || projection.ctx.sh.expert_format == MoeExpertFormat::MiraiS) &&
        i + 2 < w.chunk_m)
      threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

template <bool INT8>
METAL_FUNC void rotate_mirai_s_input(MoeCtx ctx, uint workers, uint simdgroups, uint worker, uint sg, uint lane) {
  const uint groups_per_row = ctx.sh.model_dim / 128u;
  const uint total = ctx.sh.batch * groups_per_row;
  const device bfloat* src = reinterpret_cast<const device bfloat*>(ctx.input_pkts);
  for (uint idx = worker * simdgroups + sg; idx < total; idx += workers * simdgroups) {
    const uint token = idx / groups_per_row;
    const uint col = (idx % groups_per_row) * 128u + lane * 4u;
    const size_t base = size_t(token) * ctx.sh.model_dim + col;
    float4 v =
        hadamard::apply_signs(float4(*reinterpret_cast<const device bfloat4*>(src + base)), ctx.w->up_input_signs, col);
    v = hadamard::simdgroup_transform_vector(ushort(lane), v, 128u);
    if constexpr (INT8) {
      const auto qg = quantize_simd_group<4u>(v);
      *reinterpret_cast<coherent(device) device vec<int8_t, 4>*>(
          reinterpret_cast<coherent(device) device int8_t*>(ctx.rotated_input) + base
      ) = qg.q;
      if (lane == 0u)
        ctx.input_scales[idx] = qg.scale;
    } else {
      *reinterpret_cast<coherent(device) device bfloat4*>(
          reinterpret_cast<coherent(device) device bfloat*>(ctx.rotated_input) + base
      ) = bfloat4(v);
    }
  }
}

// Finalizes a 128-col H128 block once all 4 32-col GateUp strips for (chunk, h_block/128) have written up_gate_tmp.
// Returns true on the winning threadgroup (the 4th strip), which has populated hidden_output for this 128-col block.
template <bool INT8>
METAL_FUNC bool finish_mirai_s_gate_up(MoeCtx ctx, WorkChunk w, uint expert, uint h_block, uint sg, uint lane) {
  const MoeShape sh = ctx.sh;
  uint2 p0 = w.token_slot(ctx.grouped_pairs, 0u);
  uint chunk_id = p0.x * sh.num_active() + p0.y;
  uint h128_idx = h_block / 128u;
  uint h128_blocks = sh.hidden_dim / 128u;
  device atomic_uint* h128_base_arr =
      sh.batch == 1u
          ? (ctx.arrivals + (4u + sh.num_active()) * 16u + sh.model_dim / 32u)
          : (ctx.arrivals + sh.batch * 16u + sizeof(BatchSync) / sizeof(atomic_uint) + sh.batch * sh.num_active());
  device atomic_uint* h128_arr = h128_base_arr + chunk_id * h128_blocks + h128_idx;

  threadgroup_barrier(mem_flags::mem_device);
  threadgroup uint* won = reinterpret_cast<threadgroup uint*>(ctx.tgm);
  if (sg == 0u && lane == 0u) {
    *won = atomic_fetch_add_explicit(h128_arr, 1u, memory_order_acq_rel, mem_flags::mem_device) + 1u == 4u ? 1u : 0u;
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  if (!*won)
    return false;

  uint col = h128_idx * 128u + lane * 4u;
  auto hidden_i8 = reinterpret_cast<coherent(device) device int8_t*>(ctx.hidden_output);
  for (uint t = sg; t < w.chunk_m; t += 4u) {
    uint2 pair = w.token_slot(ctx.grouped_pairs, t);
    size_t row = size_t(pair.x) * sh.num_active() + pair.y;
    auto src = ctx.up_gate_tmp + row * (2u * sh.hidden_dim) + col;
    float4 u = float4(*reinterpret_cast<const coherent(device) device bfloat4*>(src));
    float4 g = float4(*reinterpret_cast<const coherent(device) device bfloat4*>(src + sh.hidden_dim));
    float4 h = activate_hidden_mirai_s_f32(u, g, sh.activation, *ctx.w, expert, sh.hidden_dim, col, lane);
    if constexpr (INT8) {
      const auto qg = quantize_simd_group<4u>(h);
      *reinterpret_cast<coherent(device) device vec<int8_t, 4>*>(hidden_i8 + row * sh.hidden_dim + col) = qg.q;
      if (lane == 0u)
        ctx.hidden_scales[row * h128_blocks + h128_idx] = qg.scale;
    } else {
      *reinterpret_cast<coherent(device) device bfloat4*>(ctx.hidden_output + row * sh.hidden_dim + col) = bfloat4(h);
    }
  }
  return true;
}

struct GateUpBlock {
  MoeCtx ctx;
  uint expert, h_block, sg, lane;
  static constant constexpr bool uses_shared_output = true;

  METAL_FUNC uint first_row() const { return (sg / 2) * ctx.sh.hidden_dim + h_block + (sg % 2) * 16; }

  METAL_FUNC coherent(device) device bfloat* up_gate_dst(uint2 pair, uint row_offset) const {
    return ctx.up_gate_tmp + (size_t(pair.x) * ctx.sh.num_active() + pair.y) * (2u * ctx.sh.hidden_dim) + row_offset;
  }

  METAL_FUNC void activate(uint i, uint2 pair) const {
    size_t row = size_t(pair.x) * ctx.sh.num_active() + pair.y;
    auto up = ctx.tgm + i * 64 + lane;
    ctx.hidden_output[row * ctx.sh.hidden_dim + h_block + lane] = activate_hidden(
        up[0],
        up[32],
        ctx.sh.activation,
        ctx.sh.expert_format,
        *ctx.w,
        ctx.sh.hidden_dim,
        h_block + lane,
        lane
    );
  }

  template <uint M>
  METAL_FUNC void dot(const thread uint2 (&pairs)[M]) const {
    uint row_start = first_row();
    if (ctx.sh.expert_format == MoeExpertFormat::MiraiS) {
      TailBitingSlice mat = ctx.up_tail_biting(expert);
      project_mirai_s_dot<M, 1u>(
          mat,
          ctx.expert_input_pkts(),
          pairs,
          row_start,
          false,
          lane,
          [](uint2 p) { return p.x; },
          [&](uint t, uint col, float v) { *up_gate_dst(pairs[t], row_start + col) = bfloat(v); }
      );
      return;
    }
    threadgroup float* tgm_dst = ctx.tgm + sg * 16;
    ExpertSlice mat = ctx.up_expert(expert);
    auto emit = [&](uint t, uint row, float v) { tgm_dst[t * 64 + row - row_start] = v; };
    if (ctx.sh.tiled_weights) {
      project_tiled_simd<M>(mat, ctx.input_pkts, pairs, row_start, lane, [](uint2 p) { return p.x; }, emit);
    } else {
      auto x_base = [&](uint t) { return pairs[t].x * (ctx.sh.model_dim / 8u); };
      project_dot_rows<M, 4>(mat, ctx.input_pkts, x_base, row_start, 16, lane, emit);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < M)
      activate(sg, pairs[sg]);
  }

  template <uint PANELS>
  METAL_FUNC void matrix(WorkChunk w) const {
    uint row_start = first_row();
    if (ctx.sh.expert_format == MoeExpertFormat::MiraiS) {
      project_mirai_s_nax_int8<PANELS, false, 1u>(
          ctx.grouped_pairs,
          w,
          ctx.up_tail_biting(expert),
          ctx.expert_input_pkts(),
          ctx.input_scales,
          row_start,
          false,
          lane,
          [](uint2 pair) { return pair.x; },
          [&](uint i, uint col, float4 vals) {
            *reinterpret_cast<coherent(device) device bfloat4*>(
                up_gate_dst(w.token_slot(ctx.grouped_pairs, i), row_start + col)
            ) = bfloat4(vals);
          }
      );
      return;
    }
    project_nax<PANELS>(
        ctx.grouped_pairs,
        w,
        ctx.up_expert(expert),
        ctx.input_pkts,
        row_start,
        lane,
        [](uint2 pair) { return pair.x; },
        [&](uint i, uint col, float4 vals) {
          auto dst = ctx.tgm + i * 64 + sg * 16 + col;
          *reinterpret_cast<threadgroup float4*>(dst) = vals;
        },
        ctx.sh.batch <= 8u
    );
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint tok_rel = sg; tok_rel < w.chunk_m; tok_rel += 4) {
      uint2 pair = w.token_slot(ctx.grouped_pairs, tok_rel);
      activate(tok_rel, pair);
    }
  }

  METAL_FUNC void matrix_narrow(WorkChunk w) const {
    uint row_start = first_row();
    if (ctx.sh.expert_format == MoeExpertFormat::MiraiS) {
      project_mirai_s_nax_int8<1, true, 1u>(
          ctx.grouped_pairs,
          w,
          ctx.up_tail_biting(expert),
          ctx.expert_input_pkts(),
          ctx.input_scales,
          row_start,
          false,
          lane,
          [](uint2 pair) { return pair.x; },
          [&](uint i, uint col, float4 vals) {
            *reinterpret_cast<coherent(device) device bfloat4*>(
                up_gate_dst(w.token_slot(ctx.grouped_pairs, i), row_start + col)
            ) = bfloat4(vals);
          }
      );
      return;
    }
    project_nax_narrow(
        ctx,
        w,
        ctx.up_expert(expert),
        ctx.input_pkts,
        row_start,
        lane,
        [](uint2 pair) { return pair.x; },
        [&](uint i, uint col, float4 vals) {
          auto dst = ctx.tgm + i * 64 + sg * 16 + col;
          *reinterpret_cast<threadgroup float4*>(dst) = vals;
        }
    );
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint tok_rel = sg; tok_rel < w.chunk_m; tok_rel += 4) {
      uint2 pair = w.token_slot(ctx.grouped_pairs, tok_rel);
      activate(tok_rel, pair);
    }
  }

  METAL_FUNC void matrix_simd8(WorkChunk w) const {
    uint row_start = first_row();
    for (uint tok0 = 0; tok0 < w.chunk_m; tok0 += 16) {
      uint tok_count = min(16u, w.chunk_m - tok0);
      if (ctx.sh.expert_format == MoeExpertFormat::MiraiS) {
        if (ctx.sh.batch <= 8u) {
          project_mirai_s_simd<1u, 1u>(
              ctx.grouped_pairs,
              w,
              ctx.up_tail_biting(expert),
              ctx.expert_input_pkts(),
              row_start,
              tok0,
              tok_count,
              lane,
              [](uint2 pair) { return pair.x; },
              [&](uint t_rel, uint col, float v) {
                *up_gate_dst(w.token_slot(ctx.grouped_pairs, tok0 + t_rel), row_start + col) = bfloat(v);
              }
          );
        } else {
          project_mirai_s_simd<1u, 2u>(
              ctx.grouped_pairs,
              w,
              ctx.up_tail_biting(expert),
              ctx.expert_input_pkts(),
              row_start,
              tok0,
              tok_count,
              lane,
              [](uint2 pair) { return pair.x; },
              [&](uint t_rel, uint col, float v) {
                *up_gate_dst(w.token_slot(ctx.grouped_pairs, tok0 + t_rel), row_start + col) = bfloat(v);
              }
          );
        }
        continue;
      }
      project_simd8(
          ctx.grouped_pairs,
          w,
          ctx.up_expert(expert),
          ctx.input_pkts,
          row_start,
          tok0,
          tok_count,
          lane,
          [](uint2 pair) { return pair.x; },
          [&](uint t_rel, uint col, float2 vals) {
            auto dst = ctx.tgm + t_rel * 64 + sg * 16 + col;
            *reinterpret_cast<threadgroup float2*>(dst) = vals;
          }
      );
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint t_rel = sg; t_rel < tok_count; t_rel += 4) {
        uint2 pair = w.token_slot(ctx.grouped_pairs, tok0 + t_rel);
        activate(t_rel, pair);
      }
      if (tok0 + 16 < w.chunk_m)
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
};

// Between the last router row and the published routes the memory bus would idle. Threadgroups without work until
// then read what is needed next, so that the system cache serves it: the expert biases for the SIMD group that
// ranks the routes, and one burst of the shared experts' weights per SIMD group once half of the router is in.
template <bool TILED_READ_AHEAD>
METAL_FUNC void read_ahead(
    MoeCtx ctx,
    device atomic_uint* router_arrivals,
    uint router_producers,
    uint reader,
    uint readers,
    uint simdgroups,
    uint sg,
    uint lane,
    bool read_shared_up = true
) {
  const MoeShape sh = ctx.sh;
  const bool biased = sh.routing_mode != MoeRoutingMode::Softmax && sh.routing_mode != MoeRoutingMode::Sigmoid;
  // Only the 4-bit tiled/MXU path has a fixed 512-byte-block shared weight layout for read-ahead.
  const bool shared = TILED_READ_AHEAD && sh.num_shared > 0 && sh.expert_format != MoeExpertFormat::MiraiS;
  if (!biased && !shared)
    return;

  uint kept = 0;
  if (biased && reader == 0) {
    for (uint e = sg * 32 + lane; e < sh.num_routed; e += simdgroups * 32)
      kept ^= as_type<uint>(ctx.w->expert_bias[e]);
  }
  if (shared) {
    if (sg == 0 && lane == 0) {
      wait_for_count_relaxed(router_arrivals, router_producers / 2);
    }
    threadgroup_barrier(mem_flags::mem_none);
    constexpr uint BURST = 8;
    uint up_blocks = read_shared_up ? sh.num_shared * (2 * sh.hidden_dim) * (sh.model_dim / 2) / 512 : 0u;
    uint down_blocks = sh.num_shared * sh.model_dim * (sh.hidden_dim / 2) / 512;
    auto up = reinterpret_cast<const device uint4*>(ctx.w->shared_up_weights);
    auto down = reinterpret_cast<const device uint4*>(ctx.w->shared_down_weights);
    uint4 block = uint4(0);
    UZU_UNROLL(full)
    for (uint n = 0; n < BURST; ++n) {
      uint i = (reader + n * readers) * simdgroups + sg;
      if (i < up_blocks)
        block ^= load_cache_control<CachePolicy::BypassL1L2>(up + i * 32 + lane);
      else if (i < up_blocks + down_blocks)
        block ^= load_cache_control<CachePolicy::BypassL1L2>(down + (i - up_blocks) * 32 + lane);
    }
    kept ^= block.x ^ block.y ^ block.z ^ block.w;
  }
  // A load whose value is never stored is not issued.
  ctx.tgm[sg * 32 + lane] = as_type<float>(kept);
}

METAL_FUNC void route_small_batch(
    MoeCtx ctx,
    device atomic_uint* ready,
    uint workers,
    uint worker,
    uint sg,
    uint lane,
    bool has_tree_set = false,
    device BatchSync* sync = nullptr,
    const device uzu::trie::TrieNode* trie = nullptr,
    float mass_floor = 1.0f
) {
  MoeShape sh = ctx.sh;
  uint rows = sh.num_routed;
  uint routed_groups = div_ceil(rows, 4u);
  uint row_groups = min(workers, routed_groups + (sh.has_shared_gate ? 1u : 0u));
  if (worker >= row_groups)
    return;
  uint first = worker * 4u + sg;
  for (uint expert = first; expert < rows; expert += workers * 4u) {
    float sum[4];
    float bias = sh.has_bias && lane == 0 ? float(ctx.w->router_bias[expert]) : 0.0f;
    UZU_UNROLL(full)
    for (uint t = 0; t < sh.batch; ++t)
      sum[t] = bias;
    auto step_k = [&](uint k) {
      uint packets = min(256u, sh.model_dim - k) / 8;
      if (sh.model_dim % 256 == 0 || lane < packets) {
        auto ptr = ctx.router_weight_pkts() + (k / 8) * rows + expert * packets + lane;
        uint4 w = sh.batch == 1 ? load_cache_control<CachePolicy::BypassL1L2>(ptr)
                                : load_cache_control<CachePolicy::Cached>(ptr);
        UZU_UNROLL(full)
        for (uint t = 0; t < sh.batch; ++t) {
          auto x = ctx.input_pkts + t * (sh.model_dim / 8) + k / 8 + lane;
          sum[t] += dot_packet(*x, w);
        }
      }
    };
    // Use shorter router load bursts when at least half the grid can prefetch shared expert weights.
    bool prefetch_shared = sh.tiled_weights && sh.num_shared > 0 && workers - row_groups >= row_groups;
    if (sh.batch == 1 && !prefetch_shared) {
      uint k = 0;
      for (; k + 2048 <= sh.model_dim; k += 2048) {
        uint4 w[8];
        UZU_UNROLL(full)
        for (uint u = 0; u < 8; ++u)
          w[u] = load_cache_control<CachePolicy::BypassL1L2>(
              ctx.router_weight_pkts() + ((k + u * 256) / 8) * rows + expert * 32 + lane
          );
        UZU_UNROLL(full)
        for (uint u = 0; u < 8; ++u)
          sum[0] += dot_packet(ctx.input_pkts[(k + u * 256) / 8 + lane], w[u]);
      }
      UZU_UNROLL(8)
      for (; k < sh.model_dim; k += 256)
        step_k(k);
    } else {
      UZU_UNROLL(4)
      for (uint k = 0; k < sh.model_dim; k += 256)
        step_k(k);
    }
    UZU_UNROLL(full)
    for (uint t = 0; t < sh.batch; ++t) {
      float value = simd_sum(sum[t]);
      if (lane == 0)
        write_router_logit(ctx, expert, t, value, false);
    }
  }
  if (sh.has_shared_gate && worker == (routed_groups % workers) && sg < sh.batch) {
    float shared_score = sigmoid(shared_gate_logit(ctx, sg, lane));
    auto ids = ctx.expert_ids + sg * sh.num_active();
    auto scores = ctx.expert_scores + sg * sh.num_active();
    SPECIALIZED_STRIDED_FOR(uint, s, lane, 32u, sh.num_shared) {
      ids[s] = s;
      scores[s] = shared_score;
    }
  }

  threadgroup_barrier(mem_flags::mem_device);
  if (has_tree_set) {
    if (sg == 0u && lane == 0u) {
      bool last =
          atomic_fetch_add_explicit(ctx.arrivals, 1u, memory_order_acq_rel, mem_flags::mem_device) + 1u == row_groups;
      ctx.tgm[0] = as_type<float>(uint(last));
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    bool is_last = as_type<uint>(ctx.tgm[0]) != 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (is_last) {
      route_tree_set<true>(ctx, *sync, trie, mass_floor, nullptr, sg, lane);
    }
    return;
  }
  if (sg < sh.batch && last_producer(ctx.arrivals + sg * 16, row_groups, lane)) {
    route_token(ctx, sg, lane);
    simdgroup_barrier(mem_flags::mem_device);
    if (lane == 0)
      grid_publish(ready);
  }
}

METAL_FUNC void finish_down_output_block(MoeCtx ctx, float v, size_t idx, uint col, uint lane) {
  ctx.output[idx] = down_output(v, ctx.sh.expert_format, ctx.w->down_output_signs, col, lane);
}

struct DownBlock {
  MoeCtx ctx;
  uint expert, row_start, row_count, sg, lane;
  static constant constexpr bool uses_shared_output = false;

  METAL_FUNC void emit_mirai_s_down(uint2 pair, uint t_rel) const {
    const device uint* down_out_signs = ctx.w->down_output_signs + size_t(expert) * (ctx.sh.model_dim / 32u);
    uint col = row_start + lane * 4u;
    float4 v = *reinterpret_cast<threadgroup float4*>(ctx.tgm + t_rel * 128u + lane * 4u);
    v = hadamard::simdgroup_transform_vector(ushort(lane), v, 128u);
    v = hadamard::apply_signs(v, down_out_signs, col);
    v *= ctx.expert_scores[size_t(pair.x) * ctx.sh.num_active() + pair.y];
    auto dst = ctx.down_accum + size_t(pair.x) * ctx.sh.model_dim + col;
    UZU_UNROLL(full)
    for (uint j = 0; j < 4u; ++j)
      atomic_fetch_add_explicit(dst + j, v[j], memory_order_relaxed);
  }

  METAL_FUNC void finish_mirai_s_down(WorkChunk w, uint tok0, uint tok_count) const {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint t = sg; t < tok_count; t += 4u)
      emit_mirai_s_down(w.token_slot(ctx.grouped_pairs, tok0 + t), t);
  }

  template <uint M>
  METAL_FUNC void dot(const thread uint2 (&pairs)[M]) const {
    if (row_start >= ctx.sh.model_dim)
      return;
    if (ctx.sh.expert_format == MoeExpertFormat::MiraiS) {
      auto hidden_row = [&](uint2 pair) { return pair.x * ctx.sh.num_active() + pair.y; };
      project_mirai_s_dot<M>(
          ctx.down_tail_biting(expert),
          ctx.hidden_pkts(),
          pairs,
          row_start + sg * 32u,
          false,
          lane,
          hidden_row,
          [&](uint t, uint col, float v) { ctx.tgm[t * 128u + sg * 32u + col] = v; }
      );
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg < M)
        emit_mirai_s_down(pairs[sg], sg);
      return;
    }
    ExpertSlice mat = ctx.down_expert(expert);
    float scores[M];
    UZU_UNROLL(full)
    for (uint t = 0; t < M; ++t)
      scores[t] = ctx.expert_scores[size_t(pairs[t].x) * ctx.sh.num_active() + pairs[t].y];
    auto emit = [&](uint t, uint row, float v) {
      auto out = ctx.down_accum + size_t(pairs[t].x) * mat.out_dim + row;
      atomic_fetch_add_explicit(out, v * scores[t], memory_order_relaxed);
    };
    if (ctx.sh.tiled_weights) {
      auto hidden_row = [&](uint2 pair) { return pair.x * ctx.sh.num_active() + pair.y; };
      project_tiled_simd<M>(mat, ctx.hidden_pkts(), pairs, row_start, lane, hidden_row, emit);
    } else {
      uint input_stride = ctx.sh.hidden_dim / 8u;
      auto x_base = [&](uint t) { return (pairs[t].x * ctx.sh.num_active() + pairs[t].y) * input_stride; };
      project_dot_rows<M, 4>(mat, ctx.hidden_pkts(), x_base, row_start, row_count, lane, emit);
    }
  }

  template <uint PANELS>
  METAL_FUNC void matrix(WorkChunk w) const {
    if (row_start >= ctx.sh.model_dim)
      return;
    auto hidden_row = [&](uint2 pair) { return pair.x * ctx.sh.num_active() + pair.y; };
    if (ctx.sh.expert_format == MoeExpertFormat::MiraiS) {
      project_mirai_s_nax_int8<PANELS, false>(
          ctx.grouped_pairs,
          w,
          ctx.down_tail_biting(expert),
          ctx.hidden_pkts(),
          ctx.hidden_scales,
          row_start + sg * 32u,
          false,
          lane,
          hidden_row,
          [&](uint i, uint col, float4 vals) {
            *reinterpret_cast<threadgroup float4*>(ctx.tgm + i * 128u + sg * 32u + col) = vals;
          }
      );
      finish_mirai_s_down(w, 0u, w.chunk_m);
      return;
    }
    project_nax<PANELS>(
        ctx.grouped_pairs,
        w,
        ctx.down_expert(expert),
        ctx.hidden_pkts(),
        row_start,
        lane,
        hidden_row,
        [&](uint i, uint col, float4 vals) {
          uint2 pair = w.token_slot(ctx.grouped_pairs, i);
          vals *= ctx.expert_scores[hidden_row(pair)];
          auto dst = ctx.down_accum + size_t(pair.x) * ctx.sh.model_dim + row_start + col;
          UZU_UNROLL(full)
          for (uint j = 0; j < 4; ++j) {
            atomic_fetch_add_explicit(dst + j, vals[j], memory_order_relaxed);
          }
        },
        ctx.sh.batch <= 8u
    );
  }

  METAL_FUNC void matrix_narrow(WorkChunk w) const {
    if (row_start >= ctx.sh.model_dim)
      return;
    auto hidden_row = [&](uint2 pair) { return pair.x * ctx.sh.num_active() + pair.y; };
    if (ctx.sh.expert_format == MoeExpertFormat::MiraiS) {
      project_mirai_s_nax_int8<1, true>(
          ctx.grouped_pairs,
          w,
          ctx.down_tail_biting(expert),
          ctx.hidden_pkts(),
          ctx.hidden_scales,
          row_start + sg * 32u,
          false,
          lane,
          hidden_row,
          [&](uint i, uint col, float4 vals) {
            *reinterpret_cast<threadgroup float4*>(ctx.tgm + i * 128u + sg * 32u + col) = vals;
          }
      );
      finish_mirai_s_down(w, 0u, w.chunk_m);
      return;
    }
    project_nax_narrow(
        ctx,
        w,
        ctx.down_expert(expert),
        ctx.hidden_pkts(),
        row_start,
        lane,
        hidden_row,
        [&](uint i, uint col, float4 vals) {
          uint2 pair = w.token_slot(ctx.grouped_pairs, i);
          vals *= ctx.expert_scores[hidden_row(pair)];
          auto dst = ctx.down_accum + size_t(pair.x) * ctx.sh.model_dim + row_start + col;
          UZU_UNROLL(full)
          for (uint j = 0; j < 4; ++j) {
            atomic_fetch_add_explicit(dst + j, vals[j], memory_order_relaxed);
          }
        }
    );
  }

  METAL_FUNC void matrix_simd8(WorkChunk w) const {
    if (row_start >= ctx.sh.model_dim)
      return;
    auto hidden_row = [&](uint2 pair) { return pair.x * ctx.sh.num_active() + pair.y; };
    for (uint tok0 = 0; tok0 < w.chunk_m; tok0 += 16) {
      uint tok_count = min(16u, w.chunk_m - tok0);
      if (ctx.sh.expert_format == MoeExpertFormat::MiraiS) {
        if (ctx.sh.batch <= 8u) {
          project_mirai_s_simd<2u, 1u>(
              ctx.grouped_pairs,
              w,
              ctx.down_tail_biting(expert),
              ctx.hidden_pkts(),
              row_start + sg * 32u,
              tok0,
              tok_count,
              lane,
              hidden_row,
              [&](uint t_rel, uint col, float v) { ctx.tgm[t_rel * 128u + sg * 32u + col] = v; }
          );
        } else {
          project_mirai_s_simd<2u, 2u>(
              ctx.grouped_pairs,
              w,
              ctx.down_tail_biting(expert),
              ctx.hidden_pkts(),
              row_start + sg * 32u,
              tok0,
              tok_count,
              lane,
              hidden_row,
              [&](uint t_rel, uint col, float v) { ctx.tgm[t_rel * 128u + sg * 32u + col] = v; }
          );
        }
        finish_mirai_s_down(w, tok0, tok_count);
        if (tok0 + 16 < w.chunk_m)
          threadgroup_barrier(mem_flags::mem_threadgroup);
        continue;
      }
      project_simd8(
          ctx.grouped_pairs,
          w,
          ctx.down_expert(expert),
          ctx.hidden_pkts(),
          row_start,
          tok0,
          tok_count,
          lane,
          hidden_row,
          [&](uint t_rel, uint col, float2 vals) {
            uint2 pair = w.token_slot(ctx.grouped_pairs, tok0 + t_rel);
            vals *= ctx.expert_scores[hidden_row(pair)];
            auto dst = ctx.down_accum + size_t(pair.x) * ctx.sh.model_dim + row_start + col;
            atomic_fetch_add_explicit(dst, vals[0], memory_order_relaxed);
            atomic_fetch_add_explicit(dst + 1, vals[1], memory_order_relaxed);
          }
      );
    }
  }
};

template <MetalMatmul MATMUL>
METAL_FUNC void down_resident_block(MoeCtx ctx, uint expert, uint slot, uint block, uint sg, uint lane) {
  float score = ctx.expert_scores[slot];
  if (ctx.sh.expert_format == MoeExpertFormat::MiraiS) {
    uint base = block * 128u;
    TailBitingSlice mat = ctx.down_tail_biting(expert);
    auto out = ctx.tgm + sg * 32u;
    WorkChunk single{slot, block, slot, 1, false};
    if constexpr (MATMUL == MetalMatmul::Mxu8x16x16) {
      project_mirai_s_nax_int8<1, true>(
          ctx.grouped_pairs,
          single,
          mat,
          ctx.hidden_pkts(),
          ctx.hidden_scales,
          base + sg * 32u,
          false,
          lane,
          [&](uint2 pair) { return pair.y; },
          [&](uint, uint col, float4 v) { *reinterpret_cast<threadgroup float4*>(out + col) = v; }
      );
    } else if constexpr (MATMUL == MetalMatmul::Mxu16x16x16) {
      project_mirai_s_nax_int8<1, false>(
          ctx.grouped_pairs,
          single,
          mat,
          ctx.hidden_pkts(),
          ctx.hidden_scales,
          base + sg * 32u,
          false,
          lane,
          [&](uint2 pair) { return pair.y; },
          [&](uint, uint col, float4 v) { *reinterpret_cast<threadgroup float4*>(out + col) = v; }
      );
    } else {
      uint2 pairs[1] = {uint2(0, slot)};
      project_mirai_s_dot<1u>(
          mat,
          ctx.hidden_pkts(),
          pairs,
          base + sg * 32u,
          false,
          lane,
          [](uint2 p) { return p.y; },
          [&](uint, uint col, float v) { out[col] = v; }
      );
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      uint col = base + lane * 4u;
      float4 v = *reinterpret_cast<threadgroup float4*>(ctx.tgm + lane * 4u);
      v = hadamard::simdgroup_transform_vector(ushort(lane), v, 128u);
      v = hadamard::apply_signs(v, ctx.w->down_output_signs + size_t(expert) * (ctx.sh.model_dim / 32u), col);
      v *= score;
      auto dst = ctx.down_accum + size_t(slot) * ctx.sh.model_dim + col;
      UZU_UNROLL(full)
      for (uint j = 0; j < 4u; ++j)
        atomic_store_explicit(dst + j, v[j], memory_order_relaxed);
      simdgroup_barrier(mem_flags::mem_device);
      if (last_producer(ctx.arrivals + (4 + ctx.sh.num_active()) * 16 + block, ctx.sh.num_active(), lane)) {
        float4 sum = 0.0f;
        UZU_UNROLL(16)
        for (uint s = 0; s < ctx.sh.num_active(); ++s) {
          auto src = ctx.down_accum + size_t(s) * ctx.sh.model_dim + col;
          UZU_UNROLL(full)
          for (uint j = 0; j < 4u; ++j)
            sum[j] += atomic_load_explicit(src + j, memory_order_relaxed);
        }
        *reinterpret_cast<device bfloat4*>(ctx.output + col) = bfloat4(sum);
      }
    }
    return;
  }

  ExpertSlice mat = ctx.down_expert(expert);
  uint base = block * 32;
  auto out = ctx.tgm + sg * 32;
  if constexpr (MATMUL == MetalMatmul::Mxu8x16x16) {
    WorkChunk single{slot, block, slot, 1, false};
    project_nax_narrow<2>(
        ctx,
        single,
        mat,
        ctx.hidden_pkts(),
        base,
        lane,
        [&](uint2 pair) { return pair.y; },
        [&](uint, uint col, float4 v) { *reinterpret_cast<threadgroup float4*>(out + col) = v * score; }
    );
  } else if constexpr (MATMUL == MetalMatmul::Mxu16x16x16) {
    WorkChunk single{slot, block, slot, 1, false};
    for (uint r = 0; r < 32; r += 16)
      project_nax<1>(
          ctx.grouped_pairs,
          single,
          mat,
          ctx.hidden_pkts(),
          base + r,
          lane,
          [&](uint2 pair) { return pair.y; },
          [&](uint, uint col, float4 v) { *reinterpret_cast<threadgroup float4*>(out + r + col) = v * score; }
      );
  } else if (ctx.sh.tiled_weights) {
    uint2 pairs[1] = {uint2(0, slot)};
    auto emit = [&](uint, uint row, float value) { out[row - base] = value * score; };
    for (uint r = 0; r < 32; r += 16)
      project_tiled_simd<1>(mat, ctx.hidden_pkts(), pairs, base + r, lane, [](uint2 p) { return p.y; }, emit);
  } else {
    auto x_base = [&](uint) { return slot * mat.row_u32_stride; };
    auto emit = [&](uint, uint row, float value) { out[row - base] = value * score; };
    project_dot_rows<1, 4>(mat, ctx.hidden_pkts(), x_base, base, 32, lane, emit);
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  // Every slot stores a row of its own and the last to arrive adds them in slot order: nothing has to start
  // zeroed and the sum does not depend on the order of arrival.
  atomic_store_explicit(ctx.down_accum + slot * mat.out_dim + base + lane, out[lane], memory_order_relaxed);
  simdgroup_barrier(mem_flags::mem_device);
  if (last_producer(ctx.arrivals + (4 + ctx.sh.num_active()) * 16 + block, ctx.sh.num_active(), lane)) {
    float sum = 0;
    UZU_UNROLL(16)
    for (uint s = 0; s < ctx.sh.num_active(); ++s)
      sum += atomic_load_explicit(ctx.down_accum + s * mat.out_dim + base + lane, memory_order_relaxed);
    finish_down_output_block(ctx, sum, base + lane, base + lane, lane);
  }
}

// The batched down projection adds into one accumulator row per token. Every threadgroup clears its share when the
// kernel starts (and rotates MiraiS input in the same pass), long before the first consumer waits for it.
template <bool INT8>
METAL_FUNC void clear_down_accum(
    MoeCtx ctx,
    device BatchSync& sync,
    uint clear_worker,
    uint clear_workers,
    uint simdgroups,
    uint sg,
    uint lane
) {
  uint blocks = ctx.sh.batch * (ctx.sh.model_dim / 32u);
  for (uint block = clear_worker * simdgroups + sg; block < blocks; block += clear_workers * simdgroups)
    atomic_store_explicit(ctx.down_accum + size_t(block) * 32 + lane, 0.0f, memory_order_relaxed);
  if (ctx.sh.expert_format == MoeExpertFormat::MiraiS)
    rotate_mirai_s_input<INT8>(ctx, clear_workers, simdgroups, clear_worker, sg, lane);
  threadgroup_barrier(mem_flags::mem_device);
  if (sg == 0 && lane == 0)
    grid_publish(&sync.accum_cleared);
}

template <MetalMatmul MATMUL>
METAL_FUNC void run_down_projection(
    MoeCtx ctx,
    device BatchSync& sync,
    uint clear_producers,
    uint workers,
    uint simdgroups,
    uint worker,
    uint sg,
    uint lane
) {
  const MoeShape sh = ctx.sh;
  grid_wait(&sync.accum_cleared, clear_producers, sg, lane);
  const bool tg_work = sh.expert_format == MoeExpertFormat::MiraiS;
  const uint block_rows = tg_work ? 128u : 16u;
  const uint n_tiles = div_ceil(sh.model_dim, block_rows);
  const uint chunks = sh.num_shared + ctx.routed_chunks();
  const uint end = chunks * n_tiles;
  const uint work_units = tg_work ? workers : workers * simdgroups;
  const uint work_id = tg_work ? worker : worker * simdgroups + sg;
  const uint step =
      tg_work ? (end >= workers * 32u ? min(n_tiles, 4u) : 1u) : clamp(end / (work_units * 8u), 1u, min(n_tiles, 4u));
  device atomic_uint* ready = nullptr;
  for_each_work(
      0,
      end,
      work_units,
      work_id,
      step,
      [&] {
        return tg_work ? steal_threadgroup_work(
                             &sync.down_queue,
                             reinterpret_cast<threadgroup uint*>(ctx.tgm),
                             step,
                             sg,
                             lane
                         )
                       : steal_simd_work(&sync.down_queue, step, lane);
      },
      [&](uint b, bool first) {
        if (tg_work && !first)
          threadgroup_barrier(mem_flags::mem_threadgroup);
        WorkChunk w = decode_work_chunk(b, n_tiles, ctx);
        // Offset starting tile per expert to spread concurrent float atomics across `down_accum`.
        if (!tg_work && n_tiles > 1u)
          w.block_idx = (w.block_idx + w.expert * 29u) % n_tiles;
        if (sh.batch <= 8) {
          auto count = hidden_blocks_done(ctx, w);
          if (count != ready) {
            if (tg_work)
              grid_wait(count, sh.hidden_ready_blocks(), sg, lane);
            else
              simd_wait(count, sh.hidden_ready_blocks(), lane);
            ready = count;
          }
        }
        project_expert_block<MATMUL>(w, DownBlock{ctx, w.expert, w.block_idx * block_rows, block_rows, sg, lane});
      }
  );

  grid_barrier(&sync.output_ready, workers, sg, lane);

  uint model_blocks = sh.model_dim / 32u;
  uint total_out_blocks = sh.batch * model_blocks;
  for (uint blk = worker * simdgroups + sg; blk < total_out_blocks; blk += workers * simdgroups) {
    uint token = blk / model_blocks;
    uint col = (blk % model_blocks) * 32u + lane;
    size_t idx = size_t(token) * sh.model_dim + col;
    finish_down_output_block(ctx, atomic_load_explicit(ctx.down_accum + idx, memory_order_relaxed), idx, col, lane);
  }
}

template <MetalMatmul MATMUL>
METAL_FUNC void decode_token(MoeCtx ctx, uint workers, uint simdgroups, uint worker, uint simdgroup, uint lane) {
  const MoeShape sh = ctx.sh;
  uint active = sh.num_active();
  uint hidden_blocks = sh.hidden_blocks();
  device atomic_uint* input_ready = ctx.arrivals + (3 + active) * 16;
  const uint rotate_producers = min(workers, div_ceil(sh.model_dim / 128u, simdgroups));
  if (sh.expert_format == MoeExpertFormat::MiraiS && worker < rotate_producers) {
    rotate_mirai_s_input<is_mxu(MATMUL)>(ctx, rotate_producers, simdgroups, worker, simdgroup, lane);
    threadgroup_barrier(mem_flags::mem_device);
    if (simdgroup == 0 && lane == 0)
      grid_publish(input_ready);
  }

  uint shared_up = sh.num_shared * hidden_blocks;
  uint early_shared = (sh.num_shared > 0 && workers >= 2u * shared_up) ? shared_up : 0u;
  uint route_cap = workers - early_shared;
  uint route_workers = min(route_cap, div_ceil(sh.num_routed, 4u) + (sh.has_shared_gate ? 1u : 0u));
  auto project_up = [&](uint slot, uint expert, uint h_block) {
    WorkChunk single{slot, h_block / 32u, slot, 1, false};
    project_expert_block<MATMUL>(single, GateUpBlock{ctx, expert, h_block, simdgroup, lane});
    bool ready_to_publish = true;
    if (sh.expert_format == MoeExpertFormat::MiraiS)
      ready_to_publish = finish_mirai_s_gate_up<is_mxu(MATMUL)>(ctx, single, expert, h_block, simdgroup, lane);
    if (ready_to_publish) {
      threadgroup_barrier(mem_flags::mem_device);
      if (simdgroup == 0 && lane == 0)
        grid_publish(ctx.arrivals + (2 + slot) * 16);
    }
    // Keep SIMDgroups 1-3 from overwriting ctx.tgm before SIMDgroup 0 finishes GateUpBlock::activate / won flag.
    threadgroup_barrier(mem_flags::mem_threadgroup);
  };
  if (worker >= route_cap) {
    if (sh.expert_format == MoeExpertFormat::MiraiS)
      grid_wait(input_ready, rotate_producers, simdgroup, lane);
    uint b = worker - route_cap;
    uint slot = b / hidden_blocks;
    project_up(slot, slot, (b % hidden_blocks) * 32u);
  } else {
    uint readers = route_cap - route_workers;
    if (worker >= route_workers)
      read_ahead<MATMUL != MetalMatmul::SimdMat8x8x8>(
          ctx,
          ctx.arrivals,
          route_workers,
          worker - route_workers,
          readers,
          simdgroups,
          simdgroup,
          lane,
          early_shared == 0u
      );
    route_small_batch(ctx, ctx.arrivals + 16, route_cap, worker, simdgroup, lane);
  }
  grid_wait(ctx.arrivals + 16, 1, simdgroup, lane);
  if (sh.expert_format == MoeExpertFormat::MiraiS)
    grid_wait(input_ready, rotate_producers, simdgroup, lane);

  uint total_up = active * hidden_blocks;
  uint routed_up = total_up - early_shared;
  for (uint b = worker; b < routed_up; b += workers) {
    uint idx = early_shared + b;
    uint slot = idx / hidden_blocks;
    project_up(slot, ctx.expert_ids[slot], (idx % hidden_blocks) * 32u);
  }

  // The threadgroups that run out of up blocks first take the first slots, whose up blocks finish first.
  const bool tg_down = sh.expert_format == MoeExpertFormat::MiraiS;
  uint down_worker = (worker + workers - routed_up % workers) % workers;
  uint down_units = tg_down ? workers : workers * simdgroups;
  uint down_id = tg_down ? down_worker : down_worker * simdgroups + simdgroup;
  uint model_blocks = sh.model_dim / sh.down_block_width();
  uint total_down = active * model_blocks;
  uint down_step = total_down > down_units * 2u ? 2u : 1u;
  device atomic_uint* down_queue = ctx.arrivals + (2 + active) * 16;
  uint ready_slot = ~0u;
  for_each_work(
      0,
      total_down,
      down_units,
      down_id,
      down_step,
      [&] {
        return tg_down ? steal_threadgroup_work(
                             down_queue,
                             reinterpret_cast<threadgroup uint*>(ctx.tgm),
                             down_step,
                             simdgroup,
                             lane
                         )
                       : steal_simd_work(down_queue, down_step, lane);
      },
      [&](uint d, bool first) {
        if (tg_down && !first)
          threadgroup_barrier(mem_flags::mem_threadgroup);
        uint slot = d / model_blocks;
        if (slot != ready_slot) {
          if (tg_down)
            grid_wait(ctx.arrivals + (2 + slot) * 16, sh.hidden_ready_blocks(), simdgroup, lane);
          else
            simd_wait(ctx.arrivals + (2 + slot) * 16, sh.hidden_ready_blocks(), lane);
          ready_slot = slot;
        }
        uint block = (d % model_blocks + slot * 7u) % model_blocks;
        down_resident_block<MATMUL>(ctx, ctx.expert_ids[slot], slot, block, simdgroup, lane);
      }
  );
}

// `router_weights` are packed in 256-column stripes.
// Expert projections use MiraiM (affine U4 + H32), MiraiS (tail-biting trellis + H128), or Nvfp4 (16-weight scale
// groups). MXU devices read the 16-row weight tiles produced by MoePrepareExperts for MiraiM/Nvfp4.
template <uzu::matmul::MetalMatmul MATMUL>
VARIANTS(
    MATMUL,
    MetalMatmul::Simd,
    MetalMatmul::SimdMat8x8x8,
    MetalMatmul::Mxu16x16x16,
    MetalMatmul::Mxu8x16x16
)
PERSISTENT
KERNEL(MoeMega)(
    const device bfloat* input,
    const constant uzu::moe::MoeWeights& weights,
    const device MoeTailBitingExpert* tb_up OPTIONAL(expert_format == MoeExpertFormat::MiraiS),
    const device MoeTailBitingExpert* tb_down OPTIONAL(expert_format == MoeExpertFormat::MiraiS),
    const device uzu::trie::TrieNode* trie OPTIONAL(has_tree_set),
    const constant uzu::moe::MoeScratch& scratch,
    device atomic_uint* counters,
    device bfloat* output,
    const uint batch_dim SPECIALIZE,
    const uint model_dim SPECIALIZE,
    const uint hidden_dim SPECIALIZE,
    const uint num_shared_experts SPECIALIZE,
    const uint num_routed_total_experts SPECIALIZE,
    const uint num_routed_active_experts SPECIALIZE,
    const bool has_shared_gate SPECIALIZE,
    const bool has_router_bias SPECIALIZE,
    const uzu::moe::MoeExpertFormat expert_format SPECIALIZE,
    const uzu::moe::MoeRoutingMode routing_mode SPECIALIZE,
    const float weight_scale SPECIALIZE,
    const ActivationType act_type SPECIALIZE,
    const float alpha SPECIALIZE,
    const float gate_min SPECIALIZE,
    const float gate_max SPECIALIZE,
    const float up_min SPECIALIZE,
    const float up_max SPECIALIZE,
    const bool has_gate_soft_cap SPECIALIZE,
    const float gate_soft_cap SPECIALIZE,
    const bool has_up_soft_cap SPECIALIZE,
    const float up_soft_cap SPECIALIZE,
    const uint workers AUTOSPECIALIZE(4 * context.gpu_core_count),
    const bool group_routes SPECIALIZE,
    const uint router_parts SPECIALIZE,
    const bool has_tree_set SPECIALIZE,
    const float mass_floor SPECIALIZE,
    const bool tiled_weights AUTOSPECIALIZE(context.supports_mxu),
    threadgroup float* tgm THREADGROUP(MATMUL.tgm_floats(batch_dim, expert_format)),
    uint worker GROUPS(workers),
    uint lane THREADS(METAL_SIMD_SIZE),
    uint simdgroup THREADS(MOE_SIMDGROUPS)
) {
  constexpr uint MATRIX_SIDE = matrix_side(MATMUL);
  // `counters` arrives zeroed: one selection count per routed expert and the count of selected experts, the logits
  // of a split router, then the arrival counters on cache lines of their own.
  const size_t count_words = (num_routed_total_experts + 1 + 15) / 16 * 16;
  const size_t split_logit_words = router_parts > 1 ? (batch_dim * num_routed_total_experts + 15) / 16 * 16 : 0;
  const size_t prefetch_words = has_tree_set ? 256u : 0u;
  device atomic_uint* arrivals = counters + count_words + split_logit_words + prefetch_words;
  MoeCtx ctx{
      reinterpret_cast<const device uint4*>(input),
      &weights,
      tb_up,
      tb_down,
      router_parts > 1 ? reinterpret_cast<device atomic_float*>(counters + count_words) : scratch.logits,
      arrivals,
      counters,
      scratch.routed_work,
      scratch.grouped_pairs,
      scratch.expert_ids,
      scratch.expert_scores,
      scratch.hidden_output,
      scratch.rotated_input,
      reinterpret_cast<coherent(device) device float2*>(scratch.input_scales),
      reinterpret_cast<coherent(device) device float2*>(scratch.hidden_scales),
      scratch.up_gate_tmp,
      scratch.down_accum,
      output,
      tgm,
      MoeShape{
          batch_dim,
          model_dim,
          hidden_dim,
          num_shared_experts,
          num_routed_total_experts,
          num_routed_active_experts,
          has_shared_gate,
          has_router_bias,
          group_routes,
          tiled_weights,
          expert_format,
          routing_mode,
          weight_scale,
          {act_type,
           alpha,
           gate_min,
           gate_max,
           up_min,
           up_max,
           has_gate_soft_cap,
           gate_soft_cap,
           has_up_soft_cap,
           up_soft_cap}
      }
  };
  if (batch_dim == 1 && !has_tree_set) {
    decode_token<MATMUL>(ctx, workers, MOE_SIMDGROUPS, worker, simdgroup, lane);
    return;
  }

  uint router_side = batch_dim <= 4 && router_parts == 1 ? 1u : MATRIX_SIDE;
  uint row_tiles = div_ceil(num_routed_total_experts, router_side);
  uint panels = router_side > 1 && batch_dim > router_side ? 2u : 1u;
  uint token_tiles = div_ceil(batch_dim, router_side * panels);
  uint tiles = router_side == 1 ? div_ceil(num_routed_total_experts, 4u) + (has_shared_gate ? 1u : 0u)
                                : div_ceil(row_tiles, 4u) * token_tiles;
  RouterSchedule rs{workers, row_tiles, token_tiles, tiles, router_parts};
  auto& sync = *reinterpret_cast<device BatchSync*>(arrivals + (router_side == 1 ? batch_dim : token_tiles) * 16);
  uint free_begin = tiles * router_parts;
  uint activators = router_side == 1 ? 0u : min(workers, div_ceil(batch_dim, MOE_SIMDGROUPS));
  uint free_end = workers - activators;
  // The scalar router can overlap the entire shared gate/up projection when enough MXU threadgroups are idle.
  uint idle = free_end - min(free_begin, free_end);
  uint shared_blocks = num_shared_experts * ctx.sh.hidden_blocks();
  bool project_shared = router_side > 1 || (MATMUL == MetalMatmul::Mxu16x16x16 && idle >= shared_blocks);
  uint shared_done = project_shared ? min(idle, shared_blocks) : 0u;
  // Offload down_accum clearing (and MiraiS input rotation) onto idle workers concurrently with the router matmul.
  const uint clear_begin = min(free_begin + shared_done + (has_tree_set ? 1u : 0u), workers);
  const bool async_clear = router_side > 1 && workers >= clear_begin + 32u;
  const uint clear_producers = async_clear ? 32u : workers;
  if (!async_clear) {
    clear_down_accum<is_mxu(MATMUL)>(ctx, sync, worker, workers, MOE_SIMDGROUPS, simdgroup, lane);
  } else if (worker >= clear_begin && worker < clear_begin + clear_producers) {
    clear_down_accum<is_mxu(MATMUL)>(ctx, sync, worker - clear_begin, clear_producers, MOE_SIMDGROUPS, simdgroup, lane);
  }
  auto gate_up = [&](WorkChunk w) {
    uint h_block = w.block_idx * 32u;
    project_expert_block<MATMUL>(w, GateUpBlock{ctx, w.expert, h_block, simdgroup, lane});
    bool ready_to_publish = true;
    if (expert_format == MoeExpertFormat::MiraiS)
      ready_to_publish = finish_mirai_s_gate_up<is_mxu(MATMUL)>(ctx, w, w.expert, h_block, simdgroup, lane);
    if (batch_dim <= 8 && ready_to_publish) {
      threadgroup_barrier(mem_flags::mem_device);
      if (simdgroup == 0 && lane == 0)
        grid_publish(hidden_blocks_done(ctx, w));
    }
  };
  if (worker >= free_begin && worker < free_begin + shared_done) {
    if (expert_format == MoeExpertFormat::MiraiS)
      grid_wait(&sync.accum_cleared, clear_producers, simdgroup, lane);
    WorkChunk w = decode_shared_work(worker - free_begin, ctx.sh.hidden_blocks(), batch_dim);
    gate_up(w);
  } else {
    if (router_side == 1) {
      uint readers = workers - min(workers, free_begin);
      if (worker >= free_begin)
        read_ahead<MATMUL != MetalMatmul::SimdMat8x8x8>(
            ctx,
            arrivals,
            free_begin,
            worker - free_begin,
            readers,
            MOE_SIMDGROUPS,
            simdgroup,
            lane
        );
      route_small_batch(
          ctx,
          &sync.pairs_ready,
          workers,
          worker,
          simdgroup,
          lane,
          has_tree_set,
          &sync,
          trie,
          mass_floor
      );
    } else {
      if (batch_dim <= 8u) {
        route_matrix_batch<MATRIX_SIDE, true>(
            ctx,
            sync,
            rs,
            has_tree_set,
            trie,
            mass_floor,
            shared_done,
            worker,
            simdgroup,
            lane
        );
      } else {
        route_matrix_batch<MATRIX_SIDE, false>(
            ctx,
            sync,
            rs,
            has_tree_set,
            trie,
            mass_floor,
            shared_done,
            worker,
            simdgroup,
            lane
        );
      }
    }
  }
  grid_wait(&sync.pairs_ready, batch_dim, simdgroup, lane);
  if (expert_format == MoeExpertFormat::MiraiS)
    grid_wait(&sync.accum_cleared, clear_producers, simdgroup, lane);

  for_each_expert_block(
      ctx,
      ctx.sh.hidden_blocks(),
      shared_done,
      &sync.gate_up_queue,
      workers,
      worker,
      simdgroup,
      lane,
      gate_up
  );

  if (batch_dim > 8)
    grid_barrier(&sync.hidden_ready, workers, simdgroup, lane);

  run_down_projection<MATMUL>(ctx, sync, clear_producers, workers, MOE_SIMDGROUPS, worker, simdgroup, lane);
}
