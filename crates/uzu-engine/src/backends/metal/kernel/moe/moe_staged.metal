#include "moe_trellis.h"

// Fallback for pre-m3 chips

KERNEL(MoeTrellisRotate)(
    const device bfloat* input,
    const device int* signs,
    device bfloat* output,
    device float* sums,
    const uint dim SPECIALIZE,
    const constant uint& row_count,
    threadgroup float* tgm THREADGROUP((dim / 32).min(32) * 32),
    uint lane THREADS(METAL_SIMD_SIZE),
    uint sg THREADS(4),
    uint row GROUPS(row_count)
) {
  trellis_rotate_row_4sg(
      input + size_t(row) * dim,
      signs,
      output + size_t(row) * dim,
      sums + size_t(row) * 4u,
      tgm,
      dim,
      sg,
      lane
  );
}

KERNEL(MoeTrellisRotateInPlace)(
    device bfloat* data,
    const device int* signs,
    device float* sums,
    const uint dim SPECIALIZE,
    const constant uint& row_count,
    threadgroup float* tgm THREADGROUP((dim / 32).min(32) * 32),
    uint lane THREADS(METAL_SIMD_SIZE),
    uint sg THREADS(4),
    uint row GROUPS(row_count)
) {
  device bfloat* ptr = data + size_t(row) * dim;
  trellis_rotate_row_4sg(ptr, signs, ptr, sums + size_t(row) * 4u, tgm, dim, sg, lane);
}

KERNEL(MoeRouterLogits)(
    const device uint4* input,
    const device uint4* router_weights,
    const device bfloat* router_bias OPTIONAL(has_router_bias),
    device float* logits,
    const uint model_dim SPECIALIZE,
    const uint num_routed SPECIALIZE,
    const bool has_router_bias SPECIALIZE,
    const constant uint& batch_dim,
    uint lane THREADS(METAL_SIMD_SIZE),
    uint expert_tile GROUPS(if batch_dim >= 8 { num_routed.div_ceil(8) } else {num_routed}),
    uint token_tile GROUPS(if batch_dim >= 8 { batch_dim.div_ceil(8) } else {batch_dim})
) {
  uint packets = model_dim / 8;
  if (batch_dim >= 8) {
    uint token = token_tile * 8, expert = expert_tile * 8;
    ushort2 cell = lane_cell(lane);
    auto read_x = [&](uint t, uint pkt) { return input[size_t(min(token + t, batch_dim - 1)) * packets + pkt]; };
    auto read_w = [&](uint e, uint pkt) {
      return router_weights[size_t(min(expert + e, num_routed - 1)) * packets + pkt];
    };
    Tile<8> sums[2] = {};
    for (uint k = 0; k < packets; k += 4)
      router_mma(read_x, read_w, k + cell.y, 1, lane, sums);
    for (uint i = 0; i < 2; ++i) {
      uint t = token + cell.x, e = expert + cell.y * 2 + i;
      if (t < batch_dim && e < num_routed)
        logits[t * num_routed + e] = sums[0][i] + (has_router_bias ? float(router_bias[e]) : 0.0f);
    }
    return;
  }
  uint token = token_tile, expert = expert_tile;
  auto x = input + size_t(token) * packets;
  auto w = router_weights + size_t(expert) * packets;
  float sum = has_router_bias && lane == 0 ? float(router_bias[expert]) : 0.0f;
  for (uint k = lane; k < packets; k += 32)
    sum += dot_packet(x[k], w[k]);
  sum = simd_sum(sum);
  if (lane == 0)
    logits[token * num_routed + expert] = sum;
}

KERNEL(MoeSelectExperts)(
    const device uint4* input,
    const constant uzu::moe::MoeWeights& weights,
    device atomic_float* logits,
    device uint* expert_ids,
    device float* expert_scores,
    const uint model_dim SPECIALIZE,
    const uint num_shared SPECIALIZE,
    const uint num_routed SPECIALIZE,
    const uint num_routed_active SPECIALIZE,
    const bool has_shared_gate SPECIALIZE,
    const uzu::moe::MoeRoutingMode routing_mode SPECIALIZE,
    const float weight_scale SPECIALIZE,
    const constant uint& batch_dim,
    uint lane THREADS(METAL_SIMD_SIZE),
    uint token GROUPS(batch_dim)
) {
  uint base = token * (num_shared + num_routed_active);
  if (num_shared > 0) {
    auto x = input + size_t(token) * (model_dim / 8);
    float score = has_shared_gate ? sigmoid(shared_gate_logit(x, weights, model_dim, lane)) : 1.0f;
    for (uint slot = lane; slot < num_shared; slot += 32) {
      expert_ids[base + slot] = slot;
      expert_scores[base + slot] = score;
    }
  }
  MoeRouter router{num_shared, num_routed, num_routed_active, routing_mode, weight_scale, weights.expert_bias};
  router.select(logits + token * num_routed, expert_ids + base, expert_scores + base, lane, [](uint, uint) {});
}

// Within each token panel, every routed expert can occur at most once per token. One SIMDgroup
// compacts its matching (token, slot) pairs and writes the count followed by the list.
KERNEL(MoeGroupExperts)(
    const device uint* expert_ids,
    device uint* routes,
    const uint num_shared SPECIALIZE,
    const uint num_active SPECIALIZE,
    const uint num_routed SPECIALIZE,
    const constant uint& batch_dim,
    const constant uint& panel_tokens,
    uint lane THREADS(METAL_SIMD_SIZE),
    uint expert GROUPS(num_routed),
    uint panel GROUPS(batch_dim.div_ceil(panel_tokens))
) {
  uint panels = div_ceil(batch_dim, panel_tokens);
  uint first = panel * panel_tokens;
  uint end = min(first + panel_tokens, batch_dim) * num_active;
  auto list = routes + size_t(expert) * (batch_dim + panels) + first + panel;
  uint count = 0;
  for (uint base = first * num_active; base < end; base += 32) {
    uint pair = base + lane;
    bool selected = pair < end && expert_ids[pair] == num_shared + expert;
    uint offset = simd_prefix_exclusive_sum(uint(selected));
    if (selected)
      list[1 + count + offset] = ((pair / num_active) << 8) | (pair % num_active);
    count += simd_sum(uint(selected));
  }
  if (lane == 0)
    list[0] = count;
}

METAL_FUNC WorkChunk expert_work(
    const device uint* routes,
    uint work,
    uint block,
    uint num_shared,
    uint num_active,
    uint batch_dim,
    uint panel_tokens
) {
  if (panel_tokens == 0)
    return {routes[work], block, ((work / num_active) << 8) | (work % num_active), 1, false};
  uint shared_panels = div_ceil(batch_dim, 16u);
  if (work < num_shared * shared_panels) {
    uint expert = work / shared_panels;
    uint token = work % shared_panels * 16;
    return {expert, block, (token << 8) | expert, min(16u, batch_dim - token), false};
  }
  work -= num_shared * shared_panels;
  uint panels = div_ceil(batch_dim, panel_tokens);
  uint expert = work / panels, panel = work % panels;
  uint base = expert * (batch_dim + panels) + panel * (panel_tokens + 1);
  return {num_shared + expert, block, base + 1, routes[base], true};
}

template <typename InputRow, typename Store>
METAL_FUNC void project_panel(
    WorkChunk w,
    const device uint* routes,
    ExpertSlice mat,
    const device uint4* input,
    uint row,
    uint first,
    uint count,
    uint lane,
    InputRow input_row,
    Store store
) {
  if (count == 1) {
    uint2 pair = w.token_slot(routes, first);
    auto x = input + size_t(input_row(pair)) * mat.row_u32_stride;
    if (mat.expert_format == MoeExpertFormat::MiraiM) {
      project_dot_rows<1, 4, 4, CachePolicy::Cached>(
          mat,
          x,
          [](uint) { return 0u; },
          row,
          16,
          lane,
          [&](uint, uint r, float v) { store(0u, r - row, v); }
      );
      return;
    }
    // Eight lanes consume 64 weights. Four independent rows share each input packet.
    uint k_lane = lane % 8, first_row = lane / 8;
    float4 values = 0;
    for (uint packet = k_lane; packet < mat.row_u32_stride; packet += 8) {
      BF16x8 a = as_type<BF16x8>(x[packet]);
      float4 lo = float4(a.lo), hi = float4(a.hi);
      UZU_UNROLL(full)
      for (uint j = 0; j < 4; ++j) {
        uint r = row + first_row + j * 4;
        uint word = mat.w[r * mat.row_u32_stride + packet];
        F16x8 b = mat.unpack<false>(word, 0, r, packet);
        float dot_value = dot(lo, float4(b.lo)) + dot(hi, float4(b.hi));
        values[j] += dot_value;
      }
    }
    UZU_UNROLL(full)
    for (uint step = 1; step < 8; step *= 2)
      values += simd_shuffle_xor(values, step);
    if (k_lane == 0) {
      UZU_UNROLL(full)
      for (uint j = 0; j < 4; ++j)
        store(0u, first_row + j * 4, values[j] * mat.global_scale);
    }
  } else {
    project_simd8(routes, w, mat, input, row, first, count, lane, input_row, [&](uint t, uint col, float2 v) {
      store(t, col, v.x);
      store(t, col + 1, v.y);
    });
  }
}

template <typename InputRow, typename Store>
METAL_FUNC void project_trellis_panel(
    WorkChunk w,
    const device uint* routes,
    TrellisSlice mat,
    const device uint4* input,
    uint row,
    uint first,
    uint count,
    uint lane,
    InputRow input_row,
    Store store
) {
  if (count == 1) {
    uint2 pairs[1] = {w.token_slot(routes, first)};
    project_trellis_simd<1>(mat, input, pairs, row, lane, input_row, [&](uint, uint r, float v) {
      store(0u, r - row, v);
    });
  } else {
    project_trellis_simd8(routes, w, mat, input, row, first, count, lane, input_row, [&](uint t, uint col, float2 v) {
      store(t, col, v.x);
      store(t, col + 1, v.y);
    });
  }
}

KERNEL(MoeGateUp)(
    const device uint4* input,
    const constant uzu::moe::MoeWeights& weights,
    const device uint* routes,
    const device float* column_sums OPTIONAL(format == MoeExpertFormat::MiraiS),
    device bfloat* hidden,
    const uint model_dim SPECIALIZE,
    const uint hidden_dim SPECIALIZE,
    const uint num_shared SPECIALIZE,
    const uint num_active SPECIALIZE,
    const uzu::moe::MoeExpertFormat format SPECIALIZE,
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
    const constant uint& batch_dim,
    const uint panel_tokens SPECIALIZE,
    const constant uint& work_count,
    threadgroup float* projection THREADGROUP(if panel_tokens == 0 {64} else {16 * 64}),
    uint lane THREADS(METAL_SIMD_SIZE),
    uint sg THREADS(4),
    uint block GROUPS(hidden_dim / 32),
    uint work GROUPS(work_count)
) {
  WorkChunk w = expert_work(routes, work, block, num_shared, num_active, batch_dim, panel_tokens);
  if (w.chunk_m == 0)
    return;
  uint row = (sg / 2) * hidden_dim + block * 32 + (sg % 2) * 16;
  ExpertActivation activation{
      act_type,
      alpha,
      gate_min,
      gate_max,
      up_min,
      up_max,
      has_gate_soft_cap,
      gate_soft_cap,
      has_up_soft_cap,
      up_soft_cap
  };
  for (uint first = 0; first < w.chunk_m; first += 16) {
    uint count = min(16u, w.chunk_m - first);
    auto store = [&](uint t, uint col, float v) { projection[t * 64 + sg * 16 + col] = v; };
    if (format == MoeExpertFormat::MiraiS) {
      auto mat = trellis_projection(weights, w.expert, num_shared, model_dim, 2 * hidden_dim, false, column_sums);
      project_trellis_panel(w, routes, mat, input, row, first, count, lane, [](uint2 p) { return p.x; }, store);
    } else {
      auto mat = expert_projection<true>(weights, w.expert, num_shared, model_dim, 2 * hidden_dim, format);
      project_panel(w, routes, mat, input, row, first, count, lane, [](uint2 p) { return p.x; }, store);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint t = sg; t < count; t += 4) {
      uint2 pair = w.token_slot(routes, first + t);
      uint col = block * 32 + lane;
      auto proj = projection + t * 64 + lane;
      hidden[(size_t(pair.x) * num_active + pair.y) * hidden_dim + col] =
          activate_hidden(proj[0], proj[32], activation, format, weights, hidden_dim, col, lane);
    }
    if (first + 16 < w.chunk_m)
      threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

KERNEL(MoeDown)(
    const device uint4* hidden,
    const constant uzu::moe::MoeWeights& weights,
    const device uint* routes,
    const device float* expert_scores,
    const device float* column_sums OPTIONAL(format == MoeExpertFormat::MiraiS),
    device atomic_float* accum,
    const uint model_dim SPECIALIZE,
    const uint hidden_dim SPECIALIZE,
    const uint num_shared SPECIALIZE,
    const uint num_active SPECIALIZE,
    const uzu::moe::MoeExpertFormat format SPECIALIZE,
    const constant uint& batch_dim,
    const uint panel_tokens SPECIALIZE,
    const constant uint& work_count,
    uint lane THREADS(METAL_SIMD_SIZE),
    uint sg THREADS(4),
    uint block GROUPS(model_dim.div_ceil(64)),
    uint work GROUPS(work_count)
) {
  uint row = block * 64 + sg * 16;
  if (row >= model_dim)
    return;
  WorkChunk w = expert_work(routes, work, block, num_shared, num_active, batch_dim, panel_tokens);
  if (w.chunk_m == 0)
    return;
  auto hidden_row = [&](uint2 p) { return p.x * num_active + p.y; };
  for (uint first = 0; first < w.chunk_m; first += 16) {
    uint count = min(16u, w.chunk_m - first);
    auto store = [&](uint t, uint col, float v) {
      uint2 p = w.token_slot(routes, first + t);
      float contribution = v * expert_scores[hidden_row(p)];
      if (panel_tokens == 0) {
        atomic_store_explicit(
            accum + size_t(hidden_row(p)) * model_dim + row + col,
            contribution,
            memory_order_relaxed
        );
      } else {
        atomic_fetch_add_explicit(accum + size_t(p.x) * model_dim + row + col, contribution, memory_order_relaxed);
      }
    };
    if (format == MoeExpertFormat::MiraiS) {
      auto mat = trellis_projection(weights, w.expert, num_shared, hidden_dim, model_dim, true, column_sums);
      project_trellis_panel(w, routes, mat, hidden, row, first, count, lane, hidden_row, store);
    } else {
      auto mat = expert_projection<false>(weights, w.expert, num_shared, hidden_dim, model_dim, format);
      project_panel(w, routes, mat, hidden, row, first, count, lane, hidden_row, store);
    }
  }
}

KERNEL(MoeOutput)(
    const device float* accum,
    const constant uzu::moe::MoeWeights& weights,
    device bfloat* output,
    const uint model_dim SPECIALIZE,
    const uzu::moe::MoeExpertFormat format SPECIALIZE,
    const constant uint& batch_dim,
    const constant uint& rows_per_token,
    uint col AXIS(model_dim, 256),
    uint token AXIS(batch_dim, 1)
) {
  uint i = token * model_dim + col;
  float sum = 0;
  for (uint r = 0; r < rows_per_token; ++r)
    sum += accum[(size_t(token) * rows_per_token + r) * model_dim + col];
  output[i] = down_output(sum, format, weights.down_output_signs, col, col % 32);
}
