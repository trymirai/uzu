#include <metal_stdlib>
#include "../common/defines.h"
#include "../common/dsl.h"
#include "../common/mega.h"
#include "gated_residual_read_common.h"

using namespace metal;
using namespace uzu::gated_residual;

#define GR_MEGA_SIMDGROUPS 8

// Deterministic persistent Gated Residual Read megakernel (b <= 32, M3+ with dynamic caching).
// Grid width is min(2 * gpu_core_count, max(down_tasks + write_tasks, up_blocks)) TGs x 8 SGs so no idle TGs are
// launched beyond the kernel's natural parallelism.
// - Phase 1: Per-stream RMSNorm (+ optional fused pending write) + bitpacked H32 + G64 int8 quantization,
//            force-hoisting cold norm_scales & sign words alongside the stream read.
// - Phase 2: W_down (W8A8 igemm16x16x16 with pre2 register preload before c_norm_done + UNROLL_G2) +
//            deterministic down_partials reduction -> hidden_i8, overlapped with dedicated 1-pass W_write workers.
// - Phase 3: W_up (4 streams x 2 K-halves, N_TILES=2) with W_up register preload before c_hidden_done,
//            linear in-register gr_nax_h32, and force-hoisted sign words in tg_signs[8].
template <MetalMatmul MATMUL, GatedResidualWeightsFormat FORMAT, GatedResidualBatchTier TIER>
VARIANTS(MATMUL, MetalMatmul::SimdMat8x8x8, MetalMatmul::Mxu16x16x16, MetalMatmul::Mxu8x16x16)
VARIANTS(FORMAT, GatedResidualWeightsFormat::Bf16, GatedResidualWeightsFormat::Int8H32)
VARIANTS(TIER, GatedResidualBatchTier::Le8, GatedResidualBatchTier::Le16, GatedResidualBatchTier::Le32)
PERSISTENT
KERNEL(GatedResidualReadMega)(
    device bfloat* stream,                                            // [batch_dim, stream_count, model_dim]
    const device float* prev_write_gates OPTIONAL(has_pending_write), // [batch_dim, stream_count]
    const device bfloat* prev_update OPTIONAL(has_pending_write),     // [batch_dim, model_dim]
    device bfloat* output,                                            // [batch_dim, model_dim]
    device float* write_gates OPTIONAL(has_write_gate),               // [batch_dim, stream_count]
    const constant GatedResidualReadWeights& weights,
    const constant GatedResidualReadScratch& scratch,
    device atomic_uint* counters,
    const constant uint& batch_dim,
    const uint down_k_splits SPECIALIZE,
    const uint write_k_splits SPECIALIZE,
    const uint model_dim SPECIALIZE,
    const uint stream_count SPECIALIZE,
    const uint low_rank_dim SPECIALIZE,
    const float norm_epsilon SPECIALIZE,
    const float norm_scale_offset SPECIALIZE,
    const bool has_pending_write SPECIALIZE,
    const bool has_write_gate SPECIALIZE,
    const bool has_output_rht SPECIALIZE,
    const uint workers SPECIALIZE,
    threadgroup float tgm[4 * 16 * 32],
    threadgroup uint tg_signs[8],
    threadgroup uint tg_flag[1],
    uint worker GROUPS(workers),
    uint lane THREADS(METAL_SIMD_SIZE),
    uint sg THREADS(GR_MEGA_SIMDGROUPS)
) {
  constexpr bool INT8 = FORMAT == GatedResidualWeightsFormat::Int8H32;
  constexpr bool USE_NAX = gr_is_mxu(MATMUL);
  constexpr bool NARROW_M6 = MATMUL == MetalMatmul::Mxu8x16x16;
  constexpr bool USE_W8A8 = USE_NAX && INT8;
  constexpr bool HALF_M = TIER == GatedResidualBatchTier::Le8;
  constexpr bool LARGE_BATCH = TIER == GatedResidualBatchTier::Le32;

  const uint stream_dim = stream_count * model_dim;
  const uint total_k_groups = stream_dim / GR_GROUP_SIZE;
  const uint down_blocks = low_rank_dim / 32u;
  const uint up_blocks = model_dim / 32u;
  const uint up_k_groups = low_rank_dim / GR_GROUP_SIZE;
  const float inv_streams = 1.0f / float(stream_count);

  const uint down_tasks = down_blocks * down_k_splits;
  const uint write_tasks = has_write_gate ? write_k_splits : 0u;
  const uint phase2_tasks = down_tasks + write_tasks;
  const uint norm_tasks = batch_dim * stream_count;

  const uint sub_tok = lane >> 3;
  const uint lane8 = lane & 7u;
  const uint c4 = lane8 * 4u;

  device atomic_uint* c_norm_done = counters; // up to 4 per-stream slots (counters + s * 16)
  device atomic_uint* c_hidden_done = counters + 64u;
  device atomic_uint* c_write_arrivals = counters + 80u;
  device atomic_uint* c_down_arrivals = counters + 96u;
  const bool per_stream_norm_sync =
      (down_k_splits % stream_count == 0u) && (stream_count <= 4u) && (model_dim % GR_GROUP_SIZE == 0u);
  const bool fast_up =
      USE_W8A8 && !LARGE_BATCH && (stream_count == 4u) && (up_k_groups == 4u) && (workers >= up_blocks);

  // ==========================================================================
  // Phase 1: Per-stream RMSNorm (+ optional fused pending write + native float4 gr_h32_vec8)
  // ==========================================================================
  for (uint task = worker; task < norm_tasks; task += workers) {
    const uint tok = task / stream_count;
    const uint s = task % stream_count;
    const size_t row_off = (size_t(tok) * stream_count + s) * model_dim;
    const uint scale_off = s * model_dim;

    if (model_dim == 2048u) {
      const uint ch = sg * 256u + lane * 8u;
      const uint4 raw = reinterpret_cast<const device uint4*>(stream + row_off)[ch >> 3];
      const float4 sc0 =
          *reinterpret_cast<const device float4*>(weights.norm_scales + scale_off + ch) + norm_scale_offset;
      const float4 sc1 =
          *reinterpret_cast<const device float4*>(weights.norm_scales + scale_off + ch + 4u) + norm_scale_offset;
      const uint down_in_sign = INT8 ? weights.down_input_signs[(scale_off + ch) >> 5] : 0u;
      float4 v0 = float4(as_type<bfloat4>(raw.xy));
      float4 v1 = float4(as_type<bfloat4>(raw.zw));
      if (has_pending_write) {
        const uint4 upd = reinterpret_cast<const device uint4*>(prev_update + size_t(tok) * model_dim)[ch >> 3];
        const float gate = prev_write_gates[size_t(tok) * stream_count + s];
        const bfloat4 u0 = bfloat4(fma(gate, float4(as_type<bfloat4>(upd.xy)), v0));
        const bfloat4 u1 = bfloat4(fma(gate, float4(as_type<bfloat4>(upd.zw)), v1));
        reinterpret_cast<device uint4*>(stream + row_off)[ch >> 3] = uint4(as_type<uint2>(u0), as_type<uint2>(u1));
        v0 = float4(u0);
        v1 = float4(u1);
      }
      const float sq = simd_sum(dot(v0, v0) + dot(v1, v1));
      // Force-hoist cold norm_scales + down_input_signs loads before threadgroup_barrier so all 3
      // cold DRAM streams (stream, norm_scales, down_input_signs) overlap in 1 round-trip (~350ns)
      // instead of 3 serialized stalls (~1.1us).
      const uint hoist_dep = simd_or(as_type<uint>(sc0.x) | as_type<uint>(sc1.x) | down_in_sign);
      if (lane == 0) {
        tgm[sg] = sq;
        tgm[8u + sg] = as_type<float>(hoist_dep);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const float inv_rms = rsqrt(
          ((tgm[0] + tgm[1]) + (tgm[2] + tgm[3]) + (tgm[4] + tgm[5]) + (tgm[6] + tgm[7])) / 2048.0f + norm_epsilon
      );
      const bfloat4 n0 = bfloat4(v0 * (inv_rms * sc0));
      const bfloat4 n1 = bfloat4(v1 * (inv_rms * sc1));
      gr_store_uint4(scratch.xn, (row_off + ch) >> 3, uint4(as_type<uint2>(n0), as_type<uint2>(n1)));

      if constexpr (INT8) {
        const uint off32 = (scale_off + ch) & 31u;
        float4 r0 = gr_apply_sign_word(float4(n0), down_in_sign, off32);
        float4 r1 = gr_apply_sign_word(float4(n1), down_in_sign, off32 + 4u);
        gr_h32_vec8(r0, r1, lane);
        if constexpr (USE_W8A8) {
          const float4 m4 = max(abs(r0), abs(r1));
          float amax = max(max(m4.x, m4.y), max(m4.z, m4.w));
          amax = max(amax, simd_shuffle_xor(amax, 1));
          amax = max(amax, simd_shuffle_xor(amax, 2));
          amax = max(amax, simd_shuffle_xor(amax, 4));
          const float scale = amax > 0.0f ? (amax / 127.0f) : 0.0f;
          const float inv_scale = amax > 0.0f ? (127.0f / amax) : 0.0f;
          const uint q0 = as_type<uint>(char4(rint(clamp(r0 * inv_scale, -127.0f, 127.0f))));
          const uint q1 = as_type<uint>(char4(rint(clamp(r1 * inv_scale, -127.0f, 127.0f))));
          const uint g = (scale_off + ch) >> 6;
          const uint l8 = lane & 7u;
          const uint base8 = lane & ~7u;
          const uint cy = l8 & 3u;
          const uint hi_cy = cy >> 1;
          const bool odd_cy = (cy & 1u) != 0u;
          const uint w0 = odd_cy ? simd_shuffle(q1, base8 + 0u + hi_cy) : simd_shuffle(q0, base8 + 0u + hi_cy);
          const uint w1 = odd_cy ? simd_shuffle(q1, base8 + 2u + hi_cy) : simd_shuffle(q0, base8 + 2u + hi_cy);
          const uint w2 = odd_cy ? simd_shuffle(q1, base8 + 4u + hi_cy) : simd_shuffle(q0, base8 + 4u + hi_cy);
          const uint w3 = odd_cy ? simd_shuffle(q1, base8 + 6u + hi_cy) : simd_shuffle(q0, base8 + 6u + hi_cy);
          if (l8 < 4u) {
            gr_store_uint4(scratch.xn_rot, (size_t(tok) * total_k_groups + g) * 4u + cy, uint4(w0, w1, w2, w3));
            if (l8 == 0u)
              scratch.xn_rot_scales[size_t(tok) * total_k_groups + g] = scale;
          }
        } else {
          const bfloat4 b0 = bfloat4(r0);
          const bfloat4 b1 = bfloat4(r1);
          gr_store_uint4(scratch.xn_rot, (row_off + ch) >> 3, uint4(as_type<uint2>(b0), as_type<uint2>(b1)));
        }
      }
    } else {
      gr_norm_stream<GR_MEGA_SIMDGROUPS, INT8, USE_W8A8>(
          stream,
          prev_write_gates,
          prev_update,
          has_pending_write,
          weights.norm_scales,
          weights.down_input_signs,
          scratch.xn,
          scratch.xn_rot,
          scratch.xn_rot_scales,
          tok,
          s,
          model_dim,
          stream_count,
          norm_epsilon,
          norm_scale_offset,
          tgm,
          sg,
          lane
      );
    }

    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (sg == 0 && lane == 0) {
      if (per_stream_norm_sync)
        grid_publish(c_norm_done + s * 16u);
      else
        grid_publish(c_norm_done);
    }
  }

  if (!per_stream_norm_sync)
    grid_wait(c_norm_done, norm_tasks, sg, lane);

  // ==========================================================================
  // Phase 2: W_down [R, S*D] + dedicated 1-pass W_write [S, S*D]
  // ==========================================================================
  // Force-hoist all cold sign words in parallel (single non-divergent load across lanes 0..6).
  if (sg == 0) {
    const device uint* sign_ptr = nullptr;
    if constexpr (USE_W8A8 && !LARGE_BATCH) {
      if (fast_up && worker < up_blocks) {
        if (lane < 4u)
          sign_ptr = weights.up_output_signs + ((lane * model_dim + worker * 32u) >> 5);
        else if (lane == 4u && has_output_rht)
          sign_ptr = weights.output_rht_signs + worker;
      }
    }
    if constexpr (INT8) {
      if (worker < down_tasks) {
        const uint init_blk = worker / down_k_splits;
        if (lane == 5u)
          sign_ptr = weights.down_output_signs + init_blk;
        else if (lane == 6u)
          sign_ptr = weights.up_input_signs + init_blk;
      }
    }
    if (lane < 7u)
      tg_signs[lane] = sign_ptr ? *sign_ptr : 0u;
  }

  for (uint task = worker; task < phase2_tasks; task += workers) {
    if (task >= down_tasks) {
      // Unified 1-pass W_write: processes 4 output streams at a time so scratch.xn is read once per 4 streams.
      const uint w_split = task - down_tasks;
      const uint g_begin = (w_split * total_k_groups) / write_k_splits;
      const uint g_end = ((w_split + 1u) * total_k_groups) / write_k_splits;
      const uint pkts_per_row = stream_dim / 8u;
      const uint pkt_begin = g_begin * 8u;
      const uint pkt_end = g_end * 8u;
      const uint tid = sg * METAL_SIMD_SIZE + lane;
      const auto* ww = reinterpret_cast<const device uint4*>(weights.write_weights);

      // Single-pass weight preload when 1 thread covers <= 1 uint4 packet (e.g., 4 TGs x 256 threads = 1,024 pkts).
      const bool single_pkt_pass = (pkt_end - pkt_begin) <= (GR_MEGA_SIMDGROUPS * METAL_SIMD_SIZE);
      if (single_pkt_pass && stream_count <= 4u) {
        const uint pkt = pkt_begin + tid;
        const bool in_range = pkt < pkt_end;
        uint4 w_reg[4] = {};
        if (in_range) {
          for (uint s = 0; s < stream_count; ++s)
            w_reg[s] = load_cache_control<CachePolicy::BypassL1L2>(ww + size_t(s) * pkts_per_row + pkt);
        }

        if (per_stream_norm_sync) {
          const uint g_per_s = model_dim / GR_GROUP_SIZE;
          const uint s_lo = g_begin / g_per_s;
          const uint s_hi = (g_end - 1u) / g_per_s;
          for (uint st = s_lo; st <= s_hi; ++st)
            grid_wait(c_norm_done + st * 16u, batch_dim, sg, lane);
        }

        float4 wa[4], wb[4];
        for (uint s = 0; s < stream_count; ++s) {
          wa[s] = float4(as_type<bfloat4>(w_reg[s].xy));
          wb[s] = float4(as_type<bfloat4>(w_reg[s].zw));
        }

        for (uint t = 0; t < batch_dim; ++t) {
          const uint4 x = in_range ? gr_load_uint4(scratch.xn, size_t(t) * pkts_per_row + pkt) : uint4(0);
          const float4 xa = float4(as_type<bfloat4>(x.xy));
          const float4 xb = float4(as_type<bfloat4>(x.zw));
          for (uint s = 0; s < stream_count; ++s) {
            const float d = simd_sum(in_range ? (dot(wa[s], xa) + dot(wb[s], xb)) : 0.0f);
            if (lane == 0)
              tgm[(t * stream_count + s) * GR_MEGA_SIMDGROUPS + sg] = d;
          }
        }
      } else {
        if (per_stream_norm_sync) {
          const uint g_per_s = model_dim / GR_GROUP_SIZE;
          const uint s_lo = g_begin / g_per_s;
          const uint s_hi = (g_end - 1u) / g_per_s;
          for (uint st = s_lo; st <= s_hi; ++st)
            grid_wait(c_norm_done + st * 16u, batch_dim, sg, lane);
        }

        for (uint s0 = 0; s0 < stream_count; s0 += 4u) {
          const uint sc = min(4u, stream_count - s0);
          for (uint t = 0; t < batch_dim; ++t) {
            float acc[4] = {};
            for (uint pkt = pkt_begin + tid; pkt < pkt_end; pkt += GR_MEGA_SIMDGROUPS * METAL_SIMD_SIZE) {
              const uint4 x = gr_load_uint4(scratch.xn, size_t(t) * pkts_per_row + pkt);
              const float4 xa = float4(as_type<bfloat4>(x.xy));
              const float4 xb = float4(as_type<bfloat4>(x.zw));
              for (uint ds = 0; ds < sc; ++ds) {
                const uint4 w = load_cache_control<CachePolicy::BypassL1L2>(ww + size_t(s0 + ds) * pkts_per_row + pkt);
                acc[ds] += dot(float4(as_type<bfloat4>(w.xy)), xa) + dot(float4(as_type<bfloat4>(w.zw)), xb);
              }
            }
            for (uint ds = 0; ds < sc; ++ds) {
              const float d = simd_sum(acc[ds]);
              if (lane == 0)
                tgm[(t * stream_count + (s0 + ds)) * GR_MEGA_SIMDGROUPS + sg] = d;
            }
          }
        }
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint total_entries = batch_dim * stream_count;
      for (uint e = tid; e < total_entries; e += GR_MEGA_SIMDGROUPS * METAL_SIMD_SIZE) {
        const uint b = e * GR_MEGA_SIMDGROUPS;
        scratch.write_partials[size_t(w_split) * total_entries + e] =
            ((tgm[b] + tgm[b + 1u]) + (tgm[b + 2u] + tgm[b + 3u])) +
            ((tgm[b + 4u] + tgm[b + 5u]) + (tgm[b + 6u] + tgm[b + 7u]));
      }
      threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
      if (sg == 0 && last_producer(c_write_arrivals, write_k_splits, lane)) {
        for (uint e = lane; e < total_entries; e += METAL_SIMD_SIZE) {
          float sum = 0.0f;
          for (uint sp = 0; sp < write_k_splits; ++sp)
            sum += scratch.write_partials[size_t(sp) * total_entries + e];
          write_gates[e] = 2.0f * sigmoid(sum * inv_streams);
        }
      }
      continue;
    }

    const uint blk = task / down_k_splits;
    const uint split = task % down_k_splits;
    if constexpr (INT8) {
      if (task != worker && sg == 0) {
        if (lane == 5u)
          tg_signs[5] = weights.down_output_signs[blk];
        else if (lane == 6u)
          tg_signs[6] = weights.up_input_signs[blk];
      }
    }

    const uint g_begin = (split * total_k_groups) / down_k_splits;
    const uint g_end = ((split + 1u) * total_k_groups) / down_k_splits;
    const uint g_span = g_end - g_begin;
    const uint row_half = sg & 1u;
    const uint k_qtr = sg >> 1; // 0..3
    const uint sg_g0 = g_begin + (k_qtr * g_span) / 4u;
    const uint sg_g1 = g_begin + ((k_qtr + 1u) * g_span) / 4u;
    const uint row0 = blk * 32u + row_half * 16u;

    constexpr uint num_panels = LARGE_BATCH ? 2u : 1u;
    if constexpr (USE_NAX) {
      if constexpr (!LARGE_BATCH) {
        F32x8 sums[1][1];
        if constexpr (USE_W8A8) {
          // Preload first 2 G64 groups of W_down (1.0 MiB = 50% of W_down) + scales directly into
          // registers BEFORE grid_wait(c_norm_done) so Norm latency overlaps with cold DRAM with
          // zero double-reads.
          const ushort2 cell = gr_nax_cell(lane);
          const uint tile_n0 = row0 >> 4;
          const auto* w_pkts = reinterpret_cast<const device uint4*>(weights.down_weights);
          const uint lane_u0 = cell.x * 4u + cell.y;
          const uint lane_u1 = (cell.x + 8u) * 4u + cell.y;
          const bool has_pre2 = (sg_g0 + 1u) < sg_g1;
          uint4 p_u0_a = uint4(0), p_u1_a = uint4(0), p_u0_b = uint4(0), p_u1_b = uint4(0);
          float4 p_ws_a = float4(0.0f), p_ws_b = float4(0.0f);
          if (has_pre2) {
            const size_t tb0 = (size_t(tile_n0) * total_k_groups + sg_g0) * 64u;
            const size_t tb1 = tb0 + 64u;
            p_u0_a = load_cache_control<CachePolicy::BypassL1L2>(w_pkts + tb0 + lane_u0);
            p_u1_a = load_cache_control<CachePolicy::BypassL1L2>(w_pkts + tb0 + lane_u1);
            p_u0_b = load_cache_control<CachePolicy::BypassL1L2>(w_pkts + tb1 + lane_u0);
            p_u1_b = load_cache_control<CachePolicy::BypassL1L2>(w_pkts + tb1 + lane_u1);
            p_ws_a = float4(*reinterpret_cast<const device bfloat4*>(
                weights.down_scales + size_t(sg_g0) * low_rank_dim + row0 + cell.y * 4u
            ));
            p_ws_b = float4(*reinterpret_cast<const device bfloat4*>(
                weights.down_scales + size_t(sg_g0 + 1u) * low_rank_dim + row0 + cell.y * 4u
            ));
          }

          if (per_stream_norm_sync) {
            const uint s_sync = (split * stream_count) / down_k_splits;
            grid_wait(c_norm_done + s_sync * 16u, batch_dim, sg, lane);
          }

          F32x8 pre_acc = F32x8(0.0f);
          if (has_pre2) {
            const uint t0 = min(uint(cell.x), batch_dim - 1u);
            const uint t1 = HALF_M ? t0 : min(uint(cell.x) + 8u, batch_dim - 1u);
            const size_t a_row0 = size_t(t0) * (total_k_groups * 4u);
            const size_t a_row1 = size_t(t1) * (total_k_groups * 4u);
            const size_t sc_row0 = size_t(t0) * total_k_groups;
            const size_t sc_row1 = size_t(t1) * total_k_groups;
            gr_nax_i8_accum_group<HALF_M, NARROW_M6>(
                scratch.xn_rot,
                scratch.xn_rot_scales,
                a_row0,
                a_row1,
                sc_row0,
                sc_row1,
                sg_g0,
                cell.y,
                p_u0_a,
                p_u1_a,
                p_ws_a,
                pre_acc
            );
            gr_nax_i8_accum_group<HALF_M, NARROW_M6>(
                scratch.xn_rot,
                scratch.xn_rot_scales,
                a_row0,
                a_row1,
                sc_row0,
                sc_row1,
                sg_g0 + 1u,
                cell.y,
                p_u0_b,
                p_u1_b,
                p_ws_b,
                pre_acc
            );
          }
          const uint rem_g0 = has_pre2 ? (sg_g0 + 2u) : sg_g0;
          gr_project_nax_i8<1, 1, CachePolicy::BypassL1L2, false, HALF_M, true, NARROW_M6>(
              scratch.xn_rot,
              scratch.xn_rot_scales,
              weights.down_weights,
              weights.down_scales,
              0u,
              batch_dim,
              row0,
              low_rank_dim,
              stream_dim,
              rem_g0,
              sg_g1,
              lane,
              sums
          );
          if (has_pre2) {
            sums[0][0].lo += pre_acc.lo;
            if constexpr (!HALF_M)
              sums[0][0].hi += pre_acc.hi;
          }
        } else {
          if (per_stream_norm_sync) {
            const uint s_sync = (split * stream_count) / down_k_splits;
            grid_wait(c_norm_done + s_sync * 16u, batch_dim, sg, lane);
          }
          gr_project_nax_bf16<1, 1, CachePolicy::BypassL1L2, HALF_M>(
              scratch.xn,
              weights.down_weights,
              0u,
              batch_dim,
              row0,
              stream_dim,
              sg_g0,
              sg_g1,
              lane,
              sums
          );
        }
        gr_store_nax_to_tgm<1, 1>(sums, batch_dim, row_half * 16u, lane, tgm + k_qtr * (16u * 32u), 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint tok = sg * 4u + sub_tok;
        if (tok < batch_dim) {
          const float4 v = (*reinterpret_cast<const threadgroup float4*>(tgm + (0u * 16u + tok) * 32u + c4) +
                            *reinterpret_cast<const threadgroup float4*>(tgm + (1u * 16u + tok) * 32u + c4)) +
                           (*reinterpret_cast<const threadgroup float4*>(tgm + (2u * 16u + tok) * 32u + c4) +
                            *reinterpret_cast<const threadgroup float4*>(tgm + (3u * 16u + tok) * 32u + c4));
          if (down_k_splits == 1u) {
            gr_store_hidden_vec4_preloaded<INT8, USE_W8A8>(
                v,
                INT8 ? tg_signs[5] : 0u,
                INT8 ? tg_signs[6] : 0u,
                scratch.hidden,
                scratch.hidden_scales,
                tok,
                blk,
                low_rank_dim,
                inv_streams,
                lane
            );
          } else {
            const size_t dp_off = ((size_t(blk) * batch_dim + tok) * down_k_splits + split) * 32u + c4;
            *reinterpret_cast<coherent(device) device float4*>(scratch.down_partials + dp_off) = v;
          }
        }
      } else {
        if (per_stream_norm_sync) {
          const uint s_sync = (split * stream_count) / down_k_splits;
          grid_wait(c_norm_done + s_sync * 16u, batch_dim, sg, lane);
        }
        F32x8 sums[2][1];
        if constexpr (USE_W8A8) {
          gr_project_nax_i8<2, 1, CachePolicy::BypassL1L2, false, false, false, NARROW_M6>(
              scratch.xn_rot,
              scratch.xn_rot_scales,
              weights.down_weights,
              weights.down_scales,
              0u,
              batch_dim,
              row0,
              low_rank_dim,
              stream_dim,
              sg_g0,
              sg_g1,
              lane,
              sums
          );
        } else {
          gr_project_nax_bf16<2, 1, CachePolicy::BypassL1L2>(
              scratch.xn,
              weights.down_weights,
              0u,
              batch_dim,
              row0,
              stream_dim,
              sg_g0,
              sg_g1,
              lane,
              sums
          );
        }
        for (uint p = 0; p < 2u; ++p) {
          const uint t_base = p * 16u;
          const uint tc = min(16u, batch_dim - t_base);
          F32x8 one[1][1] = {{sums[p][0]}};
          gr_store_nax_to_tgm<1, 1>(one, tc, row_half * 16u, lane, tgm + k_qtr * (16u * 32u), 32u);
          threadgroup_barrier(mem_flags::mem_threadgroup);

          const uint lt = sg * 4u + sub_tok;
          if (lt < tc) {
            const float4 v = (*reinterpret_cast<const threadgroup float4*>(tgm + (0u * 16u + lt) * 32u + c4) +
                              *reinterpret_cast<const threadgroup float4*>(tgm + (1u * 16u + lt) * 32u + c4)) +
                             (*reinterpret_cast<const threadgroup float4*>(tgm + (2u * 16u + lt) * 32u + c4) +
                              *reinterpret_cast<const threadgroup float4*>(tgm + (3u * 16u + lt) * 32u + c4));
            if (down_k_splits == 1u) {
              gr_store_hidden_vec4_preloaded<INT8, USE_W8A8>(
                  v,
                  INT8 ? tg_signs[5] : 0u,
                  INT8 ? tg_signs[6] : 0u,
                  scratch.hidden,
                  scratch.hidden_scales,
                  t_base + lt,
                  blk,
                  low_rank_dim,
                  inv_streams,
                  lane
              );
            } else {
              const size_t dp_off = ((size_t(blk) * batch_dim + (t_base + lt)) * down_k_splits + split) * 32u + c4;
              *reinterpret_cast<coherent(device) device float4*>(scratch.down_partials + dp_off) = v;
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
    } else {
      if (per_stream_norm_sync) {
        const uint s_sync = (split * stream_count) / down_k_splits;
        grid_wait(c_norm_done + s_sync * 16u, batch_dim, sg, lane);
      }
      const auto* down_act = INT8 ? scratch.xn_rot : static_cast<const coherent(device) device void*>(scratch.xn);
      for (uint p = 0; p < num_panels; ++p) {
        const uint t_base = p * 16u;
        if (t_base >= batch_dim)
          break;
        const uint tc = min(16u, batch_dim - t_base);
        if (tc <= 2u) {
          gr_project_rows_simd<2, INT8, CachePolicy::BypassL1L2>(
              down_act,
              weights.down_weights,
              weights.down_scales,
              t_base,
              tc,
              row0,
              16u,
              low_rank_dim,
              stream_dim,
              sg_g0,
              sg_g1,
              lane,
              tgm + k_qtr * (16u * 32u) + row_half * 16u,
              32u
          );
        } else if constexpr (HALF_M) {
          gr_project_simd8<1, INT8, CachePolicy::BypassL1>(
              down_act,
              weights.down_weights,
              weights.down_scales,
              t_base,
              tc,
              row0,
              low_rank_dim,
              stream_dim,
              sg_g0,
              sg_g1,
              lane,
              tgm + k_qtr * (16u * 32u),
              32u,
              row_half * 16u
          );
        } else {
          gr_project_simd8<2, INT8, CachePolicy::BypassL1>(
              down_act,
              weights.down_weights,
              weights.down_scales,
              t_base,
              tc,
              row0,
              low_rank_dim,
              stream_dim,
              sg_g0,
              sg_g1,
              lane,
              tgm + k_qtr * (16u * 32u),
              32u,
              row_half * 16u
          );
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint lt = sg * 4u + sub_tok;
        if (lt < tc) {
          const float4 v = (*reinterpret_cast<const threadgroup float4*>(tgm + (0u * 16u + lt) * 32u + c4) +
                            *reinterpret_cast<const threadgroup float4*>(tgm + (1u * 16u + lt) * 32u + c4)) +
                           (*reinterpret_cast<const threadgroup float4*>(tgm + (2u * 16u + lt) * 32u + c4) +
                            *reinterpret_cast<const threadgroup float4*>(tgm + (3u * 16u + lt) * 32u + c4));
          if (down_k_splits == 1u) {
            gr_store_hidden_vec4_preloaded<INT8, false>(
                v,
                INT8 ? tg_signs[5] : 0u,
                INT8 ? tg_signs[6] : 0u,
                scratch.hidden,
                scratch.hidden_scales,
                t_base + lt,
                blk,
                low_rank_dim,
                inv_streams,
                lane
            );
          } else {
            const size_t dp_off = ((size_t(blk) * batch_dim + (t_base + lt)) * down_k_splits + split) * 32u + c4;
            *reinterpret_cast<coherent(device) device float4*>(scratch.down_partials + dp_off) = v;
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }

    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (down_k_splits == 1u) {
      if (sg == 0 && lane == 0)
        grid_publish(c_hidden_done);
    } else {
      if (sg == 0 && lane == 0) {
        tg_flag[0] = uint(
            atomic_fetch_add_explicit(c_down_arrivals + blk * 16u, 1u, memory_order_acq_rel, mem_flags::mem_device) +
                1u ==
            down_k_splits
        );
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tg_flag[0]) {
        const uint d_sign = INT8 ? tg_signs[5] : 0u;
        const uint u_sign = INT8 ? tg_signs[6] : 0u;
        if (down_k_splits == 8u && HALF_M) {
          const uint tok = sg;
          if (tok < batch_dim) {
            const uint sp0 = lane >> 3;
            const uint sp1 = sp0 + 4u;
            const size_t base = (size_t(blk) * batch_dim + tok) * 8u * 32u + c4;
            const float4 p0 =
                *reinterpret_cast<const coherent(device) device float4*>(scratch.down_partials + base + sp0 * 32u);
            const float4 p1 =
                *reinterpret_cast<const coherent(device) device float4*>(scratch.down_partials + base + sp1 * 32u);
            float4 sum = p0 + p1;
            sum += simd_shuffle_xor(sum, 16);
            sum += simd_shuffle_xor(sum, 8);
            gr_store_hidden_vec4_preloaded<INT8, USE_W8A8, true>(
                sum,
                d_sign,
                u_sign,
                scratch.hidden,
                scratch.hidden_scales,
                tok,
                blk,
                low_rank_dim,
                inv_streams,
                lane
            );
          }
        } else {
          const uint tok = sg * 4u + sub_tok;
          if (tok < batch_dim) {
            float4 sum = float4(0.0f);
            for (uint sp = 0; sp < down_k_splits; ++sp) {
              const size_t dp_off = ((size_t(blk) * batch_dim + tok) * down_k_splits + sp) * 32u + c4;
              sum += *reinterpret_cast<const coherent(device) device float4*>(scratch.down_partials + dp_off);
            }
            gr_store_hidden_vec4_preloaded<INT8, USE_W8A8>(
                sum,
                d_sign,
                u_sign,
                scratch.hidden,
                scratch.hidden_scales,
                tok,
                blk,
                low_rank_dim,
                inv_streams,
                lane
            );
          }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        if (sg == 0 && lane == 0)
          grid_publish(c_hidden_done);
      }
    }
  }

  // ==========================================================================
  // Phase 3: W_up [S*D, R]
  // ==========================================================================
  if (worker >= up_blocks)
    return;

  if constexpr (USE_W8A8 && !LARGE_BATCH) {
    if (fast_up) {
      const ushort2 cell = gr_nax_cell(lane);
      const uint u0_off = cell.x * 4u + cell.y;
      const uint u1_off = (cell.x + 8u) * 4u + cell.y;
      const uint s = sg & 3u;
      const uint k_half = sg >> 2;
      const uint g0 = k_half * 2u;
      const uint g1 = g0 + 1u;
      const uint ch_blk = worker;
      const uint u_row0 = s * model_dim + ch_blk * 32u;
      const uint u_tile_n0 = u_row0 >> 4;
      const auto* u_pkts = reinterpret_cast<const device uint4*>(weights.up_weights);

      // Preload W_up[g0] (and for b=9..16 where HIDDEN_REDUCE is longer, also W_up[g1]) into
      // registers before grid_wait(c_hidden_done) so DRAM overlaps with last_producer.
      const uint col0 = cell.y * 4u;
      uint4 u0_a[2], u1_a[2], u0_b[2], u1_b[2];
      float4 ws_a[2], ws_b[2];
      UZU_UNROLL(full)
      for (uint n = 0; n < 2u; ++n) {
        const size_t tb0 = (size_t(u_tile_n0 + n) * 4u + g0) * 64u;
        u0_a[n] = load_cache_control<CachePolicy::BypassL1L2>(u_pkts + tb0 + u0_off);
        u1_a[n] = load_cache_control<CachePolicy::BypassL1L2>(u_pkts + tb0 + u1_off);
        ws_a[n] = float4(*reinterpret_cast<const device bfloat4*>(
            weights.up_scales + size_t(g0) * stream_dim + u_row0 + n * 16u + cell.y * 4u
        ));
      }
      if constexpr (!HALF_M) {
        UZU_UNROLL(full)
        for (uint n = 0; n < 2u; ++n) {
          const size_t tb1 = (size_t(u_tile_n0 + n) * 4u + g1) * 64u;
          u0_b[n] = load_cache_control<CachePolicy::BypassL1L2>(u_pkts + tb1 + u0_off);
          u1_b[n] = load_cache_control<CachePolicy::BypassL1L2>(u_pkts + tb1 + u1_off);
          ws_b[n] = float4(*reinterpret_cast<const device bfloat4*>(
              weights.up_scales + size_t(g1) * stream_dim + u_row0 + n * 16u + cell.y * 4u
          ));
        }
      }

      // Wait for all down_blocks (which transitively completes all per-stream Phase 1 norms).
      grid_wait(c_hidden_done, down_blocks, sg, lane);

      const uint t0 = min(uint(cell.x), batch_dim - 1u);
      const uint t1 = min(uint(cell.x) + 8u, batch_dim - 1u);
      const size_t a_row0 = size_t(t0) * (4u * 4u);
      const size_t a_row1 = size_t(t1) * (4u * 4u);
      const size_t sc_row0 = size_t(t0) * 8u;
      const size_t sc_row1 = size_t(t1) * 8u;

      F32x8 sums[1][2] = {{F32x8(0.0f), F32x8(0.0f)}};

      // Group g0 (already in registers).
      {
        const uint4 a0 = gr_load_uint4(scratch.hidden, a_row0 + g0 * 4u + cell.y);
        const uint4 a1 = HALF_M ? a0 : gr_load_uint4(scratch.hidden, a_row1 + g0 * 4u + cell.y);
        const float2 as0 = gr_load_f32x2(scratch.hidden_scales, sc_row0 + g0 * 2u);
        const float2 as1 = HALF_M ? as0 : gr_load_f32x2(scratch.hidden_scales, sc_row1 + g0 * 2u);
        UZU_UNROLL(full)
        for (uint n = 0; n < 2u; ++n)
          gr_nax_i8_mma_g32<HALF_M, NARROW_M6>(a0, a1, as0, as1, u0_a[n], u1_a[n], ws_a[n], sums[0][n]);
      }

      if constexpr (HALF_M) {
        UZU_UNROLL(full)
        for (uint n = 0; n < 2u; ++n) {
          const size_t tb1 = (size_t(u_tile_n0 + n) * 4u + g1) * 64u;
          u0_b[n] = load_cache_control<CachePolicy::BypassL1L2>(u_pkts + tb1 + u0_off);
          u1_b[n] = load_cache_control<CachePolicy::BypassL1L2>(u_pkts + tb1 + u1_off);
          ws_b[n] = float4(*reinterpret_cast<const device bfloat4*>(
              weights.up_scales + size_t(g1) * stream_dim + u_row0 + n * 16u + cell.y * 4u
          ));
        }
      }

      // Load normalized stream values after c_hidden_done (overlapped with g1 MMA).
      bfloat4 x_lo0 = bfloat4(0.0bf), x_lo1 = bfloat4(0.0bf);
      bfloat4 x_hi0 = bfloat4(0.0bf), x_hi1 = bfloat4(0.0bf);
      if (k_half == 0u) {
        if (cell.x < batch_dim) {
          const size_t x_off0 = (size_t(cell.x) * 4u + s) * model_dim + ch_blk * 32u + col0;
          x_lo0 = *reinterpret_cast<const coherent(device) device bfloat4*>(scratch.xn + x_off0);
          x_lo1 = *reinterpret_cast<const coherent(device) device bfloat4*>(scratch.xn + x_off0 + 16u);
        }
        if constexpr (!HALF_M) {
          if (cell.x + 8u < batch_dim) {
            const size_t x_off1 = (size_t(cell.x + 8u) * 4u + s) * model_dim + ch_blk * 32u + col0;
            x_hi0 = *reinterpret_cast<const coherent(device) device bfloat4*>(scratch.xn + x_off1);
            x_hi1 = *reinterpret_cast<const coherent(device) device bfloat4*>(scratch.xn + x_off1 + 16u);
          }
        }
      }

      // Group g1.
      {
        const uint4 a0 = gr_load_uint4(scratch.hidden, a_row0 + g1 * 4u + cell.y);
        const uint4 a1 = HALF_M ? a0 : gr_load_uint4(scratch.hidden, a_row1 + g1 * 4u + cell.y);
        const float2 as0 = gr_load_f32x2(scratch.hidden_scales, sc_row0 + g1 * 2u);
        const float2 as1 = HALF_M ? as0 : gr_load_f32x2(scratch.hidden_scales, sc_row1 + g1 * 2u);
        UZU_UNROLL(full)
        for (uint n = 0; n < 2u; ++n)
          gr_nax_i8_mma_g32<HALF_M, NARROW_M6>(a0, a1, as0, as1, u0_b[n], u1_b[n], ws_b[n], sums[0][n]);
      }

      threadgroup float* s_tgm = tgm + s * (16u * 32u);
      float4 lo0 = sums[0][0].lo, lo1 = sums[0][1].lo;
      gr_nax_h32(lo0, lo1, lane);
      float4 hi0 = sums[0][0].hi, hi1 = sums[0][1].hi;
      if constexpr (!HALF_M)
        gr_nax_h32(hi0, hi1, lane);

      if (k_half == 1u) {
        if (cell.x < batch_dim) {
          *reinterpret_cast<threadgroup float4*>(s_tgm + cell.x * 32u + col0) = lo0;
          *reinterpret_cast<threadgroup float4*>(s_tgm + cell.x * 32u + 16u + col0) = lo1;
        }
        if constexpr (!HALF_M) {
          if (cell.x + 8u < batch_dim) {
            *reinterpret_cast<threadgroup float4*>(s_tgm + (cell.x + 8u) * 32u + col0) = hi0;
            *reinterpret_cast<threadgroup float4*>(s_tgm + (cell.x + 8u) * 32u + 16u + col0) = hi1;
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (k_half == 0u) {
        const uint up_out_sign_word = tg_signs[s];
        if (cell.x < batch_dim) {
          const float4 v0 = gr_apply_sign_word(
              lo0 + *reinterpret_cast<const threadgroup float4*>(s_tgm + cell.x * 32u + col0),
              up_out_sign_word,
              col0
          );
          const float4 v1 = gr_apply_sign_word(
              lo1 + *reinterpret_cast<const threadgroup float4*>(s_tgm + cell.x * 32u + 16u + col0),
              up_out_sign_word,
              16u + col0
          );
          const float4 xf0 = float4(x_lo0);
          const float4 xf1 = float4(x_lo1);
          *reinterpret_cast<threadgroup float4*>(s_tgm + cell.x * 32u + col0) =
              float4(sigmoid(v0.x) * xf0.x, sigmoid(v0.y) * xf0.y, sigmoid(v0.z) * xf0.z, sigmoid(v0.w) * xf0.w);
          *reinterpret_cast<threadgroup float4*>(s_tgm + cell.x * 32u + 16u + col0) =
              float4(sigmoid(v1.x) * xf1.x, sigmoid(v1.y) * xf1.y, sigmoid(v1.z) * xf1.z, sigmoid(v1.w) * xf1.w);
        }
        if constexpr (!HALF_M) {
          if (cell.x + 8u < batch_dim) {
            const float4 v0 = gr_apply_sign_word(
                hi0 + *reinterpret_cast<const threadgroup float4*>(s_tgm + (cell.x + 8u) * 32u + col0),
                up_out_sign_word,
                col0
            );
            const float4 v1 = gr_apply_sign_word(
                hi1 + *reinterpret_cast<const threadgroup float4*>(s_tgm + (cell.x + 8u) * 32u + 16u + col0),
                up_out_sign_word,
                16u + col0
            );
            const float4 xf0 = float4(x_hi0);
            const float4 xf1 = float4(x_hi1);
            *reinterpret_cast<threadgroup float4*>(s_tgm + (cell.x + 8u) * 32u + col0) =
                float4(sigmoid(v0.x) * xf0.x, sigmoid(v0.y) * xf0.y, sigmoid(v0.z) * xf0.z, sigmoid(v0.w) * xf0.w);
            *reinterpret_cast<threadgroup float4*>(s_tgm + (cell.x + 8u) * 32u + 16u + col0) =
                float4(sigmoid(v1.x) * xf1.x, sigmoid(v1.y) * xf1.y, sigmoid(v1.z) * xf1.z, sigmoid(v1.w) * xf1.w);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const uint tok = sg * 4u + sub_tok;
      if (tok < batch_dim) {
        const float4 sum = (*reinterpret_cast<const threadgroup float4*>(tgm + (0u * 16u + tok) * 32u + c4) +
                            *reinterpret_cast<const threadgroup float4*>(tgm + (1u * 16u + tok) * 32u + c4)) +
                           (*reinterpret_cast<const threadgroup float4*>(tgm + (2u * 16u + tok) * 32u + c4) +
                            *reinterpret_cast<const threadgroup float4*>(tgm + (3u * 16u + tok) * 32u + c4));
        gr_store_output_vec4_preloaded(sum, 0.25f, has_output_rht, tg_signs[4], output, tok, ch_blk, model_dim, lane);
      }
      return;
    }
  }

  // General Phase 3 fallback (BF16, Simd, b=17..32, arbitrary shapes)
  grid_wait(c_hidden_done, down_blocks, sg, lane);

  for (uint ch_blk = worker; ch_blk < up_blocks; ch_blk += workers) {
    const uint row_half = sg & 1u;
    const uint s_slot = sg >> 1;

    for (uint t_base = 0; t_base < batch_dim; t_base += 16u) {
      const uint tc = min(16u, batch_dim - t_base);
      float4 acc_sum = float4(0.0f);

      for (uint s_base = 0; s_base < stream_count; s_base += 4u) {
        const uint s = s_base + s_slot;
        threadgroup float* s_tgm = tgm + s_slot * (16u * 32u);
        if (s < stream_count) {
          const uint row0 = s * model_dim + ch_blk * 32u + row_half * 16u;
          if constexpr (USE_NAX) {
            F32x8 sums[1][1];
            if constexpr (USE_W8A8) {
              gr_project_nax_i8<1, 1, CachePolicy::BypassL1L2, true, HALF_M, false, NARROW_M6>(
                  scratch.hidden,
                  scratch.hidden_scales,
                  weights.up_weights,
                  weights.up_scales,
                  t_base,
                  batch_dim,
                  row0,
                  stream_dim,
                  low_rank_dim,
                  0u,
                  up_k_groups,
                  lane,
                  sums
              );
              gr_store_nax_to_tgm<1, 1>(sums, tc, row_half * 16u, lane, s_tgm, 32u);
            } else {
              gr_project_nax_bf16<1, 1, CachePolicy::BypassL1L2, HALF_M>(
                  scratch.hidden,
                  weights.up_weights,
                  t_base,
                  batch_dim,
                  row0,
                  low_rank_dim,
                  0u,
                  up_k_groups,
                  lane,
                  sums
              );
              const ushort2 cell = gr_nax_cell(lane);
              const uint c_col = row_half * 16u + cell.y * 4u;
              if (cell.x < tc) {
                const size_t x_off0 = (size_t(t_base + cell.x) * stream_count + s) * model_dim + ch_blk * 32u + c_col;
                const float4 x0 =
                    float4(*reinterpret_cast<const coherent(device) device bfloat4*>(scratch.xn + x_off0));
                const float4 v0 = sums[0][0].lo;
                *reinterpret_cast<threadgroup float4*>(s_tgm + cell.x * 32u + c_col) =
                    float4(sigmoid(v0.x) * x0.x, sigmoid(v0.y) * x0.y, sigmoid(v0.z) * x0.z, sigmoid(v0.w) * x0.w);
              }
              if constexpr (!HALF_M) {
                if (cell.x + 8u < tc) {
                  const size_t x_off1 =
                      (size_t(t_base + cell.x + 8u) * stream_count + s) * model_dim + ch_blk * 32u + c_col;
                  const float4 x1 =
                      float4(*reinterpret_cast<const coherent(device) device bfloat4*>(scratch.xn + x_off1));
                  const float4 v1 = sums[0][0].hi;
                  *reinterpret_cast<threadgroup float4*>(s_tgm + (cell.x + 8u) * 32u + c_col) =
                      float4(sigmoid(v1.x) * x1.x, sigmoid(v1.y) * x1.y, sigmoid(v1.z) * x1.z, sigmoid(v1.w) * x1.w);
                }
              }
            }
          } else {
            if (tc <= 2u) {
              gr_project_rows_simd<2, INT8, CachePolicy::BypassL1L2>(
                  scratch.hidden,
                  weights.up_weights,
                  weights.up_scales,
                  t_base,
                  tc,
                  row0,
                  16u,
                  stream_dim,
                  low_rank_dim,
                  0u,
                  up_k_groups,
                  lane,
                  s_tgm + row_half * 16u,
                  32u
              );
            } else if constexpr (HALF_M) {
              gr_project_simd8<1, INT8, CachePolicy::BypassL1>(
                  scratch.hidden,
                  weights.up_weights,
                  weights.up_scales,
                  t_base,
                  tc,
                  row0,
                  stream_dim,
                  low_rank_dim,
                  0u,
                  up_k_groups,
                  lane,
                  s_tgm,
                  32u,
                  row_half * 16u
              );
            } else {
              gr_project_simd8<2, INT8, CachePolicy::BypassL1>(
                  scratch.hidden,
                  weights.up_weights,
                  weights.up_scales,
                  t_base,
                  tc,
                  row0,
                  stream_dim,
                  low_rank_dim,
                  0u,
                  up_k_groups,
                  lane,
                  s_tgm,
                  32u,
                  row_half * 16u
              );
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if constexpr (INT8 || !USE_NAX) {
          if (s < stream_count) {
            for (uint lt = row_half * 4u + sub_tok; lt < tc; lt += 8u) {
              const float4 v = *reinterpret_cast<const threadgroup float4*>(s_tgm + lt * 32u + c4);
              *reinterpret_cast<threadgroup float4*>(s_tgm + lt * 32u + c4) = gr_up_stream_vec4<
                  INT8>(v, weights.up_output_signs, scratch.xn, t_base + lt, s, ch_blk, model_dim, stream_count, lane);
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const uint active = min(4u, stream_count - s_base);
        const uint lt = sg * 4u + sub_tok;
        if (lt < tc) {
          float4 sum = float4(0.0f);
          for (uint a = 0; a < active; ++a)
            sum += *reinterpret_cast<const threadgroup float4*>(tgm + (a * 16u + lt) * 32u + c4);
          acc_sum += sum;
        }
        if (s_base + 4u < stream_count)
          threadgroup_barrier(mem_flags::mem_threadgroup);
      }

      const uint lt = sg * 4u + sub_tok;
      if (lt < tc) {
        gr_store_output_vec4(
            acc_sum,
            inv_streams,
            has_output_rht,
            weights.output_rht_signs,
            output,
            t_base + lt,
            ch_blk,
            model_dim,
            lane
        );
      }
      if (t_base + 16u < batch_dim || ch_blk + workers < up_blocks)
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}
