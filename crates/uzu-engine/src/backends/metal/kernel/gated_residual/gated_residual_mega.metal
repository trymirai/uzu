#include <metal_stdlib>
#include "../common/cache_control.h"
#include "../common/defines.h"
#include "../common/dsl.h"
#include "../common/mega.h"
#include "../common/nax.h"
#include "../common/sigmoid.h"
#include "../generated/gated_residual.h"
#include "../hadamard_transform/hadamard_transform.h"

using namespace metal;
using uzu::gated_residual::GatedResidualMatmul;

#define MHC_NORM_SIMDGROUPS 4
#define MHC_DOWN_SIMDGROUPS 4
#define MHC_UP_SIMDGROUPS 8
#define MHC_MEGA_SIMDGROUPS 8

METAL_FUNC ushort2 mhc_lane_cell(uint lane) {
  return ushort2((lane & 16u) / 4u + (lane / 2u) % 4u, (lane & 8u) / 4u + (lane & 1u));
}

// Load-time weight tiling into contiguous [N/16, K/16, 32 lanes, uint4] BF16 NAX layout.
KERNEL(GatedResidualPrepareWeights)(
    const device bfloat* src,
    device bfloat* dst,
    constant uint& in_dim,
    constant uint& out_dim,
    uint n_tile GROUPS(out_dim / 16u),
    uint k_tile GROUPS(in_dim / 16u),
    uint lane THREADS(METAL_SIMD_SIZE)
) {
  ushort2 cell = mhc_lane_cell(lane);
  uint row0 = n_tile * 16u + cell.x;
  uint row1 = row0 + 8u;
  uint k_tiles = in_dim / 16u;
  auto src_u2 = reinterpret_cast<const device uint2*>(src);
  auto dst_u4 = reinterpret_cast<device uint4*>(dst);
  uint stride_u2 = in_dim / 4u;
  uint col_u2 = k_tile * 4u + cell.y;
  uint2 lo = src_u2[size_t(row0) * stride_u2 + col_u2];
  uint2 hi = src_u2[size_t(row1) * stride_u2 + col_u2];
  dst_u4[(size_t(n_tile) * k_tiles + k_tile) * 32u + lane] = uint4(lo.x, lo.y, hi.x, hi.y);
}

// Shared per-stream RMSNorm helper (1-pass register path for model_dim <= 2 * STEP).
template <uint NUM_SGS, typename StoreBf4>
METAL_FUNC void mhc_rms_norm_stream(
    const device bfloat* src,
    const device float* norm_scales,
    StoreBf4 store_bf4,
    threadgroup float* tgm,
    uint model_dim,
    float epsilon,
    float scale_offset,
    uint lane,
    uint sg
) {
  constexpr uint STEP = NUM_SGS * METAL_SIMD_SIZE * 4u;
  uint tid = sg * METAL_SIMD_SIZE + lane;

  if (model_dim <= 2u * STEP) {
    uint c0 = tid * 4u;
    uint c1 = c0 + STEP;
    float4 x0 = c0 < model_dim ? float4(load_vec4(src + c0)) : float4(0.0f);
    float4 x1 = c1 < model_dim ? float4(load_vec4(src + c1)) : float4(0.0f);
    float sum_sq = simd_sum(dot(x0, x0) + dot(x1, x1));
    if (lane == 0)
      tgm[sg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_sq = 0.0f;
    UZU_UNROLL(full)
    for (uint i = 0; i < NUM_SGS; ++i)
      total_sq += tgm[i];
    float rms_inv = rsqrt(total_sq / float(model_dim) + epsilon);
    if (c0 < model_dim) {
      bfloat4 bf0 = bfloat4(x0 * rms_inv * (load_vec4(norm_scales + c0) + scale_offset));
      store_bf4(c0, bf0);
    }
    if (c1 < model_dim) {
      bfloat4 bf1 = bfloat4(x1 * rms_inv * (load_vec4(norm_scales + c1) + scale_offset));
      store_bf4(c1, bf1);
    }
    return;
  }

  float sum_sq = 0.0f;
  for (uint base = 0; base < model_dim; base += STEP) {
    uint c = base + tid * 4u;
    if (c < model_dim) {
      float4 x = float4(load_vec4(src + c));
      sum_sq += dot(x, x);
    }
  }
  sum_sq = simd_sum(sum_sq);
  if (lane == 0)
    tgm[sg] = sum_sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total_sq = 0.0f;
  UZU_UNROLL(full)
  for (uint i = 0; i < NUM_SGS; ++i)
    total_sq += tgm[i];
  float rms_inv = rsqrt(total_sq / float(model_dim) + epsilon);
  for (uint base = 0; base < model_dim; base += STEP) {
    uint c = base + tid * 4u;
    if (c < model_dim) {
      bfloat4 bf = bfloat4(float4(load_vec4(src + c)) * rms_inv * (load_vec4(norm_scales + c) + scale_offset));
      store_bf4(c, bf);
    }
  }
}

// Shared UpMix gated stream-mix + optional H32 input rotation epilogue.
template <typename NormPtr>
METAL_FUNC void mhc_mix_epilogue(
    const threadgroup float* tgm_logits,
    NormPtr norm_buf,
    const device int* mix_rht_signs,
    device bfloat* mixed_output,
    uint model_dim,
    uint stream_count,
    bool has_mix_rht,
    uint c0,
    uint t0,
    uint panel_m,
    uint lane,
    uint sg,
    uint num_sgs
) {
  const float inv_streams = 1.0f / float(stream_count);
  for (uint ti = sg; ti < panel_m; ti += num_sgs) {
    uint t = t0 + ti;
    float total = 0.0f;
    if (stream_count == 4u) {
      // Issue all 4 stream norm loads in parallel before sigmoid_gate.
      size_t base_norm = size_t(t * 4u) * model_dim + c0 + lane;
      bfloat n0 = norm_buf[base_norm + 0u * model_dim];
      bfloat n1 = norm_buf[base_norm + 1u * model_dim];
      bfloat n2 = norm_buf[base_norm + 2u * model_dim];
      bfloat n3 = norm_buf[base_norm + 3u * model_dim];
      float l0 = tgm_logits[ti * 128u + 0u * 32u + lane];
      float l1 = tgm_logits[ti * 128u + 1u * 32u + lane];
      float l2 = tgm_logits[ti * 128u + 2u * 32u + lane];
      float l3 = tgm_logits[ti * 128u + 3u * 32u + lane];
      total = sigmoid_gate(float(n0), float(bfloat(l0))) + sigmoid_gate(float(n1), float(bfloat(l1))) +
              sigmoid_gate(float(n2), float(bfloat(l2))) + sigmoid_gate(float(n3), float(bfloat(l3)));
    } else {
      for (uint s = 0; s < stream_count; ++s) {
        float logit = tgm_logits[ti * 128u + s * 32u + lane];
        float norm_v = float(norm_buf[size_t(t * stream_count + s) * model_dim + c0 + lane]);
        total += sigmoid_gate(norm_v, float(bfloat(logit)));
      }
    }
    float mixed = total * inv_streams;
    if (has_mix_rht) {
      mixed *= float(mix_rht_signs[c0 + lane]);
      hadamard::simdgroup_transform<1, 32>(ushort(lane), &mixed);
    }
    mixed_output[size_t(t) * model_dim + c0 + lane] = bfloat(mixed);
  }
}

// Generic 16-row BF16 projection supporting any B-tile loader (pre-tiled [N/16, K/16, 32, uint4] or unpadded
// injection). When `PREFETCH_8 == true`, caller pre-loaded the first 8 tiles into `b_pre[0..7]`; for `k_count == 16`,
// software- pipelines tiles 8..11 and 12..15 directly behind the NAX fgemm bursts with zero extra registers.
template <
    GatedResidualMatmul MATMUL,
    uint P = 1,
    bool ALLOW_PREFETCH = false,
    typename InputU2Ptr,
    typename LoadB,
    typename EmitTile,
    typename EmitScalar>
METAL_FUNC void mhc_project_16(
    InputU2Ptr input_u2,
    LoadB load_b,
    uint in_u2_stride,
    uint col_tile_offset,
    uint k_count,
    uint t0,
    uint total_rows,
    uint lane,
    bool use_pre,
    thread const BF16x8* b_pre,
    EmitTile emit_tile,
    EmitScalar emit_scalar
) {
  ushort2 cell = mhc_lane_cell(lane);
  auto load_a = [&](uint row, uint kt) -> BF16x4 {
    return as_type<BF16x4>(input_u2[size_t(row) * in_u2_stride + (col_tile_offset + kt) * 4u + cell.y]);
  };

  if constexpr (MATMUL == GatedResidualMatmul::Simd) {
    uint panel_m = min(4u, total_rows - t0);
    float2 acc[4] = {};
    auto dot_tile = [&](uint kt, BF16x8 bv) {
      float4 b0 = float4(bv.lo), b1 = float4(bv.hi);
      for (uint ti = 0; ti < panel_m; ++ti) {
        float4 a = float4(load_a(t0 + ti, kt));
        acc[ti][0] += dot(a, b0);
        acc[ti][1] += dot(a, b1);
      }
    };
    uint k = 0u;
    if constexpr (ALLOW_PREFETCH) {
      if (use_pre && k_count >= 8u) {
        UZU_UNROLL(full)
        for (uint s = 0; s < 8; ++s)
          dot_tile(s, b_pre[s]);
        k = 8u;
      }
    }
    for (; k + 4u <= k_count; k += 4u) {
      BF16x8 b[4];
      UZU_UNROLL(full)
      for (uint s = 0; s < 4; ++s)
        b[s] = load_b(k + s);
      UZU_UNROLL(full)
      for (uint s = 0; s < 4; ++s)
        dot_tile(k + s, b[s]);
    }
    for (; k < k_count; ++k)
      dot_tile(k, load_b(k));

    for (uint ti = 0; ti < panel_m; ++ti) {
      float2 v = acc[ti];
      v += simd_shuffle_xor(v, 1u);
      v += simd_shuffle_xor(v, 8u);
      if (cell.y == 0) {
        emit_scalar(ti, cell.x, v[0]);
        emit_scalar(ti, cell.x + 8u, v[1]);
      }
    }
    return;
  }

  constexpr bool NARROW = (MATMUL == GatedResidualMatmul::Mxu8x16x16);
  constexpr uint STEP_M = NARROW ? 8u : 16u;
  uint tok0[P], tok1[P];
  UZU_UNROLL(full)
  for (uint p = 0; p < P; ++p) {
    uint base_t = t0 + p * STEP_M;
    uint max_t = total_rows - 1u;
    tok0[p] = min(base_t + uint(cell.x), max_t);
    tok1[p] = NARROW ? tok0[p] : min(base_t + uint(cell.x) + 8u, max_t);
  }

  F32x8 acc16[P] = {};
  F32x4 acc8[P] = {};

  auto fgemm_tile = [&](uint p, uint kt, BF16x8 b) {
    BF16x4 a0 = load_a(tok0[p], kt);
    if constexpr (NARROW) {
      acc8[p] = fgemm8x16x16(a0, b, acc8[p]);
    } else {
      BF16x4 a1 = load_a(tok1[p], kt);
      acc16[p] = fgemm16x16x16(BF16x8(a0, a1), b, acc16[p]);
    }
  };

  uint k = 0u;
  if constexpr (ALLOW_PREFETCH) {
    if (use_pre && k_count == 16u) {
      // Exact 16-tile (8 KiB/SG) software-pipelined path:
      // Fire 8..11 behind 0..7, then fire 12..15 behind 8..11 (reuses dead b_pre registers!).
      BF16x8 b8_11[4];
      UZU_UNROLL(full)
      for (uint s = 0; s < 4; ++s)
        b8_11[s] = load_b(8u + s);
      UZU_UNROLL(full)
      for (uint p = 0; p < P; ++p) {
        UZU_UNROLL(full)
        for (uint s = 0; s < 8; ++s)
          fgemm_tile(p, s, b_pre[s]);
      }
      BF16x8 b12_15[4];
      UZU_UNROLL(full)
      for (uint s = 0; s < 4; ++s)
        b12_15[s] = load_b(12u + s);
      UZU_UNROLL(full)
      for (uint p = 0; p < P; ++p) {
        UZU_UNROLL(full)
        for (uint s = 0; s < 4; ++s)
          fgemm_tile(p, 8u + s, b8_11[s]);
      }
      UZU_UNROLL(full)
      for (uint p = 0; p < P; ++p) {
        UZU_UNROLL(full)
        for (uint s = 0; s < 4; ++s)
          fgemm_tile(p, 12u + s, b12_15[s]);
      }
      k = 16u;
    } else if (use_pre && k_count >= 8u) {
      UZU_UNROLL(full)
      for (uint p = 0; p < P; ++p) {
        UZU_UNROLL(full)
        for (uint s = 0; s < 8; ++s)
          fgemm_tile(p, s, b_pre[s]);
      }
      k = 8u;
    }
  }

  for (; k + 4u <= k_count; k += 4u) {
    BF16x8 b[4];
    UZU_UNROLL(full)
    for (uint s = 0; s < 4; ++s)
      b[s] = load_b(k + s);
    UZU_UNROLL(full)
    for (uint p = 0; p < P; ++p) {
      BF16x4 a0[4], a1[4];
      UZU_UNROLL(full)
      for (uint s = 0; s < 4; ++s) {
        a0[s] = load_a(tok0[p], k + s);
        if constexpr (!NARROW)
          a1[s] = load_a(tok1[p], k + s);
      }
      UZU_UNROLL(full)
      for (uint s = 0; s < 4; ++s) {
        if constexpr (NARROW)
          acc8[p] = fgemm8x16x16(a0[s], b[s], acc8[p]);
        else
          acc16[p] = fgemm16x16x16(BF16x8(a0[s], a1[s]), b[s], acc16[p]);
      }
    }
  }
  for (; k < k_count; ++k) {
    BF16x8 b = load_b(k);
    UZU_UNROLL(full)
    for (uint p = 0; p < P; ++p)
      fgemm_tile(p, k, b);
  }

  UZU_UNROLL(full)
  for (uint p = 0; p < P; ++p) {
    uint ti0 = p * STEP_M + cell.x;
    if (t0 + ti0 < total_rows) {
      if constexpr (NARROW)
        emit_tile(ti0, cell.y * 4u, acc8[p]);
      else
        emit_tile(ti0, cell.y * 4u, acc16[p].lo);
    }
    if constexpr (!NARROW) {
      uint ti1 = p * STEP_M + cell.x + 8u;
      if (t0 + ti1 < total_rows)
        emit_tile(ti1, cell.y * 4u, acc16[p].hi);
    }
  }
}

METAL_FUNC void mhc_zero_prev_slot(
    device atomic_float* prev_down_accum,
    device atomic_float* prev_inj_accum,
    device atomic_uint* prev_sync,
    uint down_slot_stride,
    uint inj_slot_stride,
    bool has_injection,
    uint group_idx,
    uint group_count,
    uint tid,
    uint sg,
    uint lane
) {
  auto prev_down_f4 = reinterpret_cast<coherent(device) device float4*>(prev_down_accum);
  uint n_f4 = down_slot_stride / 4u;
  uint flat_tid = group_idx * (MHC_MEGA_SIMDGROUPS * METAL_SIMD_SIZE) + tid;
  uint flat_stride = group_count * (MHC_MEGA_SIMDGROUPS * METAL_SIMD_SIZE);
  for (uint i = flat_tid; i < n_f4; i += flat_stride)
    prev_down_f4[i] = float4(0.0f);
  if (group_idx == 0u) {
    if (has_injection) {
      auto prev_inj_f = reinterpret_cast<coherent(device) device float*>(prev_inj_accum);
      for (uint i = tid; i < inj_slot_stride; i += MHC_MEGA_SIMDGROUPS * METAL_SIMD_SIZE)
        prev_inj_f[i] = 0.0f;
    }
    if (sg == 0 && lane == 0) {
      atomic_store_explicit(prev_sync + 0u, 0u, memory_order_relaxed);
      atomic_store_explicit(prev_sync + 16u, 0u, memory_order_relaxed);
      atomic_store_explicit(prev_sync + 32u, 0u, memory_order_relaxed);
      atomic_store_explicit(prev_sync + 48u, 0u, memory_order_relaxed);
      atomic_store_explicit(prev_sync + 80u, 0u, memory_order_relaxed);
    }
  }
}

// 1-dispatch, 1-grid-barrier persistent BF16 megakernel for decode / specdec (row_count <= M_TILE, R <= 256).
// Host guarantees: k_splits % stream_count == 0, down_tgs = down_strips * k_splits,
// inj_tgs = has_injection ? ceil(k_splits / 8) : 0, workers = down_tgs + inj_tgs <= 2 * gpu_core_count,
// and k_tiles / k_splits >= 8.
template <GatedResidualMatmul MATMUL>
VARIANTS(MATMUL, GatedResidualMatmul::Simd, GatedResidualMatmul::Mxu16x16x16, GatedResidualMatmul::Mxu8x16x16)
KERNEL(GatedResidualMega)(
    const device bfloat* stream,
    const constant uzu::gated_residual::GatedResidualReadWeights& weights,
    coherent(device) device bfloat* norm_buf,
    device atomic_float* down_accum_slots,
    device atomic_float* inj_accum_slots OPTIONAL(has_injection),
    device bfloat* mixed_output,
    device bfloat* injection_output OPTIONAL(has_injection),
    device atomic_uint* sync_slots,
    constant uint& row_offset,
    constant uint& row_count,
    constant uint& k_splits,
    constant uint& workers,
    constant uint& slot,
    const uint model_dim SPECIALIZE,
    const uint stream_count SPECIALIZE,
    const uint low_rank_dim SPECIALIZE,
    const bool has_injection SPECIALIZE,
    const bool has_mix_rht SPECIALIZE,
    const float epsilon SPECIALIZE,
    const float scale_offset SPECIALIZE,
    threadgroup float* tgm THREADGROUP(4096u),
    uint tg GROUPS(workers),
    uint lane THREADS(METAL_SIMD_SIZE),
    uint sg THREADS(MHC_MEGA_SIMDGROUPS)
) {
  const uint prev_slot = slot ^ 1u;
  const uint down_slot_stride = 16u * low_rank_dim;
  const uint inj_slot_stride = 16u * stream_count;
  const uint sync_slot_stride = 96u;

  device atomic_float* down_accum = down_accum_slots + size_t(slot) * down_slot_stride;
  device atomic_float* prev_down_accum = down_accum_slots + size_t(prev_slot) * down_slot_stride;
  device atomic_float* inj_accum = has_injection ? (inj_accum_slots + size_t(slot) * inj_slot_stride) : nullptr;
  device atomic_float* prev_inj_accum =
      has_injection ? (inj_accum_slots + size_t(prev_slot) * inj_slot_stride) : nullptr;
  device atomic_uint* sync = sync_slots + size_t(slot) * sync_slot_stride;
  device atomic_uint* prev_sync = sync_slots + size_t(prev_slot) * sync_slot_stride;

  const uint tid = sg * METAL_SIMD_SIZE + lane;
  const uint stream_dim = stream_count * model_dim;
  const uint k_tiles = stream_dim / 16u;
  const uint down_row_tiles = low_rank_dim / 16u;
  const uint down_strips = (down_row_tiles + 7u) / 8u;
  const uint down_tgs = down_strips * k_splits;
  const uint inj_tgs = has_injection ? ((k_splits + 7u) / 8u) : 0u;
  const uint ch_blocks = model_dim / 32u;

  const auto in_u2 = reinterpret_cast<const coherent(device) device uint2*>(norm_buf);
  const auto down_w_u4 = reinterpret_cast<const device uint4*>(weights.down_weights);
  const auto up_w_u4 = reinterpret_cast<const device uint4*>(weights.up_weights);
  const uint in_u2_stride = stream_dim / 4u;

  // Async helper TGs (tg >= down_tgs): zero prev_slot + compute unpadded injection completely off critical path!
  if (has_injection && tg >= down_tgs) {
    uint helper_idx = tg - down_tgs;
    mhc_zero_prev_slot(
        prev_down_accum,
        prev_inj_accum,
        prev_sync,
        down_slot_stride,
        inj_slot_stride,
        true,
        helper_idx,
        inj_tgs,
        tid,
        sg,
        lane
    );

    if (inj_tgs == stream_count) {
      grid_wait(sync + helper_idx * 16u, row_count, sg, lane);
    } else {
      for (uint s = 0; s < stream_count; ++s)
        grid_wait(sync + s * 16u, row_count, sg, lane);
    }

    uint inj_part = helper_idx * MHC_MEGA_SIMDGROUPS + sg;
    if (inj_part < k_splits) {
      uint kt_begin = (inj_part * k_tiles) / k_splits;
      uint kt_end = ((inj_part + 1u) * k_tiles) / k_splits;
      ushort2 cell = mhc_lane_cell(lane);
      const auto inj_u2 = reinterpret_cast<const device uint2*>(weights.injection_weights);
      bool valid_row = cell.x < stream_count;
      auto load_inj_b = [&](uint kt) -> BF16x8 {
        BF16x4 lo = valid_row ? as_type<BF16x4>(load_cache_control<CachePolicy::BypassL1L2>(
                                    inj_u2 + size_t(cell.x) * in_u2_stride + (kt_begin + kt) * 4u + cell.y
                                ))
                              : BF16x4(0.0bf);
        return BF16x8(lo, BF16x4(0.0bf));
      };
      auto emit_tile = [&](uint ti, uint col, float4 v) {
        if (col == 0u) {
          for (uint j = 0; j < stream_count; ++j)
            atomic_fetch_add_explicit(inj_accum + size_t(ti) * stream_count + j, v[j], memory_order_relaxed);
        }
      };
      auto emit_scalar = [&](uint ti, uint col, float v) {
        if (col < stream_count)
          atomic_fetch_add_explicit(inj_accum + size_t(ti) * stream_count + col, v, memory_order_relaxed);
      };
      mhc_project_16<MATMUL, 1, false>(
          in_u2,
          load_inj_b,
          in_u2_stride,
          kt_begin,
          kt_end - kt_begin,
          0u,
          row_count,
          lane,
          false,
          nullptr,
          emit_tile,
          emit_scalar
      );
    }

    threadgroup_barrier(mem_flags::mem_device);
    if (sg == 0 && last_producer(sync + 80u, inj_tgs, lane)) {
      const auto inj_res = reinterpret_cast<const coherent(device) device float*>(inj_accum);
      uint inj_words = row_count * stream_count;
      for (uint idx = lane; idx < inj_words; idx += 32u)
        injection_output[idx] = bfloat(inj_res[idx]);
    }
    return;
  }

  // Main TGs (tg = 0 .. down_tgs - 1): Stage 1 (per-stream Norm + 8-tile down_weights prefetch).
  if (!has_injection && tg == 0u) {
    mhc_zero_prev_slot(prev_down_accum, nullptr, prev_sync, down_slot_stride, 0u, false, 0u, 1u, tid, sg, lane);
  }

  const uint cluster_tgs = down_tgs / stream_count;
  const uint my_s = tg / cluster_tgs;
  const uint local_tg = tg % cluster_tgs;
  const uint strip = tg % down_strips;
  const uint part = tg / down_strips;
  const uint rt = strip * 8u + sg;
  const uint kt_begin = (part * k_tiles) / k_splits;
  const uint kt_end = ((part + 1u) * k_tiles) / k_splits;
  const uint n_tiles = kt_end - kt_begin;

  for (uint t = local_tg; t < row_count; t += cluster_tgs) {
    coherent(device) device bfloat* dst = norm_buf + size_t(t * stream_count + my_s) * model_dim;
    auto store_bf4 = [&](uint c, bfloat4 v) { *reinterpret_cast<coherent(device) device bfloat4*>(dst + c) = v; };
    mhc_rms_norm_stream<MHC_MEGA_SIMDGROUPS>(
        stream + size_t((row_offset + t) * stream_count + my_s) * model_dim,
        weights.norm_scales + size_t(my_s) * model_dim,
        store_bf4,
        tgm,
        model_dim,
        epsilon,
        scale_offset,
        lane,
        sg
    );
    threadgroup_barrier(mem_flags::mem_device);
    if (sg == 0 && lane == 0)
      grid_publish(sync + my_s * 16u);
  }

  // Shared 8-tile (4 KiB/SG) prefetch register array reused for BOTH Down and UpMix!
  BF16x8 pre[8];
  const device uint4* down_w_base = down_w_u4 + (size_t(rt) * k_tiles + kt_begin) * 32u;
  if (rt < down_row_tiles) {
    UZU_UNROLL(full)
    for (uint s = 0; s < 8; ++s)
      pre[s] = as_type<BF16x8>(load_cache_control<CachePolicy::BypassL1L2>(down_w_base + s * 32u + lane));
  }
  grid_wait(sync + my_s * 16u, row_count, sg, lane);

  // Stage 2: Down projection (TGM-staged norm_buf + 8-tile prefetched down_weights -> atomic_float down_accum).
  const uint max_chunk_tiles = max(1u, 8192u / (row_count * 16u));
  auto tgm_u2 = reinterpret_cast<threadgroup uint2*>(tgm);

  F32x8 acc16 = {};
  F32x4 acc8 = {};
  float2 acc_simd[4] = {};
  ushort2 cell = mhc_lane_cell(lane);

  for (uint kt_off = 0; kt_off < n_tiles; kt_off += max_chunk_tiles) {
    uint chunk_t = min(max_chunk_tiles, n_tiles - kt_off);
    uint chunk_u2 = chunk_t * 4u;
    uint total_u2 = row_count * chunk_u2;
    uint base_col_u2 = (kt_begin + kt_off) * 4u;

    for (uint idx = tid; idx < total_u2; idx += MHC_MEGA_SIMDGROUPS * METAL_SIMD_SIZE) {
      uint r = idx / chunk_u2;
      uint c = idx % chunk_u2;
      tgm_u2[idx] = in_u2[size_t(r) * in_u2_stride + base_col_u2 + c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (rt < down_row_tiles) {
      const device uint4* w_ptr = down_w_base + size_t(kt_off) * 32u;
      auto load_down_b = [&](uint kt) -> BF16x8 {
        return as_type<BF16x8>(load_cache_control<CachePolicy::BypassL1L2>(w_ptr + kt * 32u + lane));
      };
      auto emit_tile = [&](uint ti, uint col, float4 v) {
        if constexpr (MATMUL == GatedResidualMatmul::Mxu8x16x16) {
          acc8 += v;
        } else {
          if (ti < 8u)
            acc16.lo += v;
          else
            acc16.hi += v;
        }
      };
      auto emit_scalar = [&](uint ti, uint col, float v) {
        if (col < 8u)
          acc_simd[ti][0] += v;
        else
          acc_simd[ti][1] += v;
      };
      mhc_project_16<MATMUL, 1, true>(
          tgm_u2,
          load_down_b,
          chunk_u2,
          0u,
          chunk_t,
          0u,
          row_count,
          lane,
          kt_off == 0u,
          pre,
          emit_tile,
          emit_scalar
      );
    }
    if (kt_off + max_chunk_tiles < n_tiles)
      threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (rt < down_row_tiles) {
    uint n0 = rt * 16u;
    if constexpr (MATMUL == GatedResidualMatmul::Simd) {
      if (cell.y == 0) {
        for (uint ti = 0; ti < row_count; ++ti) {
          atomic_fetch_add_explicit(
              down_accum + size_t(ti) * low_rank_dim + n0 + cell.x,
              acc_simd[ti][0],
              memory_order_relaxed
          );
          atomic_fetch_add_explicit(
              down_accum + size_t(ti) * low_rank_dim + n0 + cell.x + 8u,
              acc_simd[ti][1],
              memory_order_relaxed
          );
        }
      }
    } else if constexpr (MATMUL == GatedResidualMatmul::Mxu8x16x16) {
      if (cell.x < row_count) {
        device atomic_float* dst = down_accum + size_t(cell.x) * low_rank_dim + n0 + cell.y * 4u;
        UZU_UNROLL(full)
        for (uint j = 0; j < 4; ++j)
          atomic_fetch_add_explicit(dst + j, acc8[j], memory_order_relaxed);
      }
    } else {
      if (cell.x < row_count) {
        device atomic_float* dst = down_accum + size_t(cell.x) * low_rank_dim + n0 + cell.y * 4u;
        UZU_UNROLL(full)
        for (uint j = 0; j < 4; ++j)
          atomic_fetch_add_explicit(dst + j, acc16.lo[j], memory_order_relaxed);
      }
      if (cell.x + 8u < row_count) {
        device atomic_float* dst = down_accum + size_t(cell.x + 8u) * low_rank_dim + n0 + cell.y * 4u;
        UZU_UNROLL(full)
        for (uint j = 0; j < 4; ++j)
          atomic_fetch_add_explicit(dst + j, acc16.hi[j], memory_order_relaxed);
      }
    }
  }

  // Prefetch first 8 tiles (4 KiB/SG = 2.1 MB = half of up_weights!) across the single Down -> UpMix grid_barrier!
  const uint up_k_tiles = low_rank_dim / 16u;
  const uint my_stream = sg / 2u;
  const uint my_half = sg & 1u;
  const bool can_pre_up = (tg < ch_blocks) && (my_stream < stream_count) && (up_k_tiles >= 8u);
  if (can_pre_up) {
    uint first_up_rt = (my_stream * model_dim + tg * 32u) / 16u + my_half;
    const device uint4* first_up_w = up_w_u4 + size_t(first_up_rt) * up_k_tiles * 32u;
    UZU_UNROLL(full)
    for (uint s = 0; s < 8; ++s)
      pre[s] = as_type<BF16x8>(load_cache_control<CachePolicy::BypassL1L2>(first_up_w + s * 32u + lane));
  }

  grid_barrier(sync + 64u, down_tgs, sg, lane);

  if (tg >= ch_blocks)
    return;

  // Stage 4: Vectorized float4 LowRankActivation from down_accum -> tgm_lr, then UpMix in TGM.
  const auto down_res_f4 = reinterpret_cast<const coherent(device) device float4*>(down_accum);
  const uint up_u2_stride = low_rank_dim / 4u;
  const uint lr_f4 = (row_count * low_rank_dim) / 4u;
  auto tgm_lr_bf4 = reinterpret_cast<threadgroup bfloat4*>(tgm);
  auto tgm_lr_u2 = reinterpret_cast<threadgroup uint2*>(tgm);
  threadgroup float* tgm_logits = tgm + 2048u;
  const float inv_streams = 1.0f / float(stream_count);

  for (uint idx = tid; idx < lr_f4; idx += MHC_MEGA_SIMDGROUPS * METAL_SIMD_SIZE) {
    float4 v = float4(bfloat4(down_res_f4[idx])) * inv_streams;
    tgm_lr_bf4[idx] = bfloat4(
        bfloat(sigmoid_gate(v[0], v[0])),
        bfloat(sigmoid_gate(v[1], v[1])),
        bfloat(sigmoid_gate(v[2], v[2])),
        bfloat(sigmoid_gate(v[3], v[3]))
    );
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint up_workers = min(down_tgs, ch_blocks);
  for (uint cb = tg; cb < ch_blocks; cb += up_workers) {
    uint c0 = cb * 32u;
    if (my_stream < stream_count) {
      uint my_rt = (my_stream * model_dim + c0) / 16u + my_half;
      const device uint4* w_ptr = up_w_u4 + size_t(my_rt) * up_k_tiles * 32u;
      auto load_up_b = [&](uint kt) -> BF16x8 {
        return as_type<BF16x8>(load_cache_control<CachePolicy::BypassL1L2>(w_ptr + kt * 32u + lane));
      };
      auto emit_tile = [&](uint ti, uint col, float4 v) {
        *reinterpret_cast<threadgroup float4*>(tgm_logits + ti * 128u + sg * 16u + col) = v;
      };
      auto emit_scalar = [&](uint ti, uint col, float v) { tgm_logits[ti * 128u + sg * 16u + col] = v; };
      mhc_project_16<MATMUL, 1, true>(
          tgm_lr_u2,
          load_up_b,
          up_u2_stride,
          0u,
          up_k_tiles,
          0u,
          row_count,
          lane,
          cb == tg && can_pre_up,
          pre,
          emit_tile,
          emit_scalar
      );
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    mhc_mix_epilogue(
        tgm_logits,
        norm_buf,
        weights.mix_rht_signs,
        mixed_output,
        model_dim,
        stream_count,
        has_mix_rht,
        c0,
        0u,
        row_count,
        lane,
        sg,
        MHC_MEGA_SIMDGROUPS
    );
    if (cb + up_workers < ch_blocks)
      threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// ============================================================================
// Multi-stage prefill path (row_count > M_TILE or non-mega shapes): 2-panel NAX.
// ============================================================================

KERNEL(GatedResidualNorm)(
    const device bfloat* stream,
    const device float* norm_scales,
    device bfloat* norm_buf,
    constant uint& row_offset,
    constant uint& row_count,
    const uint model_dim SPECIALIZE,
    const uint stream_count SPECIALIZE,
    const float epsilon SPECIALIZE,
    const float scale_offset SPECIALIZE,
    threadgroup float shared_sum[MHC_NORM_SIMDGROUPS],
    uint rs GROUPS(row_count* stream_count),
    uint lane THREADS(METAL_SIMD_SIZE),
    uint sg THREADS(MHC_NORM_SIMDGROUPS)
) {
  uint t = rs / stream_count;
  uint s = rs % stream_count;
  device bfloat* dst = norm_buf + size_t(rs) * model_dim;
  auto store_bf4 = [&](uint c, bfloat4 v) { store_vec4(dst + c, v); };
  mhc_rms_norm_stream<MHC_NORM_SIMDGROUPS>(
      stream + size_t((row_offset + t) * stream_count + s) * model_dim,
      norm_scales + size_t(s) * model_dim,
      store_bf4,
      shared_sum,
      model_dim,
      epsilon,
      scale_offset,
      lane,
      sg
  );
}

template <GatedResidualMatmul MATMUL>
VARIANTS(MATMUL, GatedResidualMatmul::Simd, GatedResidualMatmul::Mxu16x16x16, GatedResidualMatmul::Mxu8x16x16)
KERNEL(GatedResidualDown)(
    const device bfloat* norm_buf,
    const constant uzu::gated_residual::GatedResidualReadWeights& weights,
    device float* down_partials,
    device float* inj_partials OPTIONAL(has_injection),
    constant uint& row_count,
    constant uint& k_splits,
    constant uint& total_tgs,
    const uint model_dim SPECIALIZE,
    const uint stream_count SPECIALIZE,
    const uint low_rank_dim SPECIALIZE,
    const bool has_injection SPECIALIZE,
    uint tg GROUPS(total_tgs),
    uint lane THREADS(METAL_SIMD_SIZE),
    uint sg THREADS(MHC_DOWN_SIMDGROUPS)
) {
  constexpr uint P = (MATMUL == GatedResidualMatmul::Mxu16x16x16) ? 2u : 1u;
  constexpr uint M_TILE =
      MATMUL == GatedResidualMatmul::Mxu16x16x16 ? 16u : (MATMUL == GatedResidualMatmul::Mxu8x16x16 ? 8u : 4u);
  constexpr uint STEP_M = P * M_TILE;

  const uint sg_id = tg * MHC_DOWN_SIMDGROUPS + sg;
  const uint stream_dim = stream_count * model_dim;
  const uint k_tiles = stream_dim / 16u;
  const uint down_row_tiles = low_rank_dim / 16u;
  const uint total_row_tiles = down_row_tiles + (has_injection ? 1u : 0u);
  const uint token_tiles = (row_count + STEP_M - 1u) / STEP_M;
  if (sg_id >= total_row_tiles * k_splits * token_tiles)
    return;

  uint rt = sg_id % total_row_tiles;
  uint rem = sg_id / total_row_tiles;
  uint part = rem % k_splits;
  uint tt = rem / k_splits;
  uint kt_begin = (part * k_tiles) / k_splits;
  uint kt_end = ((part + 1u) * k_tiles) / k_splits;
  uint t0 = tt * STEP_M;
  const auto norm_u2 = reinterpret_cast<const device uint2*>(norm_buf);
  const uint in_u2_stride = stream_dim / 4u;

  if (rt < down_row_tiles) {
    uint n0 = rt * 16u;
    const auto w_ptr =
        reinterpret_cast<const device uint4*>(weights.down_weights) + (size_t(rt) * k_tiles + kt_begin) * 32u;
    auto load_b = [&](uint kt) {
      return as_type<BF16x8>(load_cache_control<CachePolicy::Cached>(w_ptr + kt * 32u + lane));
    };
    auto emit_tile = [&](uint ti, uint col, float4 v) {
      *reinterpret_cast<device float4*>(down_partials + size_t(part * row_count + t0 + ti) * low_rank_dim + n0 + col) =
          v;
    };
    auto emit_scalar = [&](uint ti, uint col, float v) {
      down_partials[size_t(part * row_count + t0 + ti) * low_rank_dim + n0 + col] = v;
    };
    mhc_project_16<MATMUL, P, false>(
        norm_u2,
        load_b,
        in_u2_stride,
        kt_begin,
        kt_end - kt_begin,
        t0,
        row_count,
        lane,
        false,
        nullptr,
        emit_tile,
        emit_scalar
    );
  } else if (has_injection) {
    ushort2 cell = mhc_lane_cell(lane);
    const auto inj_u2 = reinterpret_cast<const device uint2*>(weights.injection_weights);
    bool valid_row = cell.x < stream_count;
    auto load_b = [&](uint kt) -> BF16x8 {
      BF16x4 lo = valid_row ? as_type<BF16x4>(load_cache_control<CachePolicy::Cached>(
                                  inj_u2 + size_t(cell.x) * in_u2_stride + (kt_begin + kt) * 4u + cell.y
                              ))
                            : BF16x4(0.0bf);
      return BF16x8(lo, BF16x4(0.0bf));
    };
    auto emit_tile = [&](uint ti, uint col, float4 v) {
      if (col == 0u) {
        device float* dst = inj_partials + size_t(part * row_count + t0 + ti) * stream_count;
        for (uint j = 0; j < stream_count; ++j)
          dst[j] = v[j];
      }
    };
    auto emit_scalar = [&](uint ti, uint col, float v) {
      if (col < stream_count)
        inj_partials[size_t(part * row_count + t0 + ti) * stream_count + col] = v;
    };
    mhc_project_16<MATMUL, P, false>(
        norm_u2,
        load_b,
        in_u2_stride,
        kt_begin,
        kt_end - kt_begin,
        t0,
        row_count,
        lane,
        false,
        nullptr,
        emit_tile,
        emit_scalar
    );
  }
}

KERNEL(GatedResidualLowRank)(
    const device float* down_partials,
    const device float* inj_partials OPTIONAL(has_injection),
    device bfloat* low_rank_buf,
    device bfloat* injection_output OPTIONAL(has_injection),
    constant uint& row_count,
    constant uint& k_splits,
    constant uint& total_tgs,
    const uint stream_count SPECIALIZE,
    const uint low_rank_dim SPECIALIZE,
    const bool has_injection SPECIALIZE,
    uint tg GROUPS(total_tgs),
    uint lane THREADS(METAL_SIMD_SIZE),
    uint sg THREADS(MHC_DOWN_SIMDGROUPS)
) {
  uint sg_id = tg * MHC_DOWN_SIMDGROUPS + sg;
  uint lr_blocks = low_rank_dim / 32u;
  uint total_lr_sgs = row_count * lr_blocks;
  if (sg_id < total_lr_sgs) {
    uint t = sg_id / lr_blocks;
    uint r0 = (sg_id % lr_blocks) * 32u;
    float v = 0.0f;
    for (uint p = 0; p < k_splits; ++p)
      v += down_partials[size_t(p * row_count + t) * low_rank_dim + r0 + lane];
    float x = float(bfloat(v)) / float(stream_count);
    low_rank_buf[size_t(t) * low_rank_dim + r0 + lane] = bfloat(sigmoid_gate(x, x));
  } else if (has_injection) {
    uint idx = (sg_id - total_lr_sgs) * 32u + lane;
    uint inj_words = row_count * stream_count;
    if (idx < inj_words) {
      float v = 0.0f;
      for (uint p = 0; p < k_splits; ++p)
        v += inj_partials[size_t(p) * inj_words + idx];
      injection_output[idx] = bfloat(v);
    }
  }
}

template <GatedResidualMatmul MATMUL>
VARIANTS(MATMUL, GatedResidualMatmul::Simd, GatedResidualMatmul::Mxu16x16x16, GatedResidualMatmul::Mxu8x16x16)
KERNEL(GatedResidualUpMix)(
    const device bfloat* norm_buf,
    const device bfloat* low_rank_buf,
    const constant uzu::gated_residual::GatedResidualReadWeights& weights,
    device bfloat* mixed_output,
    constant uint& row_count,
    constant uint& total_groups,
    const uint model_dim SPECIALIZE,
    const uint stream_count SPECIALIZE,
    const uint low_rank_dim SPECIALIZE,
    const bool has_mix_rht SPECIALIZE,
    threadgroup float* tgm THREADGROUP(MATMUL.tgm_floats() * 2),
    uint group GROUPS(total_groups),
    uint lane THREADS(METAL_SIMD_SIZE),
    uint sg THREADS(MHC_UP_SIMDGROUPS)
) {
  constexpr uint M_TILE =
      MATMUL == GatedResidualMatmul::Mxu16x16x16 ? 16u : (MATMUL == GatedResidualMatmul::Mxu8x16x16 ? 8u : 4u);

  const uint ch_blocks = model_dim / 32u;
  const uint up_k_tiles = low_rank_dim / 16u;
  const uint up_u2_stride = low_rank_dim / 4u;

  uint cb = group % ch_blocks;
  uint tt = group / ch_blocks;
  uint c0 = cb * 32u;
  uint t0 = tt * M_TILE;
  uint panel_m = min(M_TILE, row_count - t0);

  uint my_stream = sg / 2u;
  uint my_half = sg & 1u;
  if (my_stream < stream_count) {
    uint my_rt = (my_stream * model_dim + c0) / 16u + my_half;
    const auto lr_u2 = reinterpret_cast<const device uint2*>(low_rank_buf);
    const auto w_ptr = reinterpret_cast<const device uint4*>(weights.up_weights) + size_t(my_rt) * up_k_tiles * 32u;
    auto load_b = [&](uint kt) {
      return as_type<BF16x8>(load_cache_control<CachePolicy::Cached>(w_ptr + kt * 32u + lane));
    };
    auto emit_tile = [&](uint ti, uint col, float4 v) {
      *reinterpret_cast<threadgroup float4*>(tgm + ti * 128u + sg * 16u + col) = v;
    };
    auto emit_scalar = [&](uint ti, uint col, float v) { tgm[ti * 128u + sg * 16u + col] = v; };
    mhc_project_16<MATMUL, 1, false>(
        lr_u2,
        load_b,
        up_u2_stride,
        0u,
        up_k_tiles,
        t0,
        row_count,
        lane,
        false,
        nullptr,
        emit_tile,
        emit_scalar
    );
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  mhc_mix_epilogue(
      tgm,
      norm_buf,
      weights.mix_rht_signs,
      mixed_output,
      model_dim,
      stream_count,
      has_mix_rht,
      c0,
      t0,
      panel_m,
      lane,
      sg,
      MHC_UP_SIMDGROUPS
  );
}
