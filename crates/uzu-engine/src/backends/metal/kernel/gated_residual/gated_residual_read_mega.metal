#include <metal_stdlib>
#include "../common/defines.h"
#include "../common/dsl.h"
#include "../common/mega.h"
#include "gated_residual_read_common.h"

using namespace metal;
using namespace uzu::gated_residual;

#define GR_MEGA_SIMDGROUPS 8

// One group normalizes a (token, stream) row. Keep two vectors per lane
// across the RMS reduction, rereading only the tail of wider rows.
template <bool INT8, bool W8A8>
METAL_FUNC void normalize_stream(
    device bfloat* stream,
    const device float* prev_write_gates,
    const device bfloat* prev_update,
    bool has_pending_write,
    const constant GatedResidualReadWeights& weights,
    const constant GatedResidualReadScratch& scratch,
    uint tok,
    uint s,
    uint streams,
    uint width,
    float epsilon,
    float scale_offset,
    threadgroup float* tgm,
    uint sg,
    uint lane
) {
  const uint row = tok * streams + s;
  constexpr uint channels_per_simdgroup = 32u * 4u;
  constexpr uint stride = GR_MEGA_SIMDGROUPS * channels_per_simdgroup;
  const uint rounds = div_ceil(width, stride);
  const uint first = sg * rounds * channels_per_simdgroup + lane * 4u;
  const auto values = stream + row * width;
  const auto scales = weights.norm_scales + s * width;
  auto scaled = [&](float4 v, uint ch) {
    return v * (*reinterpret_cast<const device float4*>(scales + ch) + scale_offset);
  };
  constexpr uint cached = 2;
  float4 x[cached];
  uint signs[cached];
  float sq = 0;
  UZU_UNROLL(full)
  for (uint i = 0; i < rounds; ++i) {
    const uint ch = first + i * channels_per_simdgroup;
    if (width % stride == 0u || ch < width) {
      auto dst = reinterpret_cast<device bfloat4*>(values + ch);
      float4 v = float4(*dst);
      if (has_pending_write) {
        const float4 u = float4(*reinterpret_cast<const device bfloat4*>(prev_update + tok * width + ch));
        const bfloat4 u1 = bfloat4(fma(prev_write_gates[row], u, v));
        *dst = u1;
        v = float4(u1);
      }
      if (i < cached) {
        x[i] = scaled(v, ch);
        if constexpr (INT8)
          signs[i] = weights.down_input_signs[(s * width + ch) / 32u];
      }
      sq += dot(v, v);
    }
  }
  sq = simd_sum(sq);
  if (lane == 0)
    tgm[sg] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float total = (tgm[0] + tgm[1]) + (tgm[2] + tgm[3]) + (tgm[4] + tgm[5]) + (tgm[6] + tgm[7]);
  const float inv_rms = rsqrt(total / float(width) + epsilon);
  UZU_UNROLL(disable)
  for (uint i = 0; i < rounds; ++i) {
    const uint ch = first + i * channels_per_simdgroup;
    if (width % stride == 0u || ch < width) {
      const float4 v = i < cached ? x[i] : scaled(float4(*reinterpret_cast<const device bfloat4*>(values + ch)), ch);
      const bfloat4 n = bfloat4(v * inv_rms);
      *reinterpret_cast<coherent(device) device bfloat4*>(scratch.xn + row * width + ch) = n;
      if constexpr (INT8) {
        const uint sign = i < cached ? signs[i] : weights.down_input_signs[(s * width + ch) / 32u];
        const float4 r = gr_h32_vec4(gr_apply_sign_word(float4(n), sign, ch & 31u), lane);
        if constexpr (W8A8) {
          const uint g = (s * width + ch) / GR_GROUP_SIZE;
          gr_quant_store_g64_vec4(
              r,
              scratch.xn_rot,
              scratch.xn_rot_scales,
              tok,
              g,
              streams * width / GR_GROUP_SIZE,
              lane
          );
        } else {
          reinterpret_cast<coherent(device) device bfloat4*>(scratch.xn_rot)[(row * width + ch) / 4u] = bfloat4(r);
        }
      }
    }
  }
}

// W_write uses the unrotated stream, with up to eight gate columns per token.
template <bool MXU, uint PANELS, bool HALF_M>
METAL_FUNC void project_write(
    const constant GatedResidualReadWeights& weights,
    const constant GatedResidualReadScratch& scratch,
    device float* gates,
    device atomic_uint* arrivals,
    threadgroup float* tgm,
    uint split,
    uint splits,
    uint begin,
    uint end,
    uint batch,
    uint streams,
    uint in_dim,
    uint sg,
    uint lane
) {
  const uint tid = sg * 32u + lane;
  const auto w = reinterpret_cast<const device uint4*>(weights.write_weights);
  if constexpr (MXU) {
    const ushort2 cell = gr_nax_cell(lane);
    F32x8 sums[PANELS] = {};
    const uint chunks = (end - begin) * 2u;
    const uint first = begin * 2u + sg * chunks / GR_MEGA_SIMDGROUPS;
    const uint last = begin * 2u + (sg + 1u) * chunks / GR_MEGA_SIMDGROUPS;
    UZU_UNROLL(disable)
    for (uint j = first; j < last; ++j) {
      const uint k = j * 4u + cell.y;
      const BF16x8 b =
          as_type<BF16x8>(load_cache_control<CachePolicy::BypassL1L2>(w + (cell.x % streams) * (in_dim / 8u) + k));
      UZU_UNROLL(full)
      for (uint p = 0; p < PANELS; ++p) {
        const uint t = p * 16u + cell.x;
        auto read = [&](uint tok) {
          return as_type<BF16x8>(gr_load_uint4(scratch.xn, min(tok, batch - 1u) * (in_dim / 8u) + k));
        };
        const BF16x8 a0 = read(t);
        const BF16x8 a1 = HALF_M ? a0 : read(t + 8u);
        sums[p] = fgemm16x16x16(BF16x8(a0.lo, a1.lo), BF16x8(b.lo, b.lo), sums[p]);
        sums[p] = fgemm16x16x16(BF16x8(a0.hi, a1.hi), BF16x8(b.hi, b.hi), sums[p]);
      }
    }
    UZU_UNROLL(full)
    for (uint p = 0; p < PANELS; ++p) {
      UZU_UNROLL(full)
      for (uint j = 0; j < 4u; ++j) {
        const uint s = cell.y * 4u + j;
        const uint tok = p * 16u + cell.x;
        if (s < streams && tok < batch)
          tgm[(tok * streams + s) * GR_MEGA_SIMDGROUPS + sg] = sums[p].lo[j];
        if (!HALF_M && s < streams && tok + 8u < batch)
          tgm[((tok + 8u) * streams + s) * GR_MEGA_SIMDGROUPS + sg] = sums[p].hi[j];
      }
    }
  } else {
    for (uint t = 0; t < batch; ++t) {
      for (uint s = 0; s < streams; ++s) {
        float sum = 0;
        for (uint k = begin * 8u + tid; k < end * 8u; k += GR_MEGA_SIMDGROUPS * 32u) {
          const auto a = as_type<BF16x8>(gr_load_uint4(scratch.xn, t * (in_dim / 8u) + k));
          const auto b = as_type<BF16x8>(load_cache_control<CachePolicy::BypassL1L2>(w + s * (in_dim / 8u) + k));
          sum += dot(float4(a.lo), float4(b.lo)) + dot(float4(a.hi), float4(b.hi));
        }
        sum = simd_sum(sum);
        if (lane == 0)
          tgm[(t * streams + s) * GR_MEGA_SIMDGROUPS + sg] = sum;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint entries = batch * streams;
  if (tid < entries) {
    const auto p = tgm + tid * GR_MEGA_SIMDGROUPS;
    scratch.write_partials[split * entries + tid] = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  if (sg == 0 && last_producer(arrivals, splits, lane)) {
    for (uint e = lane; e < entries; e += 32u) {
      float sum = 0;
      for (uint i = 0; i < splits; ++i)
        sum += scratch.write_partials[i * entries + e];
      gates[e] = 2.0f * sigmoid(sum / float(streams));
    }
  }
}

struct MxuTile {
  uint4 lo, hi;
  bfloat4 scale;
};

template <bool INT8>
METAL_FUNC MxuTile load_mxu_tile(
    const constant GatedResidualReadWeights& weights,
    bool up,
    uint row,
    uint out_dim,
    uint groups,
    uint g,
    ushort2 cell
) {
  const auto w = reinterpret_cast<const device uint4*>(up ? weights.up_weights : weights.down_weights);
  const auto p = w + (row / 16u * groups + g) * 64u + cell.x * 4u + cell.y;
  MxuTile tile = {};
  tile.lo = load_cache_control<CachePolicy::BypassL1L2>(p);
  tile.hi = load_cache_control<CachePolicy::BypassL1L2>(p + 32u);
  if constexpr (INT8) {
    const auto scales = up ? weights.up_scales : weights.down_scales;
    const auto sc = scales + g * out_dim + row + cell.y * 4u;
    tile.scale = load_cache_control<CachePolicy::BypassL1L2>(reinterpret_cast<const device bfloat4*>(sc));
  }
  return tile;
}

// One MXU packet covers 64 INT8 or 32 BF16 channels. Each SIMD group
// reuses it across two adjacent tiles of 16 output channels.
template <bool INT8, uint PANELS, bool HALF_M, bool NARROW_M6>
METAL_FUNC void project_mxu(
    const constant GatedResidualReadWeights& weights,
    const constant GatedResidualReadScratch& scratch,
    bool up,
    uint batch,
    uint row,
    uint out_dim,
    uint groups,
    uint begin,
    uint count,
    device atomic_uint* ready,
    uint producers,
    uint sg,
    uint lane,
    const thread MxuTile* first_tile,
    thread F32x8 (&sums)[PANELS][2]
) {
  const ushort2 cell = gr_nax_cell(lane);
  const auto data = up ? scratch.hidden : (INT8 ? scratch.xn_rot : scratch.xn);
  const auto scales = up ? scratch.hidden_scales : scratch.xn_rot_scales;
  auto load = [&](uint g, uint tile) {
    return load_mxu_tile<INT8>(weights, up, row + tile * 16u, out_dim, groups, g, cell);
  };

  // Keep three weight tiles in flight across the wait for activations.
  // The fourth load can overlap the first group of matrix multiplies.
  MxuTile left, right, next;
  if (count > 0u) {
    left = first_tile ? *first_tile : load(begin, 0);
    right = load(begin, 1);
  }
  if (count > 1u)
    next = load(begin + 1u, 0);
  grid_wait(ready, producers, sg, lane);
  auto accum = [&](uint g, MxuTile lhs, MxuTile rhs) {
    UZU_UNROLL(full)
    for (uint p = 0; p < PANELS; ++p) {
      const uint t = p * 16u + cell.x;
      const uint idx = min(t, batch - 1u) * groups + g;
      const uint idx1 = min(t + 8u, batch - 1u) * groups + g;
      const uint4 a0 = gr_load_uint4(data, idx * 4u + cell.y);
      // Pair adjacent words in the MXU operands when the upper eight
      // rows are unused. This avoids loading or broadcasting a second row.
      const uint4 a1 = HALF_M ? a0.yzwx : gr_load_uint4(data, idx1 * 4u + cell.y);
      float2 s0 = 0, s1 = 0;
      if constexpr (INT8) {
        auto scale = [&](uint j) { return up ? gr_load_f32x2(scales, j * 2u) : float2(scales[j]); };
        s0 = scale(idx);
        s1 = HALF_M ? s0 : scale(idx1);
      }
      UZU_UNROLL(full)
      for (uint tile = 0; tile < 2u; ++tile) {
        const auto b = tile == 0u ? lhs : rhs;
        auto& sum = sums[p][tile];
        if constexpr (INT8) {
          gr_nax_i8_mma_g32<HALF_M, NARROW_M6>(a0, a1, s0, s1, b.lo, b.hi, float4(b.scale), sum);
        } else {
          const auto x0 = as_type<BF16x8>(a0);
          const auto x1 = as_type<BF16x8>(a1);
          const auto w0 = as_type<BF16x8>(b.lo);
          const auto w1 = as_type<BF16x8>(b.hi);
          sum = fgemm16x16x16(BF16x8(x0.lo, x1.lo), BF16x8(w0.lo, w1.lo), sum);
          sum = fgemm16x16x16(BF16x8(x0.hi, x1.hi), BF16x8(w0.hi, w1.hi), sum);
        }
      }
    }
  };
  if (count > 0u)
    accum(begin, left, right);
  if (count > 1u)
    accum(begin + 1u, next, load(begin + 1u, 1));
  for (uint g = begin + 2u; g < begin + count; ++g)
    accum(g, load(g, 0), load(g, 1));
}

template <bool INT8, bool W8A8>
METAL_FUNC void finish_hidden(
    const constant GatedResidualReadWeights& weights,
    const constant GatedResidualReadScratch& scratch,
    float x,
    uint blk,
    uint tok,
    uint streams,
    uint rank,
    uint lane
) {
  if constexpr (INT8) {
    hadamard::simdgroup_transform<1, 32>(ushort(lane), &x);
    if (weights.down_output_signs[blk] & (1u << lane))
      x = -x;
  }
  x /= float(streams);
  x = float(bfloat(x * sigmoid(x)));
  if constexpr (INT8) {
    if (weights.up_input_signs[blk] & (1u << lane))
      x = -x;
    hadamard::simdgroup_transform<1, 32>(ushort(lane), &x);
  }
  if constexpr (W8A8) {
    const float amax = simd_max(abs(x));
    const char q = char(rint(x * (amax > 0.0f ? 127.0f / amax : 0.0f)));
    const uint row = tok * (rank / GR_GROUP_SIZE) + blk / 2u;
    // Two H32 blocks write disjoint halves of each MXU packet.
    const uint packet = (lane / 4u) % 4u;
    const uint off = packet * 16u + (blk % 2u) * 8u + (lane / 16u) * 4u + lane % 4u;
    reinterpret_cast<coherent(device) device char*>(scratch.hidden)[row * GR_GROUP_SIZE + off] = q;
    if (lane == 0)
      scratch.hidden_scales[row * 2u + (blk & 1u)] = amax / 127.0f;
  } else {
    reinterpret_cast<coherent(device) device bfloat*>(scratch.hidden)[tok * rank + blk * 32u + lane] = bfloat(x);
  }
}

// A persistent grid normalizes the stream, projects down (alongside W_write),
// then projects up. Both projections divide the K groups over eight SIMD
// groups, accumulating an H32 block per worker for the whole batch.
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
    threadgroup float tgm[GR_MEGA_SIMDGROUPS * 16 * 32],
    threadgroup uint tg_flag[1],
    uint worker GROUPS(workers),
    uint lane THREADS(METAL_SIMD_SIZE),
    uint sg THREADS(GR_MEGA_SIMDGROUPS)
) {
  constexpr bool INT8 = FORMAT == GatedResidualWeightsFormat::Int8H32;
  constexpr bool MXU = gr_is_mxu(MATMUL);
  constexpr bool W8A8 = MXU && INT8;
  // BF16 weights use two 32-channel packets per G64 group on the MXU.
  constexpr uint PACKET_K = MXU && !INT8 ? 32u : GR_GROUP_SIZE;
  constexpr bool HALF_M = TIER == GatedResidualBatchTier::Le8;
  constexpr uint PANELS = TIER == GatedResidualBatchTier::Le32 ? 2u : 1u;
  constexpr uint PANEL_ROWS = HALF_M ? 8u : 16u;
  constexpr uint CAPACITY = PANELS * PANEL_ROWS;
  constexpr uint TILE_SIZE = PANEL_ROWS * 32u;
  const uint stream_dim = stream_count * model_dim;
  const uint down_blocks = low_rank_dim / 32u;
  const uint up_blocks = model_dim / 32u;
  const uint down_tasks = down_blocks * down_k_splits;
  const uint norm_tasks = batch_dim * stream_count;
  const uint write_tasks = has_write_gate ? write_k_splits : 0u;

  // One cache line per counter. Keep in sync with the host allocation.
  device atomic_uint* norm_done = counters;
  device atomic_uint* hidden_done = counters + 16u;
  device atomic_uint* write_arrivals = counters + 32u;
  device atomic_uint* down_arrivals = counters + 48u;

  SPECIALIZED_STRIDED_FOR(uint, task, worker, workers, CAPACITY * stream_count) {
    const uint tok = task % CAPACITY;
    const uint s = task / CAPACITY;
    if (tok >= batch_dim)
      continue;
    normalize_stream<INT8, W8A8>(
        stream,
        prev_write_gates,
        prev_update,
        has_pending_write,
        weights,
        scratch,
        tok,
        s,
        stream_count,
        model_dim,
        norm_epsilon,
        norm_scale_offset,
        tgm,
        sg,
        lane
    );
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (sg == 0 && lane == 0)
      grid_publish(norm_done);
  }

  // Start the write gates on the last workers. If all workers are
  // needed for the projections, the write workers rejoin them below.
  if (worker >= workers - write_tasks) {
    const uint split = worker - (workers - write_tasks);
    const uint groups = stream_dim / GR_GROUP_SIZE;
    const uint begin = split * groups / write_k_splits;
    const uint end = (split + 1u) * groups / write_k_splits;
    grid_wait(norm_done, norm_tasks, sg, lane);
    project_write<MXU, PANELS, HALF_M>(
        weights,
        scratch,
        write_gates,
        write_arrivals,
        tgm,
        split,
        write_k_splits,
        begin,
        end,
        batch_dim,
        stream_count,
        stream_dim,
        sg,
        lane
    );
  }

  if (worker >= max(up_blocks, down_tasks))
    return;

  // Split the eight SIMD groups round-robin across streams on the way up.
  // Give the first streams one extra group when the split is uneven.
  auto stripes = [&](uint st) {
    return GR_MEGA_SIMDGROUPS / stream_count + uint(st < GR_MEGA_SIMDGROUPS % stream_count);
  };
  auto split_k = [](uint groups, uint parts, uint part) {
    const uint per = groups / parts;
    const uint extra = groups % parts;
    return uint2(part * per + min(extra, part), per + uint(part < extra));
  };

  const uint s = sg % stream_count;
  const uint up_groups = low_rank_dim / PACKET_K;
  const uint2 up_k = split_k(up_groups, stripes(s), sg / stream_count);
  // Two panels already keep a second set of accumulators live across the projection.
  const bool preload_up =
      MXU && PANELS == 1 && down_k_splits > 1u && worker < min(down_tasks, up_blocks) && up_k.y != 0u;
  MxuTile first_up = {};

  UZU_UNROLL(disable)
  for (uint pass = 0; pass < 2u; ++pass) {
    const bool up = pass != 0;
    const uint tasks = up ? up_blocks : down_tasks;
    const uint in_dim = up ? low_rank_dim : stream_dim;
    const uint out_dim = up ? stream_dim : low_rank_dim;
    const uint groups = in_dim / PACKET_K;
    for (uint task = worker; task < tasks; task += workers) {
      // Down splits K across workers. Up has one worker per H32 block.
      const uint blk = up ? task : task / down_k_splits;
      const uint split = task % down_k_splits;
      const uint row = blk * 32u + (up ? s * model_dim : 0u);
      const uint2 k_range =
          up ? up_k
             : split_k(stream_dim / PACKET_K, down_k_splits * GR_MEGA_SIMDGROUPS, split * GR_MEGA_SIMDGROUPS + sg);
      const uint begin = k_range.x;
      const uint count = k_range.y;
      device atomic_uint* ready = up ? hidden_done : norm_done;
      const uint producers = up ? down_blocks : norm_tasks;

      F32x8 sums[PANELS][2] = {};
      if constexpr (MXU) {
        project_mxu<INT8, PANELS, HALF_M, MATMUL == MetalMatmul::Mxu8x16x16>(
            weights,
            scratch,
            up,
            batch_dim,
            row,
            out_dim,
            groups,
            begin,
            count,
            ready,
            producers,
            sg,
            lane,
            up && preload_up && task == worker ? &first_up : nullptr,
            sums
        );
      } else {
        grid_wait(ready, producers, sg, lane);
      }

      // Reduce one panel at a time to bound register use. After the
      // transpose, each lane owns one channel of one or two token rows.
      UZU_UNROLL(disable)
      for (uint slice = 0; slice < PANELS; ++slice) {
        const uint base = slice * PANEL_ROWS;
        auto dst = tgm + sg * TILE_SIZE;
        if constexpr (MXU) {
          const ushort2 cell = gr_nax_cell(lane);
          UZU_UNROLL(full)
          for (uint n = 0; n < 2u; ++n) {
            const F32x8 v = sums[slice][n];
            const auto frag = reinterpret_cast<threadgroup float4*>(dst + cell.x * 32u + n * 16u + cell.y * 4u);
            *frag = v.lo;
            if constexpr (!HALF_M)
              frag[8u * 8u] = v.hi;
          }
        } else {
          const auto act = up ? scratch.hidden : (INT8 ? scratch.xn_rot : scratch.xn);
          const auto w = up ? weights.up_weights : weights.down_weights;
          const auto scales = up ? weights.up_scales : weights.down_scales;
          const uint rows = min(PANEL_ROWS, batch_dim - base);
          if (rows <= 2u) {
            gr_project_rows_simd<2, INT8, CachePolicy::BypassL1L2>(
                act,
                w,
                scales,
                base,
                rows,
                row,
                32u,
                out_dim,
                in_dim,
                begin,
                begin + count,
                lane,
                dst,
                32u
            );
          } else {
            for (uint n = 0; n < 2u; ++n)
              gr_project_simd8<PANEL_ROWS / 8u, INT8, CachePolicy::BypassL1>(
                  act,
                  w,
                  scales,
                  base,
                  rows,
                  row + n * 16u,
                  out_dim,
                  in_dim,
                  begin,
                  begin + count,
                  lane,
                  dst,
                  32u,
                  n * 16u
              );
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UZU_UNROLL(full)
        for (uint i = sg; i < PANEL_ROWS; i += GR_MEGA_SIMDGROUPS) {
          const uint tok = base + i;
          const auto p = tgm + i * 32u + lane;
          if (tok >= batch_dim)
            break;
          if (!up) {
            const float sum = ((p[0] + p[TILE_SIZE]) + (p[2 * TILE_SIZE] + p[3 * TILE_SIZE])) +
                              ((p[4 * TILE_SIZE] + p[5 * TILE_SIZE]) + (p[6 * TILE_SIZE] + p[7 * TILE_SIZE]));
            if (down_k_splits == 1u) {
              finish_hidden<INT8, W8A8>(weights, scratch, sum, blk, tok, stream_count, low_rank_dim, lane);
            } else {
              scratch.down_partials[((blk * batch_dim + tok) * down_k_splits + split) * 32u + lane] = sum;
            }
          } else {
            const uint ch = blk * 32u + lane;
            float y = 0;
            for (uint st = 0; st < stream_count; ++st) {
              float x = 0;
              for (uint stripe = 0; stripe < stripes(st); ++stripe)
                x += p[(stripe * stream_count + st) * TILE_SIZE];
              if constexpr (INT8) {
                hadamard::simdgroup_transform<1, 32>(ushort(lane), &x);
                if (weights.up_output_signs[st * up_blocks + blk] & (1u << lane))
                  x = -x;
              }
              y += sigmoid(x) * float(scratch.xn[(tok * stream_count + st) * model_dim + ch]);
            }
            y /= float(stream_count);
            if (has_output_rht) {
              if (weights.output_rht_signs[blk] & (1u << lane))
                y = -y;
              hadamard::simdgroup_transform<1, 32>(ushort(lane), &y);
            }
            output[tok * model_dim + ch] = bfloat(y);
          }
        }
        if (slice + 1u < PANELS || (up && workers < up_blocks))
          threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      if (up)
        continue;

      // The last down worker for this block produces its hidden activations.
      threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
      if (down_k_splits > 1u) {
        if (sg == 0 && lane == 0) {
          const uint prev =
              atomic_fetch_add_explicit(down_arrivals + blk * 16u, 1u, memory_order_acq_rel, mem_flags::mem_device);
          *tg_flag = prev + 1u == down_k_splits;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

        // Workers doing both projections can load their first up tile while
        // the last down worker for each block reduces the split results.
        if (preload_up && task == worker) {
          const uint up_row = worker * 32u + s * model_dim;
          first_up = load_mxu_tile<INT8>(weights, true, up_row, stream_dim, up_groups, up_k.x, gr_nax_cell(lane));
        }

        if (!*tg_flag)
          continue;
        SPECIALIZED_STRIDED_FOR(uint, tok, sg, GR_MEGA_SIMDGROUPS, CAPACITY) {
          if (tok >= batch_dim)
            break;
          const auto p = scratch.down_partials + (blk * batch_dim + tok) * down_k_splits * 32u + lane;
          float sum = 0;
          for (uint i = 0; i < down_k_splits; ++i)
            sum += p[i * 32u];
          finish_hidden<INT8, W8A8>(weights, scratch, sum, blk, tok, stream_count, low_rank_dim, lane);
        }
        threadgroup_barrier(mem_flags::mem_device);
      }
      if (sg == 0 && lane == 0)
        grid_publish(hidden_done);
    }
  }
}
