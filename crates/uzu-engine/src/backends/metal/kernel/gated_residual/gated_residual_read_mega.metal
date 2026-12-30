#include <metal_stdlib>
#include "../common/defines.h"
#include "../common/dsl.h"
#include "../common/mega.h"
#include "gated_residual_read_common.h"

using namespace metal;
using namespace uzu::gated_residual;

#define GR_MEGA_SIMDGROUPS 8

// One MXU packet covers 64 INT8 or 32 BF16 channels. Each SIMD group
// reuses it across two adjacent tiles of 16 output channels.
template <bool INT8, uint PANELS, bool HALF_M, bool NARROW_M6>
METAL_FUNC void project_mxu(
    GrMatrix mat,
    const coherent(device) device uint4* data,
    const coherent(device) device float* scales,
    bool up,
    uint batch,
    uint row,
    uint groups,
    uint begin,
    uint count,
    device atomic_uint* ready,
    uint producers,
    uint sg,
    uint lane,
    const thread MxuTile* first,
    thread F32x8 (&sums)[PANELS][2]
) {
  const ushort2 cell = lane_cell(lane);
  auto load = [&](uint g, uint tile) { return mat.tile<INT8, CachePolicy::BypassL1L2>(row + tile * 16u, g, cell); };

  // Keep three weight tiles in flight across the wait for activations.
  // The fourth load can overlap the first group of matrix multiplies.
  MxuTile left, right, next;
  if (count > 0u) {
    left = first ? *first : load(begin, 0);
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
      const auto x = gr_mxu_input<INT8, HALF_M>(data, scales, up, idx, idx1, cell.y);
      gr_mxu_mma<INT8, HALF_M, NARROW_M6>(up, x, lhs, sums[p][0]);
      gr_mxu_mma<INT8, HALF_M, NARROW_M6>(up, x, rhs, sums[p][1]);
    }
  };
  if (count > 0u)
    accum(begin, left, right);
  if (count > 1u)
    accum(begin + 1u, next, load(begin + 1u, 1));
  for (uint g = begin + 2u; g < begin + count; ++g)
    accum(g, load(g, 0), load(g, 1));
}

// A persistent grid normalizes the streams and projects down and up.
// Each worker divides K among eight SIMD groups and computes a block
// of 32 channels for the whole batch.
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
  constexpr bool MXU = is_mxu(MATMUL);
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

  auto finish_hidden = [&](float sum, uint tok, uint blk) {
    gr_store_hidden<INT8, W8A8>(
        sum,
        weights,
        scratch.hidden,
        scratch.hidden_scales,
        tok,
        blk * 32 + lane,
        low_rank_dim,
        1.0f / float(stream_count),
        lane
    );
  };

  // One cache line per counter. Keep in sync with the host allocation.
  device atomic_uint* norm_done = counters;
  device atomic_uint* hidden_done = counters + 16u;
  device atomic_uint* down_arrivals = counters + 32u;

  GrStream input{
      stream,
      prev_write_gates,
      prev_update,
      has_pending_write,
      &weights,
      model_dim,
      stream_count,
      norm_epsilon,
      norm_scale_offset
  };
  // When both projections fit, start normalization first and leave the
  // last workers free for write gates. On smaller grids let the first
  // down workers start fetching weights while the last workers normalize.
  const uint reverse = workers - 1u - worker;
  const uint norm_worker = workers > max(down_tasks, up_blocks) ? worker : reverse;
  for (uint task = norm_worker; task < norm_tasks; task += workers) {
    const uint tok = task / stream_count;
    const uint s = task % stream_count;
    input.normalize<GR_MEGA_SIMDGROUPS, INT8, W8A8>(
        tok,
        s,
        sg,
        lane,
        tgm,
        scratch.xn,
        scratch.xn_rot,
        scratch.xn_rot_scales
    );

    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (sg == 0 && lane == 0)
      grid_publish(norm_done);
  }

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
  const GrMatrix down_mat{weights.down_weights, weights.down_scales, stream_dim, low_rank_dim};
  const GrMatrix up_mat{weights.up_weights, weights.up_scales, low_rank_dim, stream_dim};

  // When both projections fit in one wave, every up worker also has a
  // down task. Overlap its first up weight load with the down reduction.
  const bool preload_up = MXU && HALF_M && up_blocks <= down_tasks && down_tasks <= workers;
  MxuTile first_up = {};

  // Only full INT8 panels use different multiply loops for down and up.
  constexpr uint PASS_UNROLL = MXU && INT8 && !HALF_M ? 2 : 1;
  UZU_UNROLL(PASS_UNROLL)
  for (uint pass = 0; pass < 2u; ++pass) {
    const bool up = pass != 0;
    // Give each gate its own worker when the MXU grid can cover a whole
    // panel. Otherwise reuse each activation across all gates of the token.
    if (up && has_write_gate) {
      const uint outputs = MXU && workers >= CAPACITY * stream_count ? 1u : stream_count;
      for (uint first = reverse * outputs; first < norm_tasks; first += workers * outputs) {
        // Workers with a down block already acquired all the normalized rows.
        if (worker >= down_tasks)
          grid_wait(norm_done, norm_tasks, sg, lane);
        const uint tok = first / stream_count;
        auto xn = reinterpret_cast<const coherent(device) device bfloat4*>(scratch.xn + size_t(tok) * stream_dim);
        const auto w = weights.write_weights + (first % stream_count) * stream_dim;
        GrWrite write{outputs};
        for (uint i = sg * 32 + lane; i < stream_dim / 4; i += GR_MEGA_SIMDGROUPS * 32)
          write.accumulate(w, stream_dim, i * 4, float4(xn[i]));
        write.store<GR_MEGA_SIMDGROUPS, false>(write_gates + first, tgm, stream_count, sg, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }

    const uint tasks = up ? up_blocks : down_tasks;
    const auto mat = up ? up_mat : down_mat;
    const auto act = reinterpret_cast<const coherent(device) device uint4*>(
        up ? scratch.hidden : (INT8 ? scratch.xn_rot : scratch.xn)
    );
    const uint groups = mat.in_dim / PACKET_K;
    for (uint task = worker; task < tasks; task += workers) {
      // Down splits K across workers. Up has one worker per H32 block.
      const uint blk = up ? task : task % down_blocks;
      const uint split = task / down_blocks;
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
            mat,
            act,
            up ? scratch.hidden_scales : scratch.xn_rot_scales,
            up,
            batch_dim,
            row,
            groups,
            begin,
            count,
            ready,
            producers,
            sg,
            lane,
            up && preload_up ? &first_up : nullptr,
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
          const ushort2 cell = lane_cell(lane);
          UZU_UNROLL(full)
          for (uint n = 0; n < 2u; ++n) {
            const F32x8 v = sums[slice][n];
            const auto frag = reinterpret_cast<threadgroup float4*>(dst + cell.x * 32u + n * 16u + cell.y * 4u);
            *frag = v.lo;
            if constexpr (!HALF_M)
              frag[8u * 8u] = v.hi;
          }
        } else {
          const uint rows = min(PANEL_ROWS, batch_dim - base);
          gr_project_simd<INT8, PANEL_ROWS / 8u, 2>(mat, act, base, rows, row, begin, begin + count, lane, dst);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UZU_UNROLL(full)
        for (uint i = sg; i < PANEL_ROWS; i += GR_MEGA_SIMDGROUPS) {
          const uint tok = base + i;
          const auto p = tgm + i * 32u + lane;
          if (tok >= batch_dim)
            break;
          auto sum_groups = [&](uint first, uint stride, uint groups) {
            float sum = 0;
            UZU_UNROLL(full)
            for (uint g = 0; g < groups; ++g)
              sum += p[(first + g * stride) * TILE_SIZE];
            return sum;
          };
          if (!up) {
            const float sum = sum_groups(0, 1, GR_MEGA_SIMDGROUPS);
            if (down_k_splits == 1u) {
              finish_hidden(sum, tok, blk);
            } else {
              scratch.down_partials[((blk * batch_dim + tok) * down_k_splits + split) * 32u + lane] = sum;
            }
          } else {
            const uint ch = blk * 32u + lane;
            float y = 0;
            for (uint st = 0; st < stream_count; ++st) {
              float x = sum_groups(st, stream_count, stripes(st));
              if constexpr (INT8) {
                x = hadamard::apply_sign(gr_h32(x, lane), weights.up_output_signs, st * model_dim + ch);
              }
              y += sigmoid(x) * float(scratch.xn[(tok * stream_count + st) * model_dim + ch]);
            }
            y /= float(stream_count);
            if (has_output_rht) {
              y = gr_h32(hadamard::apply_sign(y, weights.output_rht_signs, ch), lane);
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
      if (preload_up && task < up_blocks && up_k.y != 0u) {
        first_up = up_mat.tile<INT8, CachePolicy::BypassL1L2>(task * 32u + s * model_dim, up_k.x, lane_cell(lane));
      }
      if (down_k_splits > 1u) {
        if (sg == 0 && lane == 0) {
          const uint prev =
              atomic_fetch_add_explicit(down_arrivals + blk * 16u, 1u, memory_order_acq_rel, mem_flags::mem_device);
          *tg_flag = prev + 1u == down_k_splits;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

        if (!*tg_flag)
          continue;
        SPECIALIZED_STRIDED_FOR(uint, tok, sg, GR_MEGA_SIMDGROUPS, CAPACITY) {
          if (tok >= batch_dim)
            break;
          const auto p = scratch.down_partials + (blk * batch_dim + tok) * down_k_splits * 32u + lane;
          float sum = 0;
          for (uint i = 0; i < down_k_splits; ++i)
            sum += p[i * 32u];
          finish_hidden(sum, tok, blk);
        }
        threadgroup_barrier(mem_flags::mem_device);
      }
      if (sg == 0 && lane == 0)
        grid_publish(hidden_done);
    }
  }
}
