#include "activation/activations.h"
#include "common/cache_control.h"
#include "common/defines.h"
#include "common/dsl.h"
#include "common/logit.h"
#include "common/nax.h"
#include "common/sigmoid.h"
#include "generated/moe.h"
#include "hadamard_transform/hadamard_transform.h"
#include <metal_simdgroup_matrix>

using namespace metal;
using uzu::moe::MoeMatmul;
using uzu::moe::MoeRoutingMode;

constexpr bool is_mxu(MoeMatmul matmul) {
  switch (matmul) {
  case MoeMatmul::Mxu16x16x16:
  case MoeMatmul::Mxu8x16x16:
    return true;
  case MoeMatmul::Simd:
  case MoeMatmul::SimdMat8x8x8:
    return false;
  }
}

constexpr uint matrix_side(MoeMatmul matmul) { return is_mxu(matmul) ? 16u : 8u; }

template <uint SIDE>
using Tile = float __attribute__((ext_vector_type(SIDE * SIDE / 32)));

METAL_FUNC ushort2 lane_cell(uint lane) {
  return ushort2((lane & 16) / 4 + (lane / 2) % 4, (lane & 8) / 4 + (lane & 1));
}

// Widening a uint4 packet as two bfloat4 beats one eight-wide vector by 0.3-0.6 us.
METAL_FUNC float dot_packet(uint4 a, uint4 b) {
  return dot(float4(as_type<bfloat4>(a.xy)), float4(as_type<bfloat4>(b.xy))) +
         dot(float4(as_type<bfloat4>(a.zw)), float4(as_type<bfloat4>(b.zw)));
}

METAL_FUNC uint stripe_columns(uint model_dim, uint stripe) {
  return model_dim % 256 ? min(256u, model_dim - stripe * 256) : 256u;
}

// At 128 in BF16 each mantissa increment is exactly one.
METAL_FUNC BF16x8 unpack_u4_to_bf16_plus128(uint w) {
  constexpr uint BIAS = 0x43004300u;
  uint p01 = ((w & 0x0000000Fu) | ((w & 0x000000F0u) << 12)) | BIAS;
  uint p23 = (((w >> 8) & 0x0000000Fu) | ((w & 0x0000F000u) << 4)) | BIAS;
  uint p45 = (((w >> 16) & 0x0000000Fu) | ((w >> 4) & 0x000F0000u)) | BIAS;
  uint p67 = ((w >> 24) & 0x0000000Fu) | ((w >> 12) & 0x000F0000u) | BIAS;
  return as_type<BF16x8>(uint4(p01, p23, p45, p67));
}

METAL_FUNC float sum_bf16x8(BF16x8 v) {
  float4 s = float4(v.lo) + float4(v.hi);
  return (s[0] + s[1]) + (s[2] + s[3]);
}

template <uint N>
struct U4Input {
  using Weights = uint __attribute__((ext_vector_type(N)));
  uint4 packets[N];
  float sum;

  template <typename XPtr>
  static METAL_FUNC U4Input load(XPtr x) {
    U4Input input;
    input.sum = 0;
    UZU_UNROLL(full)
    for (uint i = 0; i < N; ++i) {
      input.packets[i] = x[i];
      input.sum += sum_bf16x8(as_type<BF16x8>(input.packets[i]));
    }
    return input;
  }

  METAL_FUNC float dot(Weights weights) const {
    float d = 0;
    UZU_UNROLL(full)
    for (uint i = 0; i < N; ++i)
      d += dot_packet(packets[i], as_type<uint4>(unpack_u4_to_bf16_plus128(weights[i])));
    return d;
  }
};

struct ExpertActivation {
  ActivationType type;
  float alpha, gate_min, gate_max, up_min, up_max;
  bool has_gate_soft_cap;
  float gate_soft_cap;
  bool has_up_soft_cap;
  float up_soft_cap;

  METAL_FUNC float apply(float up, float gate) const {
    gate = min(max(gate, gate_min), gate_max);
    up = min(max(up, up_min), up_max);
    if (has_up_soft_cap)
      up = up_soft_cap * precise::tanh(up / up_soft_cap);
    if (type == ActivationType::SILU) {
      float value = has_gate_soft_cap ? gate_soft_cap * precise::tanh(gate / gate_soft_cap) : gate;
      return up * (value * sigmoid(alpha * gate));
    }
    return up * activate(gate, type, alpha);
  }
};

struct MoeShape {
  uint batch, model_dim, hidden_dim, num_shared, num_routed, num_routed_active;
  bool has_shared_gate, bf16_shared_gate, has_bias, group_routes, tiled_weights;
  uzu::moe::MoeRoutingMode routing_mode;
  float weight_scale;
  ExpertActivation activation;

  METAL_FUNC uint num_active() const { return num_shared + num_routed_active; }
  METAL_FUNC uint hidden_blocks() const { return hidden_dim / 32u; }
};

struct RouterSchedule {
  uint workers, row_tiles, token_tiles, tiles, k_splits;
};

struct U4Slice {
  const device uint* w;
  const device bfloat* s;
  const device uchar* zp;
  uint in_dim, out_dim, groups, row_u32_stride;

  template <uint Rows>
  METAL_FUNC void dequant_params(
      uint g,
      uint row,
      thread vec<float, Rows>& scale,
      thread vec<float, Rows>& zp128
  ) const {
    uint i = g * out_dim + row;
    scale = vec<float, Rows>(*reinterpret_cast<const device vec<bfloat, Rows>*>(s + i));
    using Nibbles = conditional_t<Rows == 2, uchar, ushort>;
    uint z = *reinterpret_cast<const device Nibbles*>(zp + i / 2);
    UZU_UNROLL(full)
    for (uint j = 0; j < Rows; ++j)
      zp128[j] = 128.0f + float((z >> (4 * j)) & 15u);
  }
};

struct U4Matrix {
  const device uint* weights;
  const device bfloat* scales;
  const device uchar* zero_points;
  uint in_dim, out_dim;

  METAL_FUNC U4Slice expert(uint e) const {
    uint groups = div_ceil(in_dim, 64u);
    uint row_u32_stride = in_dim / 8u;
    return U4Slice{
        weights + size_t(e) * out_dim * row_u32_stride,
        scales + size_t(e) * groups * out_dim,
        zero_points + size_t(e) * groups * (out_dim / 2),
        in_dim,
        out_dim,
        groups,
        row_u32_stride
    };
  }
};

struct RoutedChunk {
  uint expert, pair_start, count;
};

struct MoeCtx {
  const device uint4* input_pkts;
  const constant uzu::moe::MoeWeights* w;
  device atomic_float* logits;
  device atomic_uint* arrivals;
  device atomic_uint* expert_counts;
  coherent(device) device uint* routed_work;
  coherent(device) device uint* grouped_pairs;
  coherent(device) device uint* expert_ids;
  coherent(device) device float* expert_scores;
  coherent(device) device bfloat* hidden_output;
  device atomic_float* down_accum;
  device bfloat* output;
  threadgroup float* tgm;
  MoeShape sh;

  METAL_FUNC const device uint4* router_weight_pkts() const {
    return reinterpret_cast<const device uint4*>(w->router_weights);
  }

  METAL_FUNC U4Slice up_expert(uint e) const {
    e = simd_broadcast_first(e);
    if (sh.num_shared > 0 && e < sh.num_shared) {
      return U4Matrix{
          reinterpret_cast<const device uint*>(w->shared_up_weights),
          w->shared_up_scales,
          w->shared_up_zero_points,
          sh.model_dim,
          2 * sh.hidden_dim
      }
          .expert(e);
    }
    return U4Matrix{
        reinterpret_cast<const device uint*>(w->routed_up_weights),
        w->routed_up_scales,
        w->routed_up_zero_points,
        sh.model_dim,
        2 * sh.hidden_dim
    }
        .expert(e - sh.num_shared);
  }

  METAL_FUNC U4Slice down_expert(uint e) const {
    e = simd_broadcast_first(e);
    if (sh.num_shared > 0 && e < sh.num_shared) {
      return U4Matrix{
          reinterpret_cast<const device uint*>(w->shared_down_weights),
          w->shared_down_scales,
          w->shared_down_zero_points,
          sh.hidden_dim,
          sh.model_dim
      }
          .expert(e);
    }
    return U4Matrix{
        reinterpret_cast<const device uint*>(w->routed_down_weights),
        w->routed_down_scales,
        w->routed_down_zero_points,
        sh.hidden_dim,
        sh.model_dim
    }
        .expert(e - sh.num_shared);
  }

  METAL_FUNC coherent(device) device uint* offsets() const { return routed_work; }
  METAL_FUNC coherent(device) device RoutedChunk* chunks() const {
    return reinterpret_cast<coherent(device) device RoutedChunk*>(offsets() + sh.num_routed + 1);
  }

  METAL_FUNC device atomic_uint* active_expert_count() const { return expert_counts + sh.num_routed; }

  METAL_FUNC coherent(device) device uint* active_experts() const { return routed_work; }

  METAL_FUNC uint routed_chunks() const {
    if (!sh.group_routes)
      return sh.batch * sh.num_routed_active;
    if (sh.batch <= 8)
      return atomic_load_explicit(active_expert_count(), memory_order_relaxed);
    return offsets()[sh.num_routed];
  }
  METAL_FUNC const coherent(device) device uint4* hidden_pkts() const {
    return reinterpret_cast<const coherent(device) device uint4*>(hidden_output);
  }
};

struct WorkChunk {
  uint expert, block_idx, pair_start, chunk_m;
  bool grouped;

  METAL_FUNC uint2 token_slot(const coherent(device) device uint* pairs, uint i) const {
    uint pair = grouped ? pairs[pair_start + i] : pair_start + (i << 8);
    return uint2(pair >> 8, pair & 0xffu);
  }
};

METAL_FUNC WorkChunk decode_shared_work(uint idx, uint blocks_per_chunk, uint chunks_per_expert, uint batch) {
  uint ec = idx / blocks_per_chunk;
  uint pair_start = (ec % chunks_per_expert) * 32u;
  uint expert = ec / chunks_per_expert;
  return WorkChunk{expert, idx % blocks_per_chunk, (pair_start << 8) | expert, min(32u, batch - pair_start), false};
}

METAL_FUNC WorkChunk decode_work_chunk(uint b, uint blocks_per_chunk, uint shared_chunks_per_expert, MoeCtx ctx) {
  uint shared_blocks = ctx.sh.num_shared * shared_chunks_per_expert * blocks_per_chunk;
  if (b < shared_blocks)
    return decode_shared_work(b, blocks_per_chunk, shared_chunks_per_expert, ctx.sh.batch);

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

  if (ctx.sh.batch <= 8) {
    uint e = ctx.active_experts()[index];
    uint count = atomic_load_explicit(ctx.expert_counts + e, memory_order_relaxed);
    return WorkChunk{ctx.sh.num_shared + e, b % blocks_per_chunk, e * ctx.sh.batch, count, true};
  }

  auto& chunk = ctx.chunks()[index];
  return WorkChunk{chunk.expert, b % blocks_per_chunk, chunk.pair_start, chunk.count, true};
}

METAL_FUNC uint
steal_work(device atomic_uint* ctr, threadgroup float* tgm, uint initial, uint step, uint sg, uint lane) {
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0 && lane == 0)
    tgm[0] = as_type<float>(initial + atomic_fetch_add_explicit(ctr, step, memory_order_relaxed));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint next = as_type<uint>(tgm[0]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return next;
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
  uint shared_chunks = div_ceil(ctx.sh.batch, 32u);
  uint chunks = ctx.sh.num_shared * shared_chunks + ctx.routed_chunks();
  uint end = chunks * blocks;
  if (begin >= end)
    return;
  uint total = end - begin;
  uint step = total >= workers * 32u ? min(blocks, 4u) : 1u;
  uint initial = workers * step;
  for (uint base = begin + worker * step; base < end;) {
    uint stop = min(base + step, end);
    for (uint b = base; b < stop; ++b) {
      if (b != base)
        threadgroup_barrier(mem_flags::mem_threadgroup);
      f(decode_work_chunk(b, blocks, shared_chunks, ctx));
    }
    if (total <= initial)
      break;
    base = begin + steal_work(queue, ctx.tgm, initial, step, sg, lane);
  }
}

struct BatchSync {
  alignas(64) atomic_uint routing_done;
  alignas(64) atomic_uint offsets_ready;
  alignas(64) atomic_uint pairs_ready;
  alignas(64) atomic_uint hidden_ready;
  alignas(64) atomic_uint output_ready;
  alignas(64) atomic_uint gate_up_queue;
  alignas(64) atomic_uint down_queue;
  alignas(64) atomic_uint accum_cleared;
};
static_assert(sizeof(BatchSync) == 8 * 64);

METAL_FUNC device atomic_uint* hidden_blocks_done(MoeCtx ctx, WorkChunk w) {
  // The first token and slot identify the chunk even when several tokens selected the same expert.
  uint2 pair = w.token_slot(ctx.grouped_pairs, 0);
  return ctx.arrivals + ctx.sh.batch * 16 + sizeof(BatchSync) / sizeof(atomic_uint) + pair.x * ctx.sh.num_active() +
         pair.y;
}

METAL_FUNC void grid_publish(device atomic_uint* arrived) {
  atomic_fetch_add_explicit(arrived, 1u, memory_order_release, mem_flags::mem_device);
}

template <bool HAS_GRID_SYNC = false>
METAL_FUNC void grid_wait(device atomic_uint* arrived, uint producers, uint sg, uint lane) {
  if constexpr (HAS_GRID_SYNC) {
    if (sg == 0) {
      while (simd_broadcast_first(atomic_fetch_add_explicit(arrived, 0u, memory_order_relaxed)) < producers) {
        yield_simdgroup(1);
      }
      if (lane == 0)
        atomic_thread_fence(mem_flags::mem_device, memory_order_acquire, thread_scope_device);
    }
    threadgroup_barrier(mem_flags::mem_device);
    return;
  }
  if (sg == 0 && lane == 0) {
    while (atomic_fetch_add_explicit(arrived, 0u, memory_order_relaxed) < producers) {
    }
    atomic_thread_fence(mem_flags::mem_device, memory_order_acquire, thread_scope_device);
  }
  threadgroup_barrier(mem_flags::mem_device);
}

template <bool HAS_GRID_SYNC = false>
METAL_FUNC void simd_wait(device atomic_uint* count, uint producers, uint lane) {
  if constexpr (HAS_GRID_SYNC) {
    while (simd_broadcast_first(atomic_fetch_add_explicit(count, 0u, memory_order_relaxed)) < producers) {
      yield_simdgroup(1);
    }
    if (lane == 0)
      atomic_thread_fence(mem_flags::mem_device, memory_order_acquire, thread_scope_device);
    simdgroup_barrier(mem_flags::mem_device);
    return;
  }
  if (lane == 0) {
    while (atomic_fetch_add_explicit(count, 0u, memory_order_relaxed) < producers) {
    }
    atomic_thread_fence(mem_flags::mem_device, memory_order_acquire, thread_scope_device);
  }
  simdgroup_barrier(mem_flags::mem_device);
}

METAL_FUNC bool last_producer(device atomic_uint* count, uint producers, uint lane) {
  bool last = false;
  if (lane == 0) {
    last = atomic_fetch_add_explicit(count, 1u, memory_order_acq_rel, mem_flags::mem_device) + 1 == producers;
  }
  if (!simd_broadcast_first(uint(last)))
    return false;
  simdgroup_barrier(mem_flags::mem_device);
  return true;
}

// Each group enters this barrier once per dispatch. After its own increment it can only
// observe zero when the last group has arrived. The next dispatch starts with zero again.
template <bool HAS_GRID_SYNC = false>
METAL_FUNC void grid_barrier(device atomic_uint* arrivals, uint count, uint sg, uint lane) {
  threadgroup_barrier(mem_flags::mem_device);
  if constexpr (HAS_GRID_SYNC) {
    if (sg == 0) {
      bool last = false;
      if (lane == 0) {
        last = atomic_fetch_add_explicit(arrivals, 1u, memory_order_acq_rel, mem_flags::mem_device) + 1 == count;
        if (last)
          atomic_store_explicit(arrivals, 0u, memory_order_release, mem_flags::mem_device);
      }
      if (!simd_broadcast_first(uint(last))) {
        while (simd_broadcast_first(atomic_fetch_add_explicit(arrivals, 0u, memory_order_relaxed)) != 0u) {
          yield_simdgroup(1);
        }
        if (lane == 0)
          atomic_thread_fence(mem_flags::mem_device, memory_order_acquire, thread_scope_device);
      }
    }
    threadgroup_barrier(mem_flags::mem_device);
    return;
  }
  if (sg == 0 && lane == 0) {
    if (atomic_fetch_add_explicit(arrivals, 1u, memory_order_acq_rel, mem_flags::mem_device) + 1 == count) {
      atomic_store_explicit(arrivals, 0u, memory_order_release, mem_flags::mem_device);
    } else {
      while (atomic_fetch_add_explicit(arrivals, 0u, memory_order_relaxed) != 0u) {
      }
      atomic_thread_fence(mem_flags::mem_device, memory_order_acquire, thread_scope_device);
    }
  }
  threadgroup_barrier(mem_flags::mem_device);
}

// Keep 2-4 output rows per lane so every BypassL1L2 step maintains >=320 KiB in flight across the chip.
template <uint M, uint N, uint ROWS = (M == 1 ? 4u : 2u), typename XPtr, typename XBaseFn, typename EmitFn>
METAL_FUNC void u4_dot_rows(
    U4Slice mat,
    XPtr x,
    XBaseFn x_base,
    uint row_start,
    uint row_count,
    uint lane,
    EmitFn emit
) {
  using Input = U4Input<N>;
  using Weights = typename Input::Weights;
  auto weights = reinterpret_cast<const device Weights*>(mat.w);
  uint stride = mat.row_u32_stride / N;
  constexpr uint rows = ROWS;
  using Result = vec<float, rows>;

  // A short power-of-two row can share its SIMD group with independent rows.
  uint lanes = stride <= 32 && (stride & (stride - 1)) == 0 ? stride : 32u;
  uint groups = 32 / lanes, group = lane / lanes, k_lane = lane % lanes;
  if (group >= row_count)
    return;
  Input resident[M];
  if (stride == lanes) {
    UZU_UNROLL(full)
    for (uint t = 0; t < M; ++t)
      resident[t] = Input::load(x + x_base(t) + k_lane * N);
  }
  UZU_UNROLL(disable)
  for (uint r = 0; r < row_count; r += max(rows, groups)) {
    uint row = row_start + r + group;
    Result acc[M] = {};
    UZU_UNROLL(1)
    SPECIALIZED_STRIDED_FOR(uint, k, k_lane, 32u, stride) {
      Weights w[rows];
      UZU_UNROLL(full)
      for (uint j = 0; j < rows; ++j) {
        if (j * groups >= rows)
          break;
        w[j] = load_cache_control<CachePolicy::BypassL1L2>(weights + (row + j * groups) * stride + k);
      }
      Result scale, zp;
      mat.dequant_params<rows>(k * N / 8, row - group % rows, scale, zp);
      UZU_UNROLL(full)
      for (uint t = 0; t < M; ++t) {
        Input in = stride == lanes ? resident[t] : Input::load(x + x_base(t) + k * N);
        UZU_UNROLL(full)
        for (uint j = 0; j < rows; ++j) {
          if (j * groups >= rows)
            break;
          uint q = (group + j * groups) % rows;
          acc[t][j] = fma(scale[q], fma(-zp[q], in.sum, in.dot(w[j])), acc[t][j]);
        }
      }
    }
    UZU_UNROLL(full)
    for (uint t = 0; t < M; ++t) {
      Result v = acc[t];
      if (lanes == 32)
        v = simd_sum(v);
      else {
        UZU_UNROLL(full)
        for (uint step = 1; step < lanes; step *= 2)
          v += simd_shuffle_xor(v, step);
      }
      if (k_lane == 0) {
        UZU_UNROLL(full)
        for (uint j = 0; j < rows; ++j) {
          if (j * groups < rows)
            emit(t, row + j * groups, v[j]);
        }
      }
    }
  }
}

// Each SIMDgroup multiplies 16 output rows by 16 or 32 tokens, accumulating one scaled U4 group at a time.
template <uint PANELS, typename XPtr, typename InputRow, typename Store>
METAL_FUNC void project_u4_nax(
    MoeCtx ctx,
    WorkChunk w,
    U4Slice mat,
    XPtr input,
    uint row0,
    uint lane,
    InputRow input_row,
    Store store
) {
  ushort2 cell = lane_cell(lane);
  auto token_row = [&](uint p, uint h) { return p * 16 + cell.x + h * 8; };
  uint input_bases[PANELS][2], weight_rows[2];
  UZU_UNROLL(full)
  for (uint h = 0; h < 2; ++h) {
    weight_rows[h] = row0 + cell.x + h * 8;
    UZU_UNROLL(full)
    for (uint p = 0; p < PANELS; ++p) {
      auto pair = w.token_slot(ctx.grouped_pairs, min(token_row(p, h), w.chunk_m - 1));
      input_bases[p][h] = input_row(pair) * mat.row_u32_stride;
    }
  }

  Tile<16> sums[PANELS] = {};
  auto unpack = [](uint word) {
    uint4 pairs = (uint4(word) >> uint4(0, 4, 8, 12)) & 0x000f000fu;
    return as_type<F16x8>(pairs | 0x64006400u);
  };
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
    UZU_UNROLL(full)
    for (uint h = 0; h < 2; ++h) {
      uint row = weight_rows[h];
      uint z = mat.zp[g * (mat.out_dim / 2) + row / 2];
      origin[h] = as_type<half>(ushort(0x6400u | ((z >> ((row % 2) * 4)) & 15u)));
    }
    F16x8 b0[2], b1[2];
    UZU_UNROLL(full)
    for (uint k = 0; k < slices; ++k) {
      b0[k] = unpack(words[k * 2]) - origin[0];
      b1[k] = unpack(words[k * 2 + 1]) - origin[1];
    }
    float4 scale = float4(*reinterpret_cast<const device bfloat4*>(mat.s + g * mat.out_dim + row0 + cell.y * 4));
    UZU_UNROLL(full)
    for (uint p = 0; p < PANELS; ++p) {
      BF16x8 a0[2], a1[2];
      UZU_UNROLL(full)
      for (uint k = 0; k < slices; ++k) {
        uint pkt = g * 8 + k * 4 + cell.y;
        a0[k] = as_type<BF16x8>(input[input_bases[p][0] + pkt]);
        a1[k] = as_type<BF16x8>(input[input_bases[p][1] + pkt]);
      }
      Tile<16> product = {};
      UZU_UNROLL(full)
      for (uint k = 0; k < slices; ++k) {
        product = fgemm16x16x16(BF16x8(a0[k].lo, a1[k].lo), F16x8(b0[k].lo, b1[k].lo), product);
        product = fgemm16x16x16(BF16x8(a0[k].hi, a1[k].hi), F16x8(b0[k].hi, b1[k].hi), product);
      }
      sums[p].lo = fma(scale, product.lo, sums[p].lo);
      sums[p].hi = fma(scale, product.hi, sums[p].hi);
    }
  };
  if constexpr (PANELS == 1) {
    UZU_UNROLL(2)
    for (uint g = 0; g < mat.in_dim / 64; ++g)
      accumulate_group(g, 2);
  } else {
    UZU_UNROLL(1)
    for (uint g = 0; g < mat.in_dim / 64; ++g)
      accumulate_group(g, 2);
  }
  if (mat.in_dim % 64)
    accumulate_group(mat.in_dim / 64, 1);

  UZU_UNROLL(full)
  for (uint p = 0; p < PANELS; ++p) {
    UZU_UNROLL(full)
    for (uint h = 0; h < 2; ++h) {
      uint i = token_row(p, h);
      if (i < w.chunk_m)
        store(i, cell.y * 4, h ? sums[p].hi : sums[p].lo);
    }
  }
}

// Narrow Apple11+ NAX projection: multiplies 16 output rows by up to 8 tokens at 2x rate (16 cyc/op) via fgemm8x16x16.
template <typename XPtr, typename InputRow, typename Store>
METAL_FUNC void project_u4_nax_narrow(
    MoeCtx ctx,
    WorkChunk w,
    U4Slice mat,
    XPtr input,
    uint row0,
    uint lane,
    InputRow input_row,
    Store store
) {
  ushort2 cell = lane_cell(lane);
  uint weight_rows[2] = {row0 + cell.x, row0 + cell.x + 8};
  auto pair = w.token_slot(ctx.grouped_pairs, min(uint(cell.x), w.chunk_m - 1));
  uint input_base = input_row(pair) * mat.row_u32_stride;

  F32x4 sum = {};
  auto unpack = [](uint word) {
    uint4 pairs = (uint4(word) >> uint4(0, 4, 8, 12)) & 0x000f000fu;
    return as_type<F16x8>(pairs | 0x64006400u);
  };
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
    UZU_UNROLL(full)
    for (uint h = 0; h < 2; ++h) {
      uint row = weight_rows[h];
      uint z = mat.zp[g * (mat.out_dim / 2) + row / 2];
      origin[h] = as_type<half>(ushort(0x6400u | ((z >> ((row % 2) * 4)) & 15u)));
    }
    F16x8 b0[2], b1[2];
    UZU_UNROLL(full)
    for (uint k = 0; k < slices; ++k) {
      b0[k] = unpack(words[k * 2]) - origin[0];
      b1[k] = unpack(words[k * 2 + 1]) - origin[1];
    }
    float4 scale = float4(*reinterpret_cast<const device bfloat4*>(mat.s + g * mat.out_dim + row0 + cell.y * 4));
    BF16x8 a0[2];
    UZU_UNROLL(full)
    for (uint k = 0; k < slices; ++k) {
      uint pkt = g * 8 + k * 4 + cell.y;
      a0[k] = as_type<BF16x8>(input[input_base + pkt]);
    }
    F32x4 product = {};
    UZU_UNROLL(full)
    for (uint k = 0; k < slices; ++k) {
      product = fgemm8x16x16(a0[k].lo, F16x8(b0[k].lo, b1[k].lo), product);
      product = fgemm8x16x16(a0[k].hi, F16x8(b0[k].hi, b1[k].hi), product);
    }
    sum = fma(scale, product, sum);
  };
  UZU_UNROLL(2)
  for (uint g = 0; g < mat.in_dim / 64; ++g)
    accumulate_group(g, 2);
  if (mat.in_dim % 64)
    accumulate_group(mat.in_dim / 64, 1);

  if (cell.x < w.chunk_m)
    store(cell.x, cell.y * 4, sum);
}

// Scalar SIMD dot product directly over MoePrepareExperts 16-row tiles (4 K-lanes per output row).
template <uint M, typename XPtr, typename InputRow, typename Emit>
METAL_FUNC void project_u4_tiled_simd(
    U4Slice mat,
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
  auto unpack = [](uint word) {
    uint4 pairs = (uint4(word) >> uint4(0, 4, 8, 12)) & 0x000f000fu;
    return as_type<F16x8>(pairs | 0x64006400u);
  };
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
      uint z = mat.zp[g * (mat.out_dim / 2) + row / 2];
      origin[h] = as_type<half>(ushort(0x6400u | ((z >> ((row % 2) * 4)) & 15u)));
      scale[h] = float(mat.s[g * mat.out_dim + row]);
    }
    float2 prod[M] = {};
    UZU_UNROLL(full)
    for (uint k = 0; k < slices; ++k) {
      F16x8 b0 = unpack(words[k * 2]) - origin[0];
      F16x8 b1 = unpack(words[k * 2 + 1]) - origin[1];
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

template <MoeMatmul MATMUL, typename Projection>
METAL_FUNC void project_expert_block(WorkChunk w, Projection projection) {
  if constexpr (MATMUL == MoeMatmul::Mxu8x16x16) {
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
  if constexpr (MATMUL == MoeMatmul::SimdMat8x8x8) {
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
    if (Projection::uses_shared_output && i + 2 < w.chunk_m)
      threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

template <typename X, typename W>
METAL_FUNC void router_mma(X x, W w, uint pkt0, uint panels, uint lane, thread Tile<8> sums[2]) {
  auto elements = [](thread simdgroup_float8x8& m) -> thread float2& { return (thread float2&)m.thread_elements(); };
  ushort2 cell = lane_cell(lane);
  uint weight_pkt = pkt0 - cell.y + cell.x / 2;
  uint4 b0 = w(cell.y * 2, weight_pkt), b1 = w(cell.y * 2 + 1, weight_pkt);
  UZU_UNROLL(full)
  for (uint tp = 0; tp < 2; ++tp) {
    if (tp >= panels)
      break;
    uint4 a = x(tp * 8 + cell.x, pkt0);
    simdgroup_float8x8 tokens, experts, out;
    elements(out) = sums[tp];
    UZU_UNROLL(full)
    for (uint i = 0; i < 4; ++i) {
      elements(tokens) = float2(as_type<bfloat2>(a[i]));
      elements(experts) = float2(as_type<bfloat2>(b0[i])[cell.x % 2], as_type<bfloat2>(b1[i])[cell.x % 2]);
      simdgroup_multiply_accumulate(out, tokens, experts, out);
    }
    sums[tp] = elements(out);
  }
}

// Non-MXU batched projection: multiplies 16 output rows by up to 16 tokens using mixed-precision simdgroup 8x8 MMA.
template <typename XPtr, typename InputRow, typename Store>
METAL_FUNC void project_u4_simd8(
    MoeCtx ctx,
    WorkChunk w,
    U4Slice mat,
    XPtr input,
    uint row0,
    uint tok0,
    uint tok_count,
    uint lane,
    InputRow input_row,
    Store store
) {
  auto f32_elems = [](thread simdgroup_float8x8& m) -> thread float2& { return (thread float2&)m.thread_elements(); };
  auto f16_elems = [](thread simdgroup_half8x8& m) -> thread half2& { return (thread half2&)m.thread_elements(); };
  ushort2 cell = lane_cell(lane);
  uint panels = tok_count > 8 ? 2u : 1u;
  uint input_bases[2];
  UZU_UNROLL(full)
  for (uint tp = 0; tp < 2; ++tp) {
    uint ti = tok0 + min(tp * 8 + cell.x, tok_count - 1);
    input_bases[tp] = input_row(w.token_slot(ctx.grouped_pairs, ti)) * mat.row_u32_stride;
  }

  auto unpack_f16 = [](uint packed, half origin) {
    uint4 pairs = (uint4(packed) >> uint4(0, 8, 16, 24)) & 0x000000FFu;
    uint4 lo = (pairs & 0x0Fu) | 0x6400u;
    uint4 hi = ((pairs >> 4) & 0x0Fu) | 0x6400u;
    return as_type<F16x8>(lo | (hi << 16)) - origin;
  };

  Tile<8> sums[2][2] = {};
  auto accumulate_group = [&](uint g, uint slices) {
    half origin[2][2];
    float2 scale[2];
    UZU_UNROLL(full)
    for (uint r = 0; r < 2; ++r) {
      uint rb = row0 + r * 8;
      uint z = mat.zp[g * (mat.out_dim / 2) + rb / 2 + cell.y];
      origin[r][0] = as_type<half>(ushort(0x6400u | (z & 15u)));
      origin[r][1] = as_type<half>(ushort(0x6400u | ((z >> 4) & 15u)));
      scale[r] = float2(*reinterpret_cast<const device bfloat2*>(mat.s + g * mat.out_dim + rb + cell.y * 2));
    }
    Tile<8> prods[2][2] = {};
    UZU_UNROLL(full)
    for (uint s = 0; s < slices; ++s) {
      uint pkt_base = g * 8 + s * 4;
      uint4 a[2];
      UZU_UNROLL(full)
      for (uint tp = 0; tp < 2; ++tp) {
        if (tp < panels)
          a[tp] = input[input_bases[tp] + pkt_base + cell.y];
      }
      uint weight_pkt = pkt_base + cell.x / 2;
      UZU_UNROLL(full)
      for (uint r = 0; r < 2; ++r) {
        uint rb = row0 + r * 8;
        uint w0 = mat.w[(rb + cell.y * 2) * mat.row_u32_stride + weight_pkt];
        uint w1 = mat.w[(rb + cell.y * 2 + 1) * mat.row_u32_stride + weight_pkt];
        uint4 b0 = as_type<uint4>(unpack_f16(w0, origin[r][0]));
        uint4 b1 = as_type<uint4>(unpack_f16(w1, origin[r][1]));
        UZU_UNROLL(full)
        for (uint tp = 0; tp < 2; ++tp) {
          if (tp >= panels)
            break;
          simdgroup_half8x8 tokens, experts;
          simdgroup_float8x8 out;
          f32_elems(out) = prods[r][tp];
          UZU_UNROLL(full)
          for (uint i = 0; i < 4; ++i) {
            f16_elems(tokens) = half2(as_type<bfloat2>(a[tp][i]));
            f16_elems(experts) = half2(as_type<half2>(b0[i])[cell.x % 2], as_type<half2>(b1[i])[cell.x % 2]);
            simdgroup_multiply_accumulate(out, tokens, experts, out);
          }
          prods[r][tp] = f32_elems(out);
        }
      }
    }
    UZU_UNROLL(full)
    for (uint r = 0; r < 2; ++r) {
      UZU_UNROLL(full)
      for (uint tp = 0; tp < 2; ++tp) {
        if (tp < panels)
          sums[r][tp] = fma(scale[r], prods[r][tp], sums[r][tp]);
      }
    }
  };
  UZU_UNROLL(1)
  for (uint g = 0; g < mat.in_dim / 64; ++g)
    accumulate_group(g, 2);
  if (mat.in_dim % 64)
    accumulate_group(mat.in_dim / 64, 1);

  UZU_UNROLL(full)
  for (uint tp = 0; tp < 2; ++tp) {
    uint t_rel = tp * 8 + cell.x;
    if (tp < panels && t_rel < tok_count) {
      UZU_UNROLL(full)
      for (uint r = 0; r < 2; ++r)
        store(t_rel, r * 8 + cell.y * 2, sums[r][tp]);
    }
  }
}

// Hoist all loads for the slice window ahead of unbroken fgemm16x16x16s (2-fgemm bursts run ~1.8x slower on M5).
template <typename X, typename W>
METAL_FUNC void router_mma(X x, W w, uint pkt0, uint panels, uint lane, thread Tile<16> sums[2]) {
  ushort2 cell = lane_cell(lane);
  BF16x8 b[2][2], a[2][2][2];
  UZU_UNROLL(full)
  for (uint s = 0; s < 2; ++s) {
    uint pkt = pkt0 + s * 4u;
    UZU_UNROLL(full)
    for (uint h = 0; h < 2; ++h)
      b[s][h] = as_type<BF16x8>(w(cell.x + h * 8, pkt));
    UZU_UNROLL(full)
    for (uint tp = 0; tp < 2; ++tp) {
      if (tp >= panels)
        break;
      UZU_UNROLL(full)
      for (uint h = 0; h < 2; ++h)
        a[tp][s][h] = as_type<BF16x8>(x(tp * 16 + cell.x + h * 8, pkt));
    }
  }
  UZU_UNROLL(full)
  for (uint s = 0; s < 2; ++s) {
    UZU_UNROLL(full)
    for (uint tp = 0; tp < 2; ++tp) {
      if (tp >= panels)
        break;
      sums[tp] = fgemm16x16x16(BF16x8(a[tp][s][0].lo, a[tp][s][1].lo), BF16x8(b[s][0].lo, b[s][1].lo), sums[tp]);
      sums[tp] = fgemm16x16x16(BF16x8(a[tp][s][0].hi, a[tp][s][1].hi), BF16x8(b[s][0].hi, b[s][1].hi), sums[tp]);
    }
  }
}

// Logits that the K parts of a split router add up start zeroed. A router in one part stores its logits.
METAL_FUNC void write_router_logit(MoeCtx ctx, uint expert, uint token, float value, bool accumulate) {
  uint index = token * ctx.sh.num_routed + expert;
  if (accumulate)
    atomic_fetch_add_explicit(ctx.logits + index, value, memory_order_relaxed);
  else
    atomic_store_explicit(ctx.logits + index, value, memory_order_relaxed);
}

METAL_FUNC float shared_gate_logit(MoeCtx ctx, uint token, uint lane) {
  auto x_pkts = ctx.input_pkts + size_t(token) * (ctx.sh.model_dim / 8u);
  if (ctx.sh.bf16_shared_gate) {
    // A BF16 gate is not rotated: undo the input Hadamard-32 (normalized WHT-32, then sign flip).
    auto x = reinterpret_cast<const device bfloat*>(x_pkts);
    auto w = reinterpret_cast<const device bfloat*>(ctx.w->gate_weights);
    float sum = 0.0f;
    for (uint k = lane; k < ctx.sh.model_dim; k += 32u) {
      float v = float(x[k]);
      hadamard::simdgroup_transform<1, 32>(ushort(lane), &v);
      sum += v * float(ctx.w->gate_input_signs[k]) * float(w[k]);
    }
    return simd_sum(sum);
  }
  auto w_pkts = reinterpret_cast<const device uint4*>(ctx.w->gate_weights);
  // Each uint4 holds 32 4-bit weights (half of one 64-element quantization group).
  // 32 lanes process 1024 weights per iteration (2 iterations for model_dim=2048).
  uint num_pkts = ctx.sh.model_dim / 32u;
  float sum = 0.0f;
  for (uint p = lane; p < num_pkts; p += 32u) {
    uint g = p / 2u;
    uint4 w = w_pkts[p];
    float scale = float(ctx.w->gate_scales[g * 4u]);
    float zp128 = 128.0f + float(ctx.w->gate_zero_points[g * 2u] & 15u);
    float d = 0.0f;
    float xs = 0.0f;
    UZU_UNROLL(full)
    for (uint j = 0; j < 4; ++j) {
      uint4 x = x_pkts[p * 4u + j];
      d += dot_packet(x, as_type<uint4>(unpack_u4_to_bf16_plus128(w[j])));
      bfloat4 lo = as_type<bfloat4>(x.xy);
      bfloat4 hi = as_type<bfloat4>(x.zw);
      xs += float(lo[0]) + float(lo[1]) + float(lo[2]) + float(lo[3]) + float(hi[0]) + float(hi[1]) + float(hi[2]) +
            float(hi[3]);
    }
    sum += (d - zp128 * xs) * scale;
  }
  return simd_sum(sum);
}

template <uint REGS, typename RecordFn>
METAL_FUNC void route_token_reg(
    MoeCtx ctx,
    device atomic_float* routed_logits,
    bool bias_gating,
    uint lane,
    RecordFn record_winner
) {
  const MoeRoutingMode mode = ctx.sh.routing_mode;
  float held[REGS];
  UZU_UNROLL(full)
  for (uint i = 0; i < REGS; ++i) {
    uint e = i * 32 + lane;
    bool present = e < ctx.sh.num_routed;
    float score = present ? atomic_load_explicit(routed_logits + e, memory_order_relaxed) : -INFINITY;
    if (present && mode != MoeRoutingMode::Softmax) {
      score = sigmoid(score);
      if (bias_gating)
        score += ctx.w->expert_bias[e];
    }
    held[i] = score;
  }

  for (uint rank = 0; rank < ctx.sh.num_routed_active; ++rank) {
    Logit best = Logit::LOWEST;
    UZU_UNROLL(full)
    for (uint i = 0; i < REGS; ++i)
      best = held[i] > best.value ? Logit{held[i], i * 32 + lane} : best;
    Logit winner = SimdReduceMaxLogit::simd_reduce(best);
    UZU_UNROLL(full)
    for (uint i = 0; i < REGS; ++i)
      held[i] = i * 32 + lane == winner.index ? -INFINITY : held[i];
    record_winner(rank, winner);
  }
}

METAL_FUNC void record_routed_pair(MoeCtx ctx, uint token, uint slot, uint expert) {
  if (!ctx.sh.group_routes)
    return;
  uint pos = atomic_fetch_add_explicit(ctx.expert_counts + expert, 1u, memory_order_relaxed);
  if (ctx.sh.batch <= 8) {
    // An expert can occur once per token, so its entire decode chunk fits in a batch-sized row.
    ctx.grouped_pairs[expert * ctx.sh.batch + pos] = (token << 8) | slot;
    if (pos == 0) {
      uint index = atomic_fetch_add_explicit(ctx.active_expert_count(), 1u, memory_order_relaxed);
      ctx.active_experts()[index] = expert;
    }
  }
}

// <=512 experts stay in registers (8 regs for <=256, 16 for <=512); larger routers scan L2 in-place.
METAL_FUNC void route_token(MoeCtx ctx, uint token, uint lane) {
  auto routed_logits = ctx.logits + token * ctx.sh.num_routed;
  const MoeRoutingMode mode = ctx.sh.routing_mode;
  const bool bias_gating = mode == MoeRoutingMode::SigmoidBiasGating || mode == MoeRoutingMode::SigmoidBiasBoth;

  auto ids = ctx.expert_ids + token * ctx.sh.num_active();
  auto scores = ctx.expert_scores + token * ctx.sh.num_active();
  if (ctx.sh.num_shared > 0 && !ctx.sh.has_shared_gate) {
    SPECIALIZED_STRIDED_FOR(uint, s, lane, 32u, ctx.sh.num_shared) {
      ids[s] = s;
      scores[s] = 1.0f;
    }
  }

  auto to_weight = [&](uint index, float key, float max_score) {
    if (mode == MoeRoutingMode::Softmax)
      return exp(key - max_score);
    if (mode == MoeRoutingMode::SigmoidBiasWeights)
      return key + ctx.w->expert_bias[index];
    return key;
  };

  uint winner_id = 0;
  float winner_key = -INFINITY;
  float max_score = -INFINITY;
  float weight_sum = 0.0f;
  auto record_winner = [&](uint rank, Logit winner) {
    if (mode == MoeRoutingMode::SigmoidBiasGating) {
      float logit = lane == 0 ? atomic_load_explicit(routed_logits + winner.index, memory_order_relaxed) : 0.0f;
      winner.value = sigmoid(simd_broadcast_first(logit));
    }
    if (ctx.sh.num_routed_active <= 32) {
      if (lane == rank) {
        winner_id = winner.index;
        winner_key = winner.value;
      }
      return;
    }
    if (rank == 0)
      max_score = winner.value;
    if (lane == 0) {
      ids[ctx.sh.num_shared + rank] = ctx.sh.num_shared + winner.index;
      float weight = to_weight(winner.index, winner.value, max_score);
      scores[ctx.sh.num_shared + rank] = weight;
      weight_sum += weight;
      record_routed_pair(ctx, token, ctx.sh.num_shared + rank, winner.index);
    }
  };

  if (ctx.sh.num_routed <= 256) {
    route_token_reg<8>(ctx, routed_logits, bias_gating, lane, record_winner);
  } else if (ctx.sh.num_routed <= 512) {
    route_token_reg<16>(ctx, routed_logits, bias_gating, lane, record_winner);
  } else {
    for (uint rank = 0; rank < ctx.sh.num_routed_active; ++rank) {
      Logit best = Logit::LOWEST;
      for (uint e = lane; e < ctx.sh.num_routed; e += 32) {
        float key = atomic_load_explicit(routed_logits + e, memory_order_relaxed);
        if (mode != MoeRoutingMode::Softmax && key != -INFINITY) {
          key = sigmoid(key);
          if (bias_gating)
            key += ctx.w->expert_bias[e];
        }
        best = key > best.value ? Logit{key, e} : best;
      }
      Logit winner = SimdReduceMaxLogit::simd_reduce(best);
      record_winner(rank, winner);
      if (lane == 0)
        atomic_store_explicit(routed_logits + winner.index, -INFINITY, memory_order_relaxed);
      simdgroup_barrier(mem_flags::mem_device);
    }
  }

  if (ctx.sh.num_routed_active <= 32) {
    float top_score = simd_broadcast_first(winner_key);
    float weight = lane < ctx.sh.num_routed_active ? to_weight(winner_id, winner_key, top_score) : 0.0f;
    float denom = simd_sum(weight) + (mode == MoeRoutingMode::Softmax ? 0.0f : 1e-6f);
    if (lane < ctx.sh.num_routed_active) {
      ids[ctx.sh.num_shared + lane] = ctx.sh.num_shared + winner_id;
      scores[ctx.sh.num_shared + lane] = (weight / denom) * ctx.sh.weight_scale;
      record_routed_pair(ctx, token, ctx.sh.num_shared + lane, winner_id);
    }
  } else {
    simdgroup_barrier(mem_flags::mem_device);
    float denom = simd_broadcast_first(weight_sum) + (mode == MoeRoutingMode::Softmax ? 0.0f : 1e-6f);
    float scale = ctx.sh.weight_scale / denom;
    for (uint slot = lane; slot < ctx.sh.num_routed_active; slot += 32)
      scores[ctx.sh.num_shared + slot] *= scale;
  }
}

struct GateUpBlock {
  MoeCtx ctx;
  uint expert, h_block, sg, lane;
  static constant constexpr bool uses_shared_output = true;

  METAL_FUNC uint first_row() const { return (sg / 2) * ctx.sh.hidden_dim + h_block + (sg % 2) * 16; }

  METAL_FUNC void activate(uint i, uint2 pair) const {
    auto up = ctx.tgm + i * 64 + lane;
    float u = up[0];
    hadamard::simdgroup_transform<1, 32>(ushort(lane), &u);
    u *= float(ctx.w->up_output_signs[h_block + lane]);

    float g = up[32];
    hadamard::simdgroup_transform<1, 32>(ushort(lane), &g);
    g *= float(ctx.w->up_output_signs[ctx.sh.hidden_dim + h_block + lane]);

    // Fuse down_projection's input Hadamard-32 (sign flip, then normalized WHT-32) before storing BF16.
    float h = ctx.sh.activation.apply(u, g);
    h *= float(ctx.w->down_input_signs[h_block + lane]);
    hadamard::simdgroup_transform<1, 32>(ushort(lane), &h);

    ctx.hidden_output[(size_t(pair.x) * ctx.sh.num_active() + pair.y) * ctx.sh.hidden_dim + h_block + lane] = bfloat(h);
  }

  template <uint M>
  METAL_FUNC void dot(const thread uint2 (&pairs)[M]) const {
    uint row_start = first_row();
    threadgroup float* tgm_dst = ctx.tgm + sg * 16;

    U4Slice mat = ctx.up_expert(expert);
    auto emit = [&](uint t, uint row, float v) { tgm_dst[t * 64 + row - row_start] = v; };
    if (ctx.sh.tiled_weights) {
      project_u4_tiled_simd<M>(mat, ctx.input_pkts, pairs, row_start, lane, [](uint2 p) { return p.x; }, emit);
    } else {
      auto x_base = [&](uint t) { return pairs[t].x * (ctx.sh.model_dim / 8u); };
      u4_dot_rows<M, 4>(mat, ctx.input_pkts, x_base, row_start, 16, lane, emit);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < M)
      activate(sg, pairs[sg]);
  }

  template <uint PANELS>
  METAL_FUNC void matrix(WorkChunk w) const {
    project_u4_nax<PANELS>(
        ctx,
        w,
        ctx.up_expert(expert),
        ctx.input_pkts,
        first_row(),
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

  METAL_FUNC void matrix_narrow(WorkChunk w) const {
    project_u4_nax_narrow(
        ctx,
        w,
        ctx.up_expert(expert),
        ctx.input_pkts,
        first_row(),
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
    for (uint tok0 = 0; tok0 < w.chunk_m; tok0 += 16) {
      uint tok_count = min(16u, w.chunk_m - tok0);
      project_u4_simd8(
          ctx,
          w,
          ctx.up_expert(expert),
          ctx.input_pkts,
          first_row(),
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
    uint lane
) {
  const MoeShape sh = ctx.sh;
  const bool biased = sh.routing_mode != MoeRoutingMode::Softmax && sh.routing_mode != MoeRoutingMode::Sigmoid;
  // Only the tiled/MXU path is known to find a weight it loaded past the caches in the system cache afterwards.
  const bool shared = TILED_READ_AHEAD && sh.num_shared > 0;
  if (!biased && !shared)
    return;

  uint kept = 0;
  if (biased && reader == 0) {
    for (uint e = sg * 32 + lane; e < sh.num_routed; e += simdgroups * 32)
      kept ^= as_type<uint>(ctx.w->expert_bias[e]);
  }
  if (shared) {
    if (sg == 0 && lane == 0) {
      while (atomic_fetch_add_explicit(router_arrivals, 0u, memory_order_relaxed) < router_producers / 2) {
      }
    }
    threadgroup_barrier(mem_flags::mem_none);
    constexpr uint BURST = 8;
    uint up_blocks = sh.num_shared * (2 * sh.hidden_dim) * (sh.model_dim / 2) / 512;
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
    uint lane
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
        uint4 w = load_cache_control<CachePolicy::Cached>(
            ctx.router_weight_pkts() + (k / 8) * rows + expert * packets + lane
        );
        UZU_UNROLL(full)
        for (uint t = 0; t < sh.batch; ++t) {
          auto x = ctx.input_pkts + t * (sh.model_dim / 8) + k / 8 + lane;
          sum[t] += dot_packet(*x, w);
        }
      }
    };
    if (sh.batch == 1) {
      UZU_UNROLL(16)
      for (uint k = 0; k < sh.model_dim; k += 256)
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
  if (sg < sh.batch && last_producer(ctx.arrivals + sg * 16, row_groups, lane)) {
    route_token(ctx, sg, lane);
    simdgroup_barrier(mem_flags::mem_device);
    if (lane == 0)
      grid_publish(ready);
  }
}

template <uint SIDE>
METAL_FUNC void route_matrix_batch(
    MoeCtx ctx,
    device BatchSync& sync,
    RouterSchedule rs,
    uint worker,
    uint sg,
    uint lane
) {
  MoeShape sh = ctx.sh;
  uint panels = sh.batch > SIDE ? 2u : 1u;
  uint row_groups = div_ceil(rs.row_tiles, 4u);
  uint expected = rs.row_tiles * rs.k_splits;
  ushort2 cell = lane_cell(lane);

  // Each SIMDgroup owns a matrix tile. Split its K axis only to fill idle cores.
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
      atomic_fetch_add_explicit(ctx.arrivals + tok_tile * 16, 1u, memory_order_release, mem_flags::mem_device);
  }

  uint groups = div_ceil(sh.batch, 4u), groups_per_tile = panels * SIDE / 4;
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
      if (sh.batch <= 8) {
        simdgroup_barrier(mem_flags::mem_device);
        if (lane == 0)
          grid_publish(&sync.pairs_ready);
      }
    }
  }
}

// routed_work holds one CSR base per expert, the total chunk count, then the chunk list.
METAL_FUNC void group_routed_experts(
    MoeCtx ctx,
    device BatchSync& sync,
    uint participants,
    uint simdgroups,
    uint rank,
    uint sg,
    uint lane
) {
  const MoeShape sh = ctx.sh;
  auto counts = ctx.expert_counts;
  auto offsets = ctx.offsets();
  auto chunks = ctx.chunks();

  uint total_routed_pairs = sh.batch * sh.num_routed_active;
  uint tid = (rank * simdgroups + sg) * 32 + lane;
  uint stride = participants * simdgroups * 32;

  threadgroup_barrier(mem_flags::mem_device);
  if (sg == 0 && last_producer(&sync.routing_done, participants, lane)) {
    uint running_toks = 0, running_chunks = 0;
    for (uint base = 0; base < sh.num_routed; base += 32) {
      uint e = base + lane;
      uint c = e < sh.num_routed ? atomic_load_explicit(counts + e, memory_order_relaxed) : 0u;
      uint ch = div_ceil(c, 32u);
      uint pref_toks = running_toks + simd_prefix_exclusive_sum(c);
      uint pref_chunks = running_chunks + simd_prefix_exclusive_sum(ch);
      if (e < sh.num_routed)
        offsets[e] = pref_toks;
      for (uint i = 0; i < ch; ++i) {
        chunks[pref_chunks + i] = RoutedChunk{sh.num_shared + e, pref_toks + i * 32u, min(32u, c - i * 32u)};
      }
      running_toks += simd_sum(c);
      running_chunks += simd_sum(ch);
    }
    if (lane == 0)
      offsets[sh.num_routed] = running_chunks;
    simdgroup_barrier(mem_flags::mem_device);
    if (lane == 0)
      grid_publish(&sync.offsets_ready);
  }
  grid_wait(&sync.offsets_ready, 1, sg, lane);

  for (uint idx = tid; idx < total_routed_pairs; idx += stride) {
    uint token = idx / sh.num_routed_active;
    uint slot = sh.num_shared + idx % sh.num_routed_active;
    uint e = ctx.expert_ids[token * sh.num_active() + slot] - sh.num_shared;
    uint pos = offsets[e] + atomic_fetch_sub_explicit(counts + e, 1u, memory_order_relaxed) - 1u;
    ctx.grouped_pairs[pos] = (token << 8) | slot;
  }
  threadgroup_barrier(mem_flags::mem_device);
  if (sg == 0 && lane == 0)
    grid_publish(&sync.pairs_ready);
}

METAL_FUNC void finish_down_output_block(MoeCtx ctx, float v, size_t idx, uint col, uint lane) {
  hadamard::simdgroup_transform<1, 32>(ushort(lane), &v);
  v *= float(ctx.w->down_output_signs[col]);
  ctx.output[idx] = bfloat(v);
}

struct DownBlock {
  MoeCtx ctx;
  uint expert, row_start, row_count, lane;
  static constant constexpr bool uses_shared_output = false;

  template <uint M>
  METAL_FUNC void dot(const thread uint2 (&pairs)[M]) const {
    if (row_start >= ctx.sh.model_dim)
      return;
    U4Slice mat = ctx.down_expert(expert);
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
      project_u4_tiled_simd<M>(mat, ctx.hidden_pkts(), pairs, row_start, lane, hidden_row, emit);
    } else {
      uint input_stride = ctx.sh.hidden_dim / 8u;
      auto x_base = [&](uint t) { return (pairs[t].x * ctx.sh.num_active() + pairs[t].y) * input_stride; };
      u4_dot_rows<M, 4>(mat, ctx.hidden_pkts(), x_base, row_start, row_count, lane, emit);
    }
  }

  template <uint PANELS>
  METAL_FUNC void matrix(WorkChunk w) const {
    if (row_start >= ctx.sh.model_dim)
      return;
    auto hidden_row = [&](uint2 pair) { return pair.x * ctx.sh.num_active() + pair.y; };
    project_u4_nax<PANELS>(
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

  METAL_FUNC void matrix_narrow(WorkChunk w) const {
    if (row_start >= ctx.sh.model_dim)
      return;
    auto hidden_row = [&](uint2 pair) { return pair.x * ctx.sh.num_active() + pair.y; };
    project_u4_nax_narrow(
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
      project_u4_simd8(
          ctx,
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

template <MoeMatmul MATMUL>
METAL_FUNC void down_resident_block(MoeCtx ctx, uint expert, uint slot, uint block, uint sg, uint lane) {
  U4Slice mat = ctx.down_expert(expert);
  uint base = block * 32;
  auto out = ctx.tgm + sg * 32;
  float score = ctx.expert_scores[slot];
  if constexpr (MATMUL == MoeMatmul::Mxu8x16x16) {
    WorkChunk single{slot, block, slot, 1, false};
    for (uint r = 0; r < 32; r += 16)
      project_u4_nax_narrow(
          ctx,
          single,
          mat,
          ctx.hidden_pkts(),
          base + r,
          lane,
          [&](uint2 pair) { return pair.y; },
          [&](uint, uint col, float4 v) { *reinterpret_cast<threadgroup float4*>(out + r + col) = v * score; }
      );
  } else if constexpr (MATMUL == MoeMatmul::Mxu16x16x16) {
    WorkChunk single{slot, block, slot, 1, false};
    for (uint r = 0; r < 32; r += 16)
      project_u4_nax<1>(
          ctx,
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
      project_u4_tiled_simd<1>(mat, ctx.hidden_pkts(), pairs, base + r, lane, [](uint2 p) { return p.y; }, emit);
  } else {
    auto x_base = [&](uint) { return slot * mat.row_u32_stride; };
    auto emit = [&](uint, uint row, float value) { out[row - base] = value * score; };
    u4_dot_rows<1, 4>(mat, ctx.hidden_pkts(), x_base, base, 32, lane, emit);
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  // Every slot stores a row of its own and the last to arrive adds them in slot order: nothing has to start
  // zeroed and the sum does not depend on the order of arrival.
  atomic_store_explicit(ctx.down_accum + slot * mat.out_dim + base + lane, out[lane], memory_order_relaxed);
  simdgroup_barrier(mem_flags::mem_device);
  if (last_producer(ctx.arrivals + (2 + ctx.sh.num_active()) * 16 + block, ctx.sh.num_active(), lane)) {
    float sum = 0;
    UZU_UNROLL(16)
    for (uint s = 0; s < ctx.sh.num_active(); ++s)
      sum += atomic_load_explicit(ctx.down_accum + s * mat.out_dim + base + lane, memory_order_relaxed);
    finish_down_output_block(ctx, sum, base + lane, base + lane, lane);
  }
}

// The batched down projection adds into one accumulator row per token. Every threadgroup clears its share when the
// kernel starts, long before the first addition, which waits for all of them.
METAL_FUNC void clear_down_accum(
    MoeCtx ctx,
    device BatchSync& sync,
    uint workers,
    uint simdgroups,
    uint worker,
    uint sg,
    uint lane
) {
  uint blocks = ctx.sh.batch * (ctx.sh.model_dim / 32u);
  for (uint block = worker * simdgroups + sg; block < blocks; block += workers * simdgroups)
    atomic_store_explicit(ctx.down_accum + size_t(block) * 32 + lane, 0.0f, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_device);
  if (sg == 0 && lane == 0)
    grid_publish(&sync.accum_cleared);
}

template <MoeMatmul MATMUL, bool HAS_GRID_SYNC>
METAL_FUNC void run_down_projection(
    MoeCtx ctx,
    device BatchSync& sync,
    uint workers,
    uint simdgroups,
    uint worker,
    uint sg,
    uint lane
) {
  const MoeShape sh = ctx.sh;
  grid_wait<HAS_GRID_SYNC>(&sync.accum_cleared, workers, sg, lane);
  // DownBlock does not use threadgroup memory, so SIMDgroups steal 16-row tiles independently without TG barriers.
  uint n_tiles = div_ceil(sh.model_dim, 16u);
  uint shared_chunks = div_ceil(sh.batch, 32u);
  uint chunks = sh.num_shared * shared_chunks + ctx.routed_chunks();
  uint end = chunks * n_tiles;
  uint total_sgs = workers * simdgroups;
  uint sg_id = worker * simdgroups + sg;
  uint step = clamp(end / (total_sgs * 8u), 1u, min(n_tiles, 4u));
  uint initial = total_sgs * step;
  device atomic_uint* ready = nullptr;
  for (uint base = sg_id * step; base < end;) {
    uint stop = min(base + step, end);
    for (uint b = base; b < stop; ++b) {
      WorkChunk w = decode_work_chunk(b, n_tiles, shared_chunks, ctx);
      if (sh.batch <= 8) {
        auto count = hidden_blocks_done(ctx, w);
        if (count != ready) {
          simd_wait<HAS_GRID_SYNC>(count, sh.hidden_blocks(), lane);
          ready = count;
        }
      }
      project_expert_block<MATMUL>(w, DownBlock{ctx, w.expert, w.block_idx * 16u, 16, lane});
    }
    if (end <= initial)
      break;
    uint next = 0;
    if (lane == 0)
      next = initial + atomic_fetch_add_explicit(&sync.down_queue, step, memory_order_relaxed);
    base = simd_broadcast_first(next);
  }

  grid_barrier<HAS_GRID_SYNC>(&sync.output_ready, workers, sg, lane);

  uint model_blocks = sh.model_dim / 32u;
  uint total_out_blocks = sh.batch * model_blocks;
  for (uint blk = worker * simdgroups + sg; blk < total_out_blocks; blk += workers * simdgroups) {
    uint token = blk / model_blocks;
    uint col = (blk % model_blocks) * 32u + lane;
    size_t idx = size_t(token) * sh.model_dim + col;
    finish_down_output_block(ctx, atomic_load_explicit(ctx.down_accum + idx, memory_order_relaxed), idx, col, lane);
  }
}

template <MoeMatmul MATMUL, bool HAS_GRID_SYNC>
METAL_FUNC void decode_token(MoeCtx ctx, uint workers, uint simdgroups, uint worker, uint simdgroup, uint lane) {
  const MoeShape sh = ctx.sh;
  uint active = sh.num_active();
  uint hidden_blocks = sh.hidden_blocks();
  uint route_workers = min(workers, div_ceil(sh.num_routed, 4u) + (sh.has_shared_gate ? 1u : 0u));
  uint readers = workers - route_workers;
  if (worker >= route_workers)
    read_ahead<MATMUL != MoeMatmul::SimdMat8x8x8>(
        ctx,
        ctx.arrivals,
        route_workers,
        worker - route_workers,
        readers,
        simdgroups,
        simdgroup,
        lane
    );
  route_small_batch(ctx, ctx.arrivals + 16, workers, worker, simdgroup, lane);
  grid_wait<HAS_GRID_SYNC>(ctx.arrivals + 16, 1, simdgroup, lane);

  uint total_up = active * hidden_blocks;
  for (uint b = worker; b < total_up; b += workers) {
    uint slot = b / hidden_blocks;
    project_expert_block<MATMUL>(
        WorkChunk{slot, 0, slot, 1, false},
        GateUpBlock{ctx, ctx.expert_ids[slot], (b % hidden_blocks) * 32u, simdgroup, lane}
    );
    threadgroup_barrier(mem_flags::mem_device);
    if (simdgroup == 0 && lane == 0)
      grid_publish(ctx.arrivals + (2 + slot) * 16);
    if (b + workers < total_up)
      threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // The threadgroups that run out of up blocks first take the first slots, whose up blocks finish first.
  uint down_worker = (worker + workers - total_up % workers) % workers;
  uint total_sgs = workers * simdgroups;
  uint model_blocks = sh.model_dim / 32u;
  uint total_down = active * model_blocks;
  uint ready_slot = ~0u;
  for (uint d = down_worker * simdgroups + simdgroup; d < total_down; d += total_sgs) {
    uint slot = d / model_blocks;
    if (slot != ready_slot) {
      simd_wait<HAS_GRID_SYNC>(ctx.arrivals + (2 + slot) * 16, hidden_blocks, lane);
      ready_slot = slot;
    }
    uint block = (d % model_blocks + slot * 7u) % model_blocks;
    down_resident_block<MATMUL>(ctx, ctx.expert_ids[slot], slot, block, simdgroup, lane);
  }
}

#define MOE_SIMDGROUPS 4

// `router_weights` are packed in 256-column stripes. `up_weights` [E, 2*H, K/2] and `down_weights`
// [E, K, H/2] use IntSpec(4-bit, group_size=64, asymmetric, output_input) + Hadamard-32 input_output.
// MXU devices read the 16-row weight tiles produced by MoePrepareExperts.
template <uzu::moe::MoeMatmul MATMUL, bool HAS_GRID_SYNC>
AUTOVARIANTS(
    MATMUL,
    if batch_dim <= 4 {
      MoeMatmul::Simd
    } else if !context.supports_mxu {
      MoeMatmul::SimdMat8x8x8
    } else if context.supports_mxu_narrow_tile_sizes {
      MoeMatmul::Mxu8x16x16
    } else {
      MoeMatmul::Mxu16x16x16
    },
    MoeMatmul::Simd,
    MoeMatmul::SimdMat8x8x8,
    MoeMatmul::Mxu16x16x16,
    MoeMatmul::Mxu8x16x16
)
AUTOVARIANTS(HAS_GRID_SYNC, context.supports_simdgroup_parallel_forward_progress, false, true)
PERSISTENT
KERNEL(Moe)(
    const device bfloat* input,
    const constant uzu::moe::MoeWeights& weights,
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
    const bool bf16_shared_gate SPECIALIZE,
    const bool has_router_bias SPECIALIZE,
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
    const uint workers AUTOSPECIALIZE(
        if batch_dim == 1 && context.supports_simdgroup_parallel_forward_progress && context.gpu_core_count <= 16 {
          8 * context.gpu_core_count
        } else if context.supports_dynamic_caching {
          4 * context.gpu_core_count
        } else {
          3 * context.gpu_core_count
        }
    ),
    const bool group_routes SPECIALIZE,
    const uint router_parts SPECIALIZE,
    const bool tiled_weights AUTOSPECIALIZE(context.supports_mxu),
    threadgroup float* tgm THREADGROUP(MATMUL.tgm_floats(batch_dim)),
    uint worker GROUPS(workers),
    uint lane THREADS(METAL_SIMD_SIZE),
    uint simdgroup THREADS(MOE_SIMDGROUPS)
) {
  constexpr uint MATRIX_SIDE = matrix_side(MATMUL);
  // `counters` arrives zeroed: one selection count per routed expert and the count of selected experts, the logits
  // of a split router, then the arrival counters on cache lines of their own.
  const size_t count_words = (num_routed_total_experts + 1 + 15) / 16 * 16;
  const size_t split_logit_words = router_parts > 1 ? (batch_dim * num_routed_total_experts + 15) / 16 * 16 : 0;
  device atomic_uint* arrivals = counters + count_words + split_logit_words;
  MoeCtx ctx{
      reinterpret_cast<const device uint4*>(input),
      &weights,
      router_parts > 1 ? reinterpret_cast<device atomic_float*>(counters + count_words) : scratch.logits,
      arrivals,
      counters,
      scratch.routed_work,
      scratch.grouped_pairs,
      scratch.expert_ids,
      scratch.expert_scores,
      scratch.hidden_output,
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
          bf16_shared_gate,
          has_router_bias,
          group_routes,
          tiled_weights,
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
  if (batch_dim == 1) {
    decode_token<MATMUL, HAS_GRID_SYNC>(ctx, workers, MOE_SIMDGROUPS, worker, simdgroup, lane);
    return;
  }

  uint router_side = batch_dim <= 4 ? 1u : MATRIX_SIDE;
  uint row_tiles = div_ceil(num_routed_total_experts, router_side);
  uint panels = router_side > 1 && batch_dim > router_side ? 2u : 1u;
  uint token_tiles = div_ceil(batch_dim, router_side * panels);
  uint tiles = router_side == 1 ? div_ceil(num_routed_total_experts, 4u) + (has_shared_gate ? 1u : 0u)
                                : div_ceil(row_tiles, 4u) * token_tiles;
  RouterSchedule rs{workers, row_tiles, token_tiles, tiles, router_parts};
  auto& sync = *reinterpret_cast<device BatchSync*>(arrivals + (router_side == 1 ? batch_dim : token_tiles) * 16);
  clear_down_accum(ctx, sync, workers, MOE_SIMDGROUPS, worker, simdgroup, lane);
  uint free_begin = tiles * router_parts;
  uint activators = router_side == 1 ? 0u : min(workers, div_ceil(batch_dim, MOE_SIMDGROUPS));
  uint free_end = workers - activators;
  // Behind the matrix router idle threadgroups project the shared experts ahead. Behind the scalar router, which
  // leaves the memory bus more of the time, they read ahead instead.
  uint shared_done = router_side == 1 ? 0u
                                      : min(free_end - min(free_begin, free_end),
                                            num_shared_experts * div_ceil(batch_dim, 32u) * ctx.sh.hidden_blocks());
  uint participants = workers - shared_done;
  auto gate_up = [&](WorkChunk w) {
    project_expert_block<MATMUL>(w, GateUpBlock{ctx, w.expert, w.block_idx * 32, simdgroup, lane});
    if (batch_dim <= 8) {
      threadgroup_barrier(mem_flags::mem_device);
      if (simdgroup == 0 && lane == 0)
        grid_publish(hidden_blocks_done(ctx, w));
    }
  };
  if (worker >= free_begin && worker < free_begin + shared_done) {
    WorkChunk w = decode_shared_work(worker - free_begin, ctx.sh.hidden_blocks(), div_ceil(batch_dim, 32u), batch_dim);
    gate_up(w);
  } else {
    if (router_side == 1) {
      uint readers = workers - min(workers, free_begin);
      if (worker >= free_begin)
        read_ahead<MATMUL != MoeMatmul::SimdMat8x8x8>(
            ctx,
            arrivals,
            free_begin,
            worker - free_begin,
            readers,
            MOE_SIMDGROUPS,
            simdgroup,
            lane
        );
      route_small_batch(ctx, &sync.pairs_ready, workers, worker, simdgroup, lane);
    } else {
      route_matrix_batch<MATRIX_SIDE>(ctx, sync, rs, worker, simdgroup, lane);
    }
    if (batch_dim > 8) {
      uint rank = worker < free_begin ? worker : worker - shared_done;
      group_routed_experts(ctx, sync, participants, MOE_SIMDGROUPS, rank, simdgroup, lane);
    }
  }
  grid_wait<HAS_GRID_SYNC>(&sync.pairs_ready, batch_dim <= 8 ? batch_dim : participants, simdgroup, lane);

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
    grid_barrier<HAS_GRID_SYNC>(&sync.hidden_ready, workers, simdgroup, lane);

  run_down_projection<MATMUL, HAS_GRID_SYNC>(ctx, sync, workers, MOE_SIMDGROUPS, worker, simdgroup, lane);
}
