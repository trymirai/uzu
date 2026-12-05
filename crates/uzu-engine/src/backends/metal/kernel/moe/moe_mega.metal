#include "../common/mega.h"
#include "../generated/trellis.h"
#include "../matmul/gemm/common/quantized/trellis.h"
#include "moe_common.h"

using uzu::moe::MoeMatmul;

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

METAL_FUNC uint stripe_columns(uint model_dim, uint stripe) {
  return model_dim % 256 ? min(256u, model_dim - stripe * 256) : 256u;
}

struct MoeShape {
  uint batch, model_dim, hidden_dim, num_shared, num_routed, num_routed_active;
  bool has_shared_gate, has_bias, group_routes, tiled_weights;
  MoeExpertFormat expert_format;
  uzu::moe::MoeRoutingMode routing_mode;
  float weight_scale;
  ExpertActivation activation;

  METAL_FUNC uint num_active() const { return num_shared + num_routed_active; }
  METAL_FUNC uint hidden_blocks() const { return hidden_dim / 32u; }
};

struct RouterSchedule {
  uint workers, row_tiles, token_tiles, tiles, k_splits;
};

// One expert's trellis codes (V2, no restarts): W = row_scale * (codebook.scale * level + offsets[k % 4]). In a
// 64-column group the lane decodes 16 consecutive columns of rows cell.x and cell.x + 8 (activation packets g * 8 +
// cell.y * 2 + k). The projections multiply the biased weights level + 54 and add the bias once per output: dot(bias,
// the input row's sums over its columns k % 4 = 0..3), bias = offsets / scale - 54. The row scale is the same in every
// group.
constant constexpr float MXU_LEVEL_OFFSET = 128.0f;

struct TrellisSlice {
  using Words = uint __attribute__((ext_vector_type(8)));
  const device uchar* codes;
  const device float* row_scales;
  const coherent(device) device float4* column_sums;
  float codebook_scale;
  float4 bias;
  uint transition_bits, in_dim, row_u32_stride;

  // f gets the width as a compile-time constant: one decoder body per width, branched once per tile.
  template <typename F>
  METAL_FUNC void with_transition_bits(F f) const {
    switch (transition_bits) {
    case 3:
      return f(integral_constant<uint, 3>());
    case 4:
      return f(integral_constant<uint, 4>());
    case 5:
      return f(integral_constant<uint, 5>());
    case 6:
      return f(integral_constant<uint, 6>());
    case 7:
      return f(integral_constant<uint, 7>());
    case 8:
      return f(integral_constant<uint, 8>());
    case 9:
      return f(integral_constant<uint, 9>());
    default:
      return f(integral_constant<uint, 10>());
    }
  }

  // Row cell.x in words 0-3, row cell.x + 8 in words 4-7.
  template <typename Bits>
  METAL_FUNC Words decode_group(uint g, uint row0, uint lane, Bits bits) const {
    using namespace uzu::gemm::trellis;
    GemmTrellisFormat format{2, bits.value, 0};
    ushort2 cell = lane_cell(lane);
    uint column = g * 64 + cell.y * 16, stride = row_bytes(format, in_dim);
    return Words(
        decode_biased_weight_quad(format, codes, (row0 + cell.x) * stride, column, in_dim),
        decode_biased_weight_quad(format, codes, (row0 + cell.x + 8) * stride, column, in_dim)
    );
  }

  // The biased weights plus MXU_LEVEL_OFFSET as BF16 (exact, the biased weights are below 128): the even, then the odd
  // bytes of each word, the column order of the stored activations (store_permuted).
  METAL_FUNC BF16x8 levels(uint low, uint high) const {
    return as_type<BF16x8>((uint4(low, low >> 8, high, high >> 8) & 0x00FF00FFu) | 0x43004300u);
  }

  METAL_FUNC float dot8(uint low, uint high, float4 x_low, float4 x_high) const {
    auto four = [](uint bytes, float4 x) {
      float2 even = float2(as_type<ushort2>(bytes & 0x00FF00FFu));
      float2 odd = float2(as_type<ushort2>((bytes >> 8) & 0x00FF00FFu));
      return dot(float4(even, odd), x);
    };
    return four(low, x_low) + four(high, x_high);
  }

  METAL_FUNC float correction(uint input_row, float level_offset = 0.0f) const {
    return dot(bias - level_offset, float4(column_sums[input_row]));
  }

  METAL_FUNC float4 scales(uint row) const {
    return *reinterpret_cast<const device float4*>(row_scales + row) * codebook_scale;
  }

  METAL_FUNC float scale(uint row) const { return row_scales[row] * codebook_scale; }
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
  coherent(device) device bfloat* rotated_input;
  coherent(device) device float* rotated_input_sums;
  coherent(device) device float* hidden_sums;

  METAL_FUNC const device uint4* router_weight_pkts() const {
    return reinterpret_cast<const device uint4*>(w->router_weights);
  }

  METAL_FUNC ExpertSlice up_expert(uint e) const {
    return expert_projection<true>(*w, e, sh.num_shared, sh.model_dim, 2 * sh.hidden_dim, sh.expert_format);
  }

  METAL_FUNC ExpertSlice down_expert(uint e) const {
    return expert_projection<false>(*w, e, sh.num_shared, sh.hidden_dim, sh.model_dim, sh.expert_format);
  }

  // Trellis experts fill the weight slots with codes, the scale slots with f32 row scales [E, rows] and the zero-point
  // slots with each expert's (byte offset, transition bits).
  METAL_FUNC TrellisSlice trellis_expert(uint e, bool down) const {
    e = simd_broadcast_first(e);
    bool shared = e < sh.num_shared;
    uint in_dim = down ? sh.hidden_dim : sh.model_dim, out_dim = down ? sh.model_dim : 2 * sh.hidden_dim;
    auto pick = [&](auto shared_up, auto routed_up, auto shared_down, auto routed_down) {
      return down ? (shared ? shared_down : routed_down) : (shared ? shared_up : routed_up);
    };
    auto codes = pick(w->shared_up_weights, w->routed_up_weights, w->shared_down_weights, w->routed_down_weights);
    auto scales = pick(w->shared_up_scales, w->routed_up_scales, w->shared_down_scales, w->routed_down_scales);
    auto experts = pick(
        w->shared_up_zero_points,
        w->routed_up_zero_points,
        w->shared_down_zero_points,
        w->routed_down_zero_points
    );
    e = shared ? e : e - sh.num_shared;
    uint2 blob = reinterpret_cast<const device uint2*>(experts)[e];
    const device auto& codebook = reinterpret_cast<const device uzu::trellis::TrellisCodebook*>(w->codebooks)[down];
    float4 offsets = float4(codebook.offsets[0], codebook.offsets[1], codebook.offsets[2], codebook.offsets[3]);
    return TrellisSlice{
        codes + blob.x,
        reinterpret_cast<const device float*>(scales) + size_t(e) * out_dim,
        reinterpret_cast<const coherent(device) device float4*>(down ? hidden_sums : rotated_input_sums),
        codebook.scale,
        offsets / codebook.scale - float(uzu::gemm::trellis::WEIGHT_BIAS),
        blob.y,
        in_dim,
        in_dim / 8u
    };
  }

  METAL_FUNC const coherent(device) device uint4* rotated_input_pkts() const {
    return reinterpret_cast<const coherent(device) device uint4*>(rotated_input);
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
        f(decode_work_chunk(b, blocks, shared_chunks, ctx));
      }
  );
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

// Trellis activations are stored with columns 1 and 2 of every four swapped, the order of TrellisSlice::levels.
METAL_FUNC uint store_permuted(uint lane) { return (lane & ~3u) | ((lane & 1u) << 1) | ((lane >> 1) & 1u); }

// One row of the Kronecker rotation (H_blocks x H_32)(signs * x): the lane-wise WHT-32, then H_blocks across v[j] =
// column j * 32 + lane (zero for j >= blocks, outside H_blocks' block of H_MAX_BLOCKS). Stores the row as BF16 and the
// sums of its columns k % 4 = 0..3 (TrellisSlice::correction).
template <uint MAX_BLOCKS, typename Row>
METAL_FUNC void rotate_row(
    Row x,
    const device int* signs,
    uint blocks,
    coherent(device) device bfloat* row,
    coherent(device) device float* sums,
    uint lane
) {
  float v[MAX_BLOCKS];
  UZU_UNROLL(full)
  for (uint j = 0; j < MAX_BLOCKS; ++j) {
    v[j] = j < blocks ? float(x[j * 32 + lane]) * float(signs[j * 32 + lane]) : 0.0f;
    hadamard::simdgroup_transform<1, 32>(ushort(lane), &v[j]);
  }
  UZU_UNROLL(full)
  for (uint stride = 1; stride < MAX_BLOCKS; stride *= 2) {
    UZU_UNROLL(full)
    for (uint j = 0; j < MAX_BLOCKS; ++j) {
      if (!(j & stride)) {
        float a = v[j], b = v[j + stride];
        v[j] = a + b;
        v[j + stride] = a - b;
      }
    }
  }
  float sum = 0.0f;
  UZU_UNROLL(full)
  for (uint j = 0; j < MAX_BLOCKS; ++j) {
    if (j < blocks) {
      bfloat value = bfloat(v[j] * rsqrt(float(blocks)));
      row[j * 32 + store_permuted(lane)] = value;
      sum += float(value);
    }
  }
  sum += simd_shuffle_xor(sum, 4u);
  sum += simd_shuffle_xor(sum, 8u);
  sum += simd_shuffle_xor(sum, 16u);
  if (lane < 4)
    sums[lane] = sum;
}

// The trellis experts' input H_model(signs * x), one token per SIMD group of the last threadgroups. Returns how many
// threadgroups publish to `done`.
METAL_FUNC uint rotate_input(MoeCtx ctx, device atomic_uint* done, uint workers, uint worker, uint sg, uint lane) {
  uint rotators = min(workers, div_ceil(ctx.sh.batch, 4u)), rank = workers - 1 - worker;
  if (rank >= rotators)
    return rotators;
  for (uint token = rank * 4 + sg; token < ctx.sh.batch; token += rotators * 4)
    rotate_row<64>(
        reinterpret_cast<const device bfloat*>(ctx.input_pkts) + size_t(token) * ctx.sh.model_dim,
        ctx.w->input_signs,
        ctx.sh.model_dim / 32u,
        ctx.rotated_input + size_t(token) * ctx.sh.model_dim,
        ctx.rotated_input_sums + size_t(token) * 4,
        lane
    );
  threadgroup_barrier(mem_flags::mem_device);
  if (sg == 0 && lane == 0)
    grid_publish(done);
  return rotators;
}

// Counts a finished gate-up block of a trellis chunk. The chunk's last block rotates its hidden rows in place for the
// down projection, then publishes once more.
METAL_FUNC void rotate_hidden_chunk(MoeCtx ctx, WorkChunk w, device atomic_uint* done, uint sg, uint lane) {
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  if (sg == 0 && lane == 0)
    ctx.tgm[0] = as_type<float>(atomic_fetch_add_explicit(done, 1u, memory_order_acq_rel, mem_flags::mem_device));
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  bool last = as_type<uint>(ctx.tgm[0]) + 1 == ctx.sh.hidden_blocks();
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!last)
    return;
  for (uint i = sg; i < w.chunk_m; i += 4u) {
    uint2 pair = w.token_slot(ctx.grouped_pairs, i);
    size_t row = size_t(pair.x) * ctx.sh.num_active() + pair.y;
    auto h = ctx.hidden_output + row * ctx.sh.hidden_dim;
    rotate_row<16>(h, ctx.w->down_input_signs, ctx.sh.hidden_blocks(), h, ctx.hidden_sums + row * 4, lane);
  }
  threadgroup_barrier(mem_flags::mem_device);
  if (sg == 0 && lane == 0)
    grid_publish(done);
}

// Each SIMDgroup multiplies 16 output rows by 16 or 32 tokens, accumulating up to 64 input columns at a time.
template <uint PANELS, typename XPtr, typename InputRow, typename Store>
METAL_FUNC void project_nax(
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
      origin[h] = mat.origin(g, row);
    }
    F16x8 b0[2], b1[2];
    UZU_UNROLL(full)
    for (uint k = 0; k < slices; ++k) {
      b0[k] = mat.unpack<true>(words[k * 2], origin[0], weight_rows[0], g * 8 + k * 4 + cell.y);
      b1[k] = mat.unpack<true>(words[k * 2 + 1], origin[1], weight_rows[1], g * 8 + k * 4 + cell.y);
    }
    float4 scale =
        mat.expert_format == MoeExpertFormat::Nvfp4
            ? float4(mat.global_scale)
            : float4(
                  *reinterpret_cast<const device bfloat4*>(mat.affine_scales() + g * mat.out_dim + row0 + cell.y * 4)
              );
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

template <uint PANELS, typename XPtr, typename InputRow, typename Store>
METAL_FUNC void project_nax(
    MoeCtx ctx,
    WorkChunk w,
    TrellisSlice mat,
    XPtr input,
    uint row0,
    uint lane,
    InputRow input_row,
    Store store
) {
  ushort2 cell = lane_cell(lane);
  auto token_row = [&](uint p, uint h) { return p * 16 + cell.x + h * 8; };
  uint input_bases[PANELS][2];
  UZU_UNROLL(full)
  for (uint h = 0; h < 2; ++h) {
    UZU_UNROLL(full)
    for (uint p = 0; p < PANELS; ++p) {
      auto pair = w.token_slot(ctx.grouped_pairs, min(token_row(p, h), w.chunk_m - 1));
      input_bases[p][h] = input_row(pair) * mat.row_u32_stride;
    }
  }

  Tile<16> sums[PANELS] = {};
  mat.with_transition_bits([&](auto bits) {
    UZU_UNROLL(1)
    for (uint g = 0; g < mat.in_dim / 64; ++g) {
      TrellisSlice::Words words = mat.decode_group(g, row0, lane, bits);
      BF16x8 b0[2], b1[2];
      UZU_UNROLL(full)
      for (uint k = 0; k < 2; ++k) {
        b0[k] = mat.levels(words[k * 2], words[k * 2 + 1]);
        b1[k] = mat.levels(words[k * 2 + 4], words[k * 2 + 5]);
      }
      UZU_UNROLL(full)
      for (uint p = 0; p < PANELS; ++p) {
        UZU_UNROLL(full)
        for (uint k = 0; k < 2; ++k) {
          uint pkt = g * 8 + cell.y * 2 + k;
          BF16x8 a0 = as_type<BF16x8>(input[input_bases[p][0] + pkt]);
          BF16x8 a1 = as_type<BF16x8>(input[input_bases[p][1] + pkt]);
          sums[p] = fgemm16x16x16(BF16x8(a0.lo, a1.lo), BF16x8(b0[k].lo, b1[k].lo), sums[p]);
          sums[p] = fgemm16x16x16(BF16x8(a0.hi, a1.hi), BF16x8(b0[k].hi, b1[k].hi), sums[p]);
        }
      }
    }
  });
  float4 scale = mat.scales(row0 + cell.y * 4);
  UZU_UNROLL(full)
  for (uint p = 0; p < PANELS; ++p) {
    UZU_UNROLL(full)
    for (uint h = 0; h < 2; ++h) {
      uint i = token_row(p, h);
      float4 v = scale * ((h ? sums[p].hi : sums[p].lo) +
                          mat.correction(input_bases[p][h] / mat.row_u32_stride, MXU_LEVEL_OFFSET));
      if (i < w.chunk_m)
        store(i, cell.y * 4, v);
    }
  }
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

template <uint M, typename XPtr, typename InputRow, typename Emit>
METAL_FUNC void project_tiled_simd(
    TrellisSlice mat,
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
  mat.with_transition_bits([&](auto bits) {
    UZU_UNROLL(1)
    for (uint g = 0; g < mat.in_dim / 64; ++g) {
      TrellisSlice::Words words = mat.decode_group(g, row0, lane, bits);
      UZU_UNROLL(full)
      for (uint k = 0; k < 2; ++k) {
        UZU_UNROLL(full)
        for (uint t = 0; t < M; ++t) {
          BF16x8 a = as_type<BF16x8>(input[input_bases[t] + g * 8 + cell.y * 2 + k]);
          float4 alo = float4(a.lo), ahi = float4(a.hi);
          acc[t][0] += mat.dot8(words[k * 2], words[k * 2 + 1], alo, ahi);
          acc[t][1] += mat.dot8(words[k * 2 + 4], words[k * 2 + 5], alo, ahi);
        }
      }
    }
  });
  UZU_UNROLL(full)
  for (uint t = 0; t < M; ++t) {
    float2 v = acc[t];
    v += simd_shuffle_xor(v, 1u);
    v += simd_shuffle_xor(v, 8u);
    v = float2(mat.scale(weight_rows[0]), mat.scale(weight_rows[1])) * (v + mat.correction(input_row(pairs[t])));
    if (cell.y == 0) {
      emit(t, weight_rows[0], v[0]);
      emit(t, weight_rows[1], v[1]);
    }
  }
}

template <MoeMatmul MATMUL, typename Projection>
METAL_FUNC void project_expert_block(WorkChunk w, Projection projection) {
  // One row uses the dot product. Multiple rows share a weight tile on the matrix unit.
  if constexpr (MATMUL == MoeMatmul::Mxu16x16x16) {
    if (projection.ctx.sh.batch <= 4 && w.chunk_m == 1) {
      projection.dot({w.token_slot(projection.ctx.grouped_pairs, 0)});
      return;
    }
  }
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
  if constexpr (Projection::trellis) {
    // The decode dominates: each weight serves up to four tokens.
    for (uint i = 0; i < w.chunk_m; i += 4) {
      uint2 p[4];
      UZU_UNROLL(full)
      for (uint j = 0; j < 4; ++j)
        p[j] = w.token_slot(projection.ctx.grouped_pairs, min(i + j, w.chunk_m - 1));
      switch (min(w.chunk_m - i, 4u)) {
      case 1:
        projection.dot({p[0]});
        break;
      case 2:
        projection.dot({p[0], p[1]});
        break;
      case 3:
        projection.dot({p[0], p[1], p[2]});
        break;
      default:
        projection.dot({p[0], p[1], p[2], p[3]});
      }
      if (Projection::uses_shared_output && i + 4 < w.chunk_m)
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return;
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
  return shared_gate_logit(ctx.input_pkts + size_t(token) * (ctx.sh.model_dim / 8), *ctx.w, ctx.sh.model_dim, lane);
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

// TRELLIS experts read the rotated input, rotate_hidden_chunk rotates their hidden rows.
template <bool TRELLIS>
struct GateUpBlock {
  MoeCtx ctx;
  uint expert, h_block, sg, lane;
  static constant constexpr bool trellis = TRELLIS;
  static constant constexpr bool uses_shared_output = true;

  METAL_FUNC uint first_row() const { return (sg / 2) * ctx.sh.hidden_dim + h_block + (sg % 2) * 16; }

  METAL_FUNC void activate(uint i, uint2 pair) const {
    auto up = ctx.tgm + i * 64 + lane;
    float u = up[0];
    float g = up[32];
    ctx.hidden_output[(size_t(pair.x) * ctx.sh.num_active() + pair.y) * ctx.sh.hidden_dim + h_block + lane] =
        activate_hidden(u, g, ctx.sh.activation, ctx.sh.expert_format, *ctx.w, ctx.sh.hidden_dim, h_block + lane, lane);
  }

  template <uint M>
  METAL_FUNC void dot(const thread uint2 (&pairs)[M]) const {
    uint row_start = first_row();
    threadgroup float* tgm_dst = ctx.tgm + sg * 16;

    ExpertSlice mat = ctx.up_expert(expert);
    auto emit = [&](uint t, uint row, float v) { tgm_dst[t * 64 + row - row_start] = v; };
    if constexpr (TRELLIS) {
      auto input = ctx.rotated_input_pkts();
      project_tiled_simd<
          M>(ctx.trellis_expert(expert, false), input, pairs, row_start, lane, [](uint2 p) { return p.x; }, emit);
    } else if (ctx.sh.tiled_weights) {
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
    if constexpr (TRELLIS)
      project_nax<PANELS>(
          ctx,
          w,
          ctx.trellis_expert(expert, false),
          ctx.rotated_input_pkts(),
          first_row(),
          lane,
          [](uint2 pair) { return pair.x; },
          [&](uint i, uint col, float4 vals) {
            auto dst = ctx.tgm + i * 64 + sg * 16 + col;
            *reinterpret_cast<threadgroup float4*>(dst) = vals;
          }
      );
    else
      project_nax<PANELS>(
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
    project_nax_narrow(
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
      project_simd8(
          ctx.grouped_pairs,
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
    uint lane,
    bool read_shared_up = true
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
      grid_publish(ctx.arrivals + tok_tile * 16);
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
  ctx.output[idx] = down_output(v, ctx.sh.expert_format, ctx.w->down_output_signs, col, lane);
}

template <bool TRELLIS>
struct DownBlock {
  MoeCtx ctx;
  uint expert, row_start, row_count, lane;
  static constant constexpr bool trellis = TRELLIS;
  static constant constexpr bool uses_shared_output = false;

  template <uint M>
  METAL_FUNC void dot(const thread uint2 (&pairs)[M]) const {
    if (row_start >= ctx.sh.model_dim)
      return;
    ExpertSlice mat = ctx.down_expert(expert);
    float scores[M];
    UZU_UNROLL(full)
    for (uint t = 0; t < M; ++t)
      scores[t] = ctx.expert_scores[size_t(pairs[t].x) * ctx.sh.num_active() + pairs[t].y];
    auto emit = [&](uint t, uint row, float v) {
      auto out = ctx.down_accum + size_t(pairs[t].x) * mat.out_dim + row;
      atomic_fetch_add_explicit(out, v * scores[t], memory_order_relaxed);
    };
    if constexpr (TRELLIS) {
      auto hidden_row = [&](uint2 pair) { return pair.x * ctx.sh.num_active() + pair.y; };
      project_tiled_simd<
          M>(ctx.trellis_expert(expert, true), ctx.hidden_pkts(), pairs, row_start, lane, hidden_row, emit);
    } else if (ctx.sh.tiled_weights) {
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
    if constexpr (TRELLIS)
      project_nax<PANELS>(
          ctx,
          w,
          ctx.trellis_expert(expert, true),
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
    else
      project_nax<PANELS>(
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

template <MoeMatmul MATMUL, bool TRELLIS>
METAL_FUNC void down_resident_block(MoeCtx ctx, uint expert, uint slot, uint block, uint sg, uint lane) {
  ExpertSlice mat = ctx.down_expert(expert);
  uint base = block * 32;
  auto out = ctx.tgm + sg * 32;
  float score = ctx.expert_scores[slot];
  if constexpr (TRELLIS) {
    TrellisSlice trellis = ctx.trellis_expert(expert, true);
    uint2 pairs[1] = {uint2(0, slot)};
    for (uint r = 0; r < 32; r += 16) {
      if constexpr (MATMUL == MoeMatmul::Mxu16x16x16)
        project_nax<1>(
            ctx,
            WorkChunk{slot, block, slot, 1, false},
            trellis,
            ctx.hidden_pkts(),
            base + r,
            lane,
            [&](uint2 pair) { return pair.y; },
            [&](uint, uint col, float4 v) { *reinterpret_cast<threadgroup float4*>(out + r + col) = v * score; }
        );
      else
        project_tiled_simd<1>(
            trellis,
            ctx.hidden_pkts(),
            pairs,
            base + r,
            lane,
            [](uint2 p) { return p.y; },
            [&](uint, uint row, float value) { out[row - base] = value * score; }
        );
    }
  } else if constexpr (MATMUL == MoeMatmul::Mxu8x16x16) {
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
  } else if constexpr (MATMUL == MoeMatmul::Mxu16x16x16) {
    WorkChunk single{slot, block, slot, 1, false};
    for (uint r = 0; r < 32; r += 16)
      project_nax<1>(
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
  if (last_producer(ctx.arrivals + (3 + ctx.sh.num_active()) * 16 + block, ctx.sh.num_active(), lane)) {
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

template <MoeMatmul MATMUL, bool TRELLIS>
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
  grid_wait(&sync.accum_cleared, workers, sg, lane);
  // DownBlock does not use threadgroup memory, so SIMDgroups steal 16-row tiles independently without TG barriers.
  uint n_tiles = div_ceil(sh.model_dim, 16u);
  uint shared_chunks = div_ceil(sh.batch, 32u);
  uint chunks = sh.num_shared * shared_chunks + ctx.routed_chunks();
  uint end = chunks * n_tiles;
  uint total_sgs = workers * simdgroups;
  uint sg_id = worker * simdgroups + sg;
  uint step = clamp(end / (total_sgs * 8u), 1u, min(n_tiles, 4u));
  device atomic_uint* ready = nullptr;
  for_each_work(
      0,
      end,
      total_sgs,
      sg_id,
      step,
      [&] { return steal_simd_work(&sync.down_queue, step, lane); },
      [&](uint b, bool) {
        WorkChunk w = decode_work_chunk(b, n_tiles, shared_chunks, ctx);
        if (sh.batch <= 8) {
          auto count = hidden_blocks_done(ctx, w);
          if (count != ready) {
            simd_wait(count, sh.hidden_blocks() + TRELLIS, lane);
            ready = count;
          }
        }
        project_expert_block<MATMUL>(w, DownBlock<TRELLIS>{ctx, w.expert, w.block_idx * 16u, 16, lane});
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

template <MoeMatmul MATMUL, bool TRELLIS>
METAL_FUNC void decode_token(MoeCtx ctx, uint workers, uint simdgroups, uint worker, uint simdgroup, uint lane) {
  const MoeShape sh = ctx.sh;
  uint active = sh.num_active();
  uint hidden_blocks = sh.hidden_blocks();
  device atomic_uint* input_rotated = ctx.arrivals + (3 + active) * 16 + sh.model_dim / 32u;
  uint rotators = 0;
  if constexpr (TRELLIS)
    rotators = rotate_input(ctx, input_rotated, workers, worker, simdgroup, lane);
  uint shared_up = sh.num_shared * hidden_blocks;
  uint early_shared = (sh.num_shared > 0 && workers >= 2u * shared_up) ? shared_up : 0u;
  uint route_cap = workers - early_shared;
  uint route_workers = min(route_cap, div_ceil(sh.num_routed, 4u) + (sh.has_shared_gate ? 1u : 0u));
  auto project_up = [&](uint slot, uint expert, uint h_block) {
    project_expert_block<MATMUL>(
        WorkChunk{slot, 0, slot, 1, false},
        GateUpBlock<TRELLIS>{ctx, expert, h_block, simdgroup, lane}
    );
    if constexpr (TRELLIS) {
      rotate_hidden_chunk(ctx, WorkChunk{slot, 0, slot, 1, false}, ctx.arrivals + (2 + slot) * 16, simdgroup, lane);
    } else if (simdgroup == 0) {
      simdgroup_barrier(mem_flags::mem_device);
      if (lane == 0)
        grid_publish(ctx.arrivals + (2 + slot) * 16);
    }
    // Keep SIMDgroups 1-3 from overwriting ctx.tgm before SIMDgroup 0 finishes GateUpBlock::activate.
    threadgroup_barrier(mem_flags::mem_threadgroup);
  };
  if (worker >= route_cap) {
    if constexpr (TRELLIS)
      grid_wait(input_rotated, rotators, simdgroup, lane);
    uint b = worker - route_cap;
    uint slot = b / hidden_blocks;
    project_up(slot, slot, (b % hidden_blocks) * 32u);
  } else {
    uint readers = route_cap - route_workers;
    if (worker >= route_workers)
      read_ahead<MATMUL != MoeMatmul::SimdMat8x8x8 && !TRELLIS>(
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
  if constexpr (TRELLIS)
    grid_wait(input_rotated, rotators, simdgroup, lane);

  uint total_up = active * hidden_blocks;
  uint routed_up = total_up - early_shared;
  for (uint b = worker; b < routed_up; b += workers) {
    uint idx = early_shared + b;
    uint slot = idx / hidden_blocks;
    project_up(slot, ctx.expert_ids[slot], (idx % hidden_blocks) * 32u);
  }

  // The threadgroups that run out of up blocks first take the first slots, whose up blocks finish first.
  uint down_worker = (worker + workers - routed_up % workers) % workers;
  uint total_sgs = workers * simdgroups;
  uint model_blocks = sh.model_dim / 32u;
  uint total_down = active * model_blocks;
  uint down_step = total_down > total_sgs * 2u ? 2u : 1u;
  device atomic_uint* down_queue = ctx.arrivals + (2 + active) * 16;
  uint ready_slot = ~0u;
  for_each_work(
      0,
      total_down,
      total_sgs,
      down_worker * simdgroups + simdgroup,
      down_step,
      [&] { return steal_simd_work(down_queue, down_step, lane); },
      [&](uint d, bool) {
        uint slot = d / model_blocks;
        if (slot != ready_slot) {
          simd_wait(ctx.arrivals + (2 + slot) * 16, hidden_blocks + TRELLIS, lane);
          ready_slot = slot;
        }
        uint block = (d % model_blocks + slot * 7u) % model_blocks;
        down_resident_block<MATMUL, TRELLIS>(ctx, ctx.expert_ids[slot], slot, block, simdgroup, lane);
      }
  );
}

#define MOE_SIMDGROUPS 4

// `router_weights` are packed in 256-column stripes. `up_weights` [E, 2*H, K/2] and `down_weights`
// Expert projections use either affine U4 with H32 rotations or plain NVFP4 with 16-weight scale groups.
// MXU devices read the 16-row weight tiles produced by MoePrepareExperts. TRELLIS experts are trellis codes behind
// Kronecker input rotations on the Simd or Mxu16x16x16 path; a template parameter keeps trellis code out of the other
// pipelines.
template <uzu::moe::MoeMatmul MATMUL, bool TRELLIS>
VARIANTS(
    MATMUL,
    MoeMatmul::Simd,
    MoeMatmul::SimdMat8x8x8,
    MoeMatmul::Mxu16x16x16,
    MoeMatmul::Mxu8x16x16
)
VARIANTS(TRELLIS, false, true)
CONSTRAINT(!TRELLIS || MATMUL == MoeMatmul::Simd || MATMUL == MoeMatmul::Mxu16x16x16)
PERSISTENT
KERNEL(MoeMega)(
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
      },
      scratch.rotated_input,
      scratch.rotated_input_sums,
      scratch.hidden_sums
  };
  if (batch_dim == 1) {
    decode_token<MATMUL, TRELLIS>(ctx, workers, MOE_SIMDGROUPS, worker, simdgroup, lane);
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
  clear_down_accum(ctx, sync, workers, MOE_SIMDGROUPS, worker, simdgroup, lane);
  // After the trellis chunk counters (hidden_blocks_done)
  device atomic_uint* input_rotated =
      arrivals + batch_dim * 16 + sizeof(BatchSync) / sizeof(atomic_uint) + batch_dim * ctx.sh.num_active();
  uint rotators = 0;
  if constexpr (TRELLIS)
    rotators = rotate_input(ctx, input_rotated, workers, worker, simdgroup, lane);
  uint free_begin = tiles * router_parts;
  uint activators = router_side == 1 ? 0u : min(workers, div_ceil(batch_dim, MOE_SIMDGROUPS));
  uint free_end = workers - activators;
  // The scalar router can overlap the entire shared gate/up projection when enough MXU threadgroups are idle.
  uint idle = free_end - min(free_begin, free_end);
  uint shared_blocks = num_shared_experts * div_ceil(batch_dim, 32u) * ctx.sh.hidden_blocks();
  bool project_shared = router_side > 1 || (MATMUL == MoeMatmul::Mxu16x16x16 && idle >= shared_blocks);
  uint shared_done = project_shared ? min(idle, shared_blocks) : 0u;
  uint participants = workers - shared_done;
  auto gate_up = [&](WorkChunk w) {
    project_expert_block<MATMUL>(w, GateUpBlock<TRELLIS>{ctx, w.expert, w.block_idx * 32, simdgroup, lane});
    if constexpr (TRELLIS) {
      rotate_hidden_chunk(ctx, w, hidden_blocks_done(ctx, w), simdgroup, lane);
    } else if (batch_dim <= 8) {
      threadgroup_barrier(mem_flags::mem_device);
      if (simdgroup == 0 && lane == 0)
        grid_publish(hidden_blocks_done(ctx, w));
    }
  };
  if (worker >= free_begin && worker < free_begin + shared_done) {
    WorkChunk w = decode_shared_work(worker - free_begin, ctx.sh.hidden_blocks(), div_ceil(batch_dim, 32u), batch_dim);
    if constexpr (TRELLIS)
      grid_wait(input_rotated, rotators, simdgroup, lane);
    gate_up(w);
  } else {
    if (router_side == 1) {
      uint readers = workers - min(workers, free_begin);
      if (worker >= free_begin)
        read_ahead<MATMUL != MoeMatmul::SimdMat8x8x8 && !TRELLIS>(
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
  grid_wait(&sync.pairs_ready, batch_dim <= 8 ? batch_dim : participants, simdgroup, lane);
  if constexpr (TRELLIS)
    grid_wait(input_rotated, rotators, simdgroup, lane);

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

  run_down_projection<MATMUL, TRELLIS>(ctx, sync, workers, MOE_SIMDGROUPS, worker, simdgroup, lane);
}
