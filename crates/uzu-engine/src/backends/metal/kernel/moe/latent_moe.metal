#include "moe_staged.h"

// Routed experts on a narrow latent. The latent is rotated in blocks of 256 and the hidden layer in blocks of
// HIDDEN_DIM, which spans many threadgroups: LatentMoeUp applies the 128-value half of that rotation to the block of
// rows it computes, LatentMoeHiddenMix the other half across blocks. Int8 values are scaled per 128 columns.

#define HIDDEN_DIM 4096
#define HIDDEN_BLOCKS 32

KERNEL(LatentMoePrepareInput)(
    const device bfloat* latent,
    const device uint* signs,
    device uchar* prepared,
    device float2* scales OPTIONAL(int8),
    const uint latent_dim SPECIALIZE,
    const bool int8 SPECIALIZE,
    const constant uint& batch_dim,
    uint group GROUPS((batch_dim * (latent_dim / 256)).div_ceil(4)),
    uint lane THREADS(METAL_SIMD_SIZE),
    uint sg THREADS(4)
) {
  const uint rotation = group * 4 + sg;
  if (rotation >= batch_dim * (latent_dim / 256))
    return;
  const uint column = (rotation % (latent_dim / 256)) * 256 + lane * 4;
  const size_t start = size_t(rotation) * 256 + lane * 4;
  float4 parts[2];
  UZU_UNROLL(full)
  for (uint i = 0; i < 2; ++i) {
    const float4 value = float4(*reinterpret_cast<const device bfloat4*>(latent + start + i * 128));
    parts[i] = hadamard::simdgroup_transform_vector(
        ushort(lane),
        hadamard::apply_signs(value, signs, column + i * 128),
        128
    );
  }
  const float4 mixed[2] = {(parts[0] + parts[1]) * M_SQRT1_2_F, (parts[0] - parts[1]) * M_SQRT1_2_F};
  UZU_UNROLL(full)
  for (uint i = 0; i < 2; ++i) {
    if (int8) {
      const auto quantized = quantize_simd_group<4>(mixed[i]);
      *reinterpret_cast<device vec<int8_t, 4>*>(prepared + start + i * 128) = quantized.q;
      if (lane == 0)
        scales[rotation * 2 + i] = quantized.scale;
    } else {
      *reinterpret_cast<device bfloat4*>(reinterpret_cast<device bfloat*>(prepared) + start + i * 128) =
          bfloat4(mixed[i]);
    }
  }
}

template <uzu::matmul::MetalMatmul MATMUL>
VARIANTS(MATMUL, MetalMatmul::SimdMat8x8x8, MetalMatmul::Mxu16x16x16, MetalMatmul::Mxu8x16x16)
KERNEL(LatentMoeUp)(
    const device uint4* input,
    const device float2* input_scales OPTIONAL(int8),
    const constant uzu::moe::MoeWeights& weights,
    const device MoeTailBitingExpert* experts,
    const device uint* routes,
    const device uint* chunks_raw OPTIONAL(grouped),
    device atomic_uint* sync_raw,
    device half* hidden,
    const uint latent_dim SPECIALIZE,
    const uint num_active SPECIALIZE,
    const bool int8 SPECIALIZE,
    const bool grouped SPECIALIZE,
    const ActivationType act_type SPECIALIZE,
    const float alpha SPECIALIZE,
    const uint workers AUTOSPECIALIZE(context.gpu_core_count * 4),
    const constant uint& batch_dim,
    threadgroup float* projection THREADGROUP(if grouped { 32 * 128 } else { 128 }),
    uint worker GROUPS(workers),
    uint lane THREADS(METAL_SIMD_SIZE),
    uint sg THREADS(4)
) {
  constexpr uint CHUNK = staged_is_mxu(MATMUL) ? 32 : 16;
  auto& sync = *reinterpret_cast<device StagedSync*>(sync_raw);
  const device StagedChunk* chunks = reinterpret_cast<const device StagedChunk*>(chunks_raw);
  const uint chunk_count =
      grouped ? atomic_load_explicit(&sync.chunk_count, memory_order_relaxed) : batch_dim * num_active;
  const uint end = chunk_count * HIDDEN_BLOCKS;
  const uint step = end >= workers * 32 ? 4 : 1;
  for_each_work(
      0,
      end,
      workers,
      worker,
      step,
      [&] {
        return steal_threadgroup_work(
            &sync.gate_up_queue,
            reinterpret_cast<threadgroup uint*>(projection),
            step,
            sg,
            lane
        );
      },
      [&](uint block, bool first) {
        if (!first)
          threadgroup_barrier(mem_flags::mem_threadgroup);
        const WorkChunk w =
            decode_staged_chunk(block, HIDDEN_BLOCKS, routes, chunks, 0, num_active, batch_dim, CHUNK, grouped);
        const TailBitingSlice up = tail_biting_projection<true>(weights, experts, w.expert, 0, latent_dim, HIDDEN_DIM);
        const uint row = w.block_idx * 128 + sg * 32;
        const auto input_row = [](uint2 pair) { return pair.x; };
        if (int8) {
          project_mirai_s_to_tgm<staged_is_mxu(MATMUL)>(
              batch_dim, w, routes, up, input, input_scales, row, lane, input_row, projection, 128, sg * 32
          );
        } else {
          project_mirai_s_simd(
              routes, w, up, input, row, 0, w.chunk_m, lane, input_row,
              [&](uint t, uint column, float v) { projection[t * 128 + sg * 32 + column] = v; }
          );
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint column = w.block_idx * 128 + lane * 4;
        const size_t signs = size_t(w.expert) * (HIDDEN_DIM / 32);
        for (uint t = sg; t < w.chunk_m; t += 4) {
          const uint2 pair = w.token_slot(routes, t);
          float4 v = *reinterpret_cast<threadgroup float4*>(projection + t * 128 + lane * 4);
          v = hadamard::simdgroup_transform_vector(ushort(lane), v, 128);
          v = hadamard::apply_signs(v, weights.up_output_signs + signs, column);
          v = float4(
              activate(v.x, act_type, alpha),
              activate(v.y, act_type, alpha),
              activate(v.z, act_type, alpha),
              activate(v.w, act_type, alpha)
          );
          v = hadamard::apply_signs(v, weights.down_input_signs + signs, column);
          v = hadamard::simdgroup_transform_vector(ushort(lane), v, 128);
          *reinterpret_cast<device half4*>(hidden + size_t(pair.x * num_active + pair.y) * HIDDEN_DIM + column) =
              half4(v);
        }
      }
  );
}

// A thread owns one column of every block.
KERNEL(LatentMoeHiddenMix)(
    const device half* hidden,
    device uchar* prepared,
    device float2* scales OPTIONAL(int8),
    const bool int8 SPECIALIZE,
    const constant uint& row_count,
    threadgroup float4 peaks[4 * HIDDEN_BLOCKS / 4],
    threadgroup int4 sums[4 * HIDDEN_BLOCKS / 4],
    uint row GROUPS(row_count),
    uint lane THREADS(METAL_SIMD_SIZE),
    uint sg THREADS(4)
) {
  constexpr uint PACKETS = HIDDEN_BLOCKS / 4;
  const size_t start = size_t(row) * HIDDEN_DIM + sg * 32 + lane;
  float4 v[PACKETS];
  UZU_UNROLL(full)
  for (uint i = 0; i < PACKETS; ++i) {
    const device half* source = hidden + start + i * 512;
    float4 x = float4(source[0], source[128], source[256], source[384]);
    x = float4(x.x + x.y, x.x - x.y, x.z + x.w, x.z - x.w);
    v[i] = float4(x.xy + x.zw, x.xy - x.zw);
  }
  UZU_UNROLL(full)
  for (uint stride = 1; stride < PACKETS; stride <<= 1) {
    UZU_UNROLL(full)
    for (uint i = 0; i < PACKETS; ++i) {
      if (!(i & stride)) {
        const float4 value = v[i];
        v[i] = value + v[i + stride];
        v[i + stride] = value - v[i + stride];
      }
    }
  }
  const float normalization = rsqrt(float(HIDDEN_BLOCKS));
  if (!int8) {
    device bfloat* output = reinterpret_cast<device bfloat*>(prepared) + start;
    UZU_UNROLL(full)
    for (uint block = 0; block < HIDDEN_BLOCKS; ++block)
      output[block * 128] = bfloat(v[block / 4][block % 4] * normalization);
    return;
  }

  UZU_UNROLL(full)
  for (uint i = 0; i < PACKETS; ++i) {
    v[i] *= normalization;
    const float4 peak = simd_max(abs(v[i]));
    if (lane == 0)
      peaks[sg * PACKETS + i] = peak;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  UZU_UNROLL(full)
  for (uint i = 0; i < PACKETS; ++i) {
    const float4 peak =
        max(max(peaks[i], peaks[PACKETS + i]), max(peaks[2 * PACKETS + i], peaks[3 * PACKETS + i]));
    const float4 scale = select(float4(1.0f), peak / 127.0f, peak > 0.0f && isfinite(peak));
    const int4 quantized = int4(clamp(round(v[i] / scale), -127.0f, 127.0f));
    UZU_UNROLL(full)
    for (uint j = 0; j < 4; ++j)
      prepared[start + (i * 4 + j) * 128] = uchar(char(quantized[j]));
    const int4 sum = simd_sum(quantized);
    if (lane == 0)
      sums[sg * PACKETS + i] = sum;
    v[i] = scale;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0 && lane < HIDDEN_BLOCKS) {
    const int4 sum = sums[lane / 4] + sums[PACKETS + lane / 4] + sums[2 * PACKETS + lane / 4] +
                     sums[3 * PACKETS + lane / 4];
    scales[size_t(row) * HIDDEN_BLOCKS + lane] = float2(v[lane / 4][lane % 4], -float(sum[lane % 4]));
  }
}

template <uzu::matmul::MetalMatmul MATMUL>
VARIANTS(MATMUL, MetalMatmul::SimdMat8x8x8, MetalMatmul::Mxu16x16x16, MetalMatmul::Mxu8x16x16)
KERNEL(LatentMoeDown)(
    const device uint4* hidden,
    const device float2* hidden_scales OPTIONAL(int8),
    const constant uzu::moe::MoeWeights& weights,
    const device MoeTailBitingExpert* experts,
    const device uint* routes,
    const device uint* chunks_raw OPTIONAL(grouped),
    device atomic_uint* sync_raw,
    const device float* expert_scores,
    device atomic_float* accum,
    const uint latent_dim SPECIALIZE,
    const uint num_active SPECIALIZE,
    const bool int8 SPECIALIZE,
    const bool grouped SPECIALIZE,
    const uint workers AUTOSPECIALIZE(context.gpu_core_count * 4),
    const constant uint& batch_dim,
    threadgroup float* projection THREADGROUP(if grouped { 32 * 128 } else { 128 }),
    uint worker GROUPS(workers),
    uint lane THREADS(METAL_SIMD_SIZE),
    uint sg THREADS(4)
) {
  constexpr uint CHUNK = staged_is_mxu(MATMUL) ? 32 : 16;
  auto& sync = *reinterpret_cast<device StagedSync*>(sync_raw);
  const device StagedChunk* chunks = reinterpret_cast<const device StagedChunk*>(chunks_raw);
  const uint chunk_count =
      grouped ? atomic_load_explicit(&sync.chunk_count, memory_order_relaxed) : batch_dim * num_active;
  const uint blocks = latent_dim / 128;
  const uint end = chunk_count * blocks;
  for_each_work(
      0,
      end,
      workers,
      worker,
      1,
      [&] {
        return steal_threadgroup_work(&sync.down_queue, reinterpret_cast<threadgroup uint*>(projection), 1, sg, lane);
      },
      [&](uint block, bool first) {
        if (!first)
          threadgroup_barrier(mem_flags::mem_threadgroup);
        const WorkChunk w =
            decode_staged_chunk(block, blocks, routes, chunks, 0, num_active, batch_dim, CHUNK, grouped);
        const TailBitingSlice down =
            tail_biting_projection<false>(weights, experts, w.expert, 0, HIDDEN_DIM, latent_dim);
        const uint row = w.block_idx * 128 + sg * 32;
        const auto hidden_row = [&](uint2 pair) { return pair.x * num_active + pair.y; };
        if (int8) {
          project_mirai_s_to_tgm<staged_is_mxu(MATMUL)>(
              batch_dim, w, routes, down, hidden, hidden_scales, row, lane, hidden_row, projection, 128, sg * 32
          );
        } else {
          project_mirai_s_simd(
              routes, w, down, hidden, row, 0, w.chunk_m, lane, hidden_row,
              [&](uint t, uint column, float v) { projection[t * 128 + sg * 32 + column] = v; }
          );
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint column = w.block_idx * 128 + lane * 4;
        for (uint t = sg; t < w.chunk_m; t += 4) {
          const uint2 pair = w.token_slot(routes, t);
          float4 v = *reinterpret_cast<threadgroup float4*>(projection + t * 128 + lane * 4);
          v = hadamard::simdgroup_transform_vector(ushort(lane), v, 128);
          v = hadamard::apply_signs(v, weights.down_output_signs + size_t(w.expert) * (latent_dim / 32), column);
          store_accum<4>(accum, grouped, pair, hidden_row(pair), latent_dim, column, v * expert_scores[hidden_row(pair)]);
        }
      }
  );
}
