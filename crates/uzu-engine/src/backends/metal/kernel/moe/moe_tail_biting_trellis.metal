#include <metal_stdlib>
#include "../common/dsl.h"
#include "../common/nax.h"
#include "../matmul/tail_biting_trellis/tail_biting_trellis_gemv.h"
#include "../matmul/tail_biting_trellis/tail_biting_trellis_mma.h"
#include "../matmul/tail_biting_trellis/tail_biting_trellis_rotate.h"

using namespace metal;
using namespace uzu;

// `d[r] = W~_e a[row_of(r)]` for `r < rows`; `experts` holds `(word offset, code index)` per expert, shared first.
template <typename Tile, typename RowOf>
METAL_FUNC void expert_gemv(
    uint expert,
    uint num_shared,
    const device uint* routed_codes,
    const device half* routed_scales,
    const device uint* routed_experts,
    const device float* routed_code_scales,
    const device uint* shared_codes,
    const device half* shared_scales,
    const device uint* shared_experts,
    const device float* shared_code_scales,
    const device bfloat* a,
    const device float* activation_sums,
    RowOf row_of,
    device bfloat* d,
    uint in_vec_size,
    uint out_vec_size,
    uint rows,
    threadgroup float* shared_results,
    uint input_tile_idx,
    uint output_tile_idx,
    uint simd_lane,
    uint simd_group
) {
  const bool shared = expert < num_shared;
  const uint local = shared ? expert : expert - num_shared;
  const device uint* entry = (shared ? shared_experts : routed_experts) + 2u * local;
  const device uint* codes = (shared ? shared_codes : routed_codes) + entry[0];
  const device half* scales = (shared ? shared_scales : routed_scales) + (ulong)local * out_vec_size;
  const float code_scale = (shared ? shared_code_scales : routed_code_scales)[local];
  const uint code_index = entry[1];
  const_for_loop<0, 9, 1>([&](auto code) UZU_ALWAYS_INLINE {
    if (code_index == uint(decltype(code)::value)) {
      tail_biting_trellis::gemv<uint(decltype(code)::value), Tile>(
          codes,
          scales,
          a,
          activation_sums,
          row_of,
          d,
          in_vec_size,
          out_vec_size,
          out_vec_size,
          rows,
          code_scale,
          shared_results,
          input_tile_idx,
          output_tile_idx,
          simd_lane,
          simd_group
      );
    }
  });
}

// `d[p] = W~_e a[p / pairs_per_input_row]` for `e = expert_ids[p]`.
KERNEL(TailBitingTrellisExpertGemv)(
    const device uint* routed_codes,
    const device half* routed_scales,
    const device uint* routed_experts,
    const device float* routed_code_scales,
    const device uint* shared_codes OPTIONAL(num_shared > 0),
    const device half* shared_scales OPTIONAL(num_shared > 0),
    const device uint* shared_experts OPTIONAL(num_shared > 0),
    const device float* shared_code_scales OPTIONAL(num_shared > 0),
    const device uint* expert_ids,
    const device bfloat* a,
    device bfloat* d,
    const constant uint& in_vec_size,
    const constant uint& out_vec_size,
    const constant uint& pairs,
    const constant uint& pairs_per_input_row,
    const uint num_shared SPECIALIZE,
    threadgroup float shared_results[8],
    const uint pair GROUPS(pairs),
    const uint output_tile_idx GROUPS(out_vec_size / 8),
    const uint simd_lane THREADS(32),
    const uint simd_group THREADS(8)
) {
  expert_gemv<gemm::GemvTile<1, 8, 32, 1, 8, 1>>(
      expert_ids[pair],
      num_shared,
      routed_codes,
      routed_scales,
      routed_experts,
      routed_code_scales,
      shared_codes,
      shared_scales,
      shared_experts,
      shared_code_scales,
      a + (ulong)(pair / pairs_per_input_row) * in_vec_size,
      nullptr,
      [](uint r) { return r; },
      d + (ulong)pair * out_vec_size,
      in_vec_size,
      out_vec_size,
      1u,
      shared_results,
      0u,
      output_tile_idx,
      simd_lane,
      simd_group
  );
}

// Grouped experts sort pairs by expert into chunks `(e, rows, row0)` of up to `CHUNK_ROWS` packed rows, so each chunk
// decodes its expert once. Shared chunks come first, then the `sync[0]` routed chunks; the rest are empty.
UZU_CONST uint CHUNK_ROWS = 32;

// Writes chunk `c`, each sorted row's expert and token, and each pair's sorted row for the combine.
KERNEL(TailBitingTrellisExpertGather)(
    const device uint* routes,
    const device uint* routed_chunks,
    const device uint* sync,
    device atomic_uint* next_row,
    device uint* sorted_experts,
    device uint* sorted_tokens,
    device uint* pair_rows,
    device uint* chunks,
    const constant uint& tokens,
    const constant uint& active,
    const constant uint& num_shared,
    const constant uint& total_chunks,
    threadgroup uint routed_row0[1],
    const uint chunk GROUPS(total_chunks),
    const uint i THREADS(32)
) {
  const uint per_expert = (tokens + CHUNK_ROWS - 1u) / CHUNK_ROWS;
  const uint shared_chunks = num_shared * per_expert;
  const bool shared = chunk < shared_chunks;
  if (!shared && chunk - shared_chunks >= sync[0]) {
    if (i == 0) {
      chunks[3u * chunk + 1u] = 0u;
    }
    return;
  }
  const device uint* routed_chunk = routed_chunks + 3u * (chunk - shared_chunks);
  const uint expert = shared ? chunk / per_expert : routed_chunk[0];
  const uint token0 = (chunk % per_expert) * CHUNK_ROWS;
  const uint count = shared ? min(CHUNK_ROWS, tokens - token0) : routed_chunk[2];
  if (i == 0) {
    routed_row0[0] = shared ? 0u : atomic_fetch_add_explicit(next_row, count, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint row0 = shared ? expert * tokens + token0 : num_shared * tokens + routed_row0[0];
  if (i == 0) {
    chunks[3u * chunk] = expert;
    chunks[3u * chunk + 1u] = count;
    chunks[3u * chunk + 2u] = row0;
  }
  if (i >= count) {
    return;
  }
  const uint route = shared ? 0u : routes[routed_chunk[1] + i];
  const uint token = shared ? token0 + i : route >> 8u;
  const uint slot = shared ? expert : route & 0xffu;
  pair_rows[token * active + slot] = row0 + i;
  sorted_experts[row0 + i] = expert;
  sorted_tokens[row0 + i] = token;
}

// Without an MXU: `d[r] = W~_e a[r]` for chunk `c`'s rows, eight at a time; `gather_input` reads `a[input_rows[r]]`.
KERNEL(TailBitingTrellisExpertGroupedGemv)(
    const device uint* routed_codes,
    const device half* routed_scales,
    const device uint* routed_experts,
    const device float* routed_code_scales,
    const device uint* shared_codes OPTIONAL(num_shared > 0),
    const device half* shared_scales OPTIONAL(num_shared > 0),
    const device uint* shared_experts OPTIONAL(num_shared > 0),
    const device float* shared_code_scales OPTIONAL(num_shared > 0),
    const device uint* chunks,
    const device uint* input_rows OPTIONAL(gather_input),
    const device bfloat* a,
    const device float* activation_sums,
    device bfloat* d,
    const constant uint& in_vec_size,
    const constant uint& out_vec_size,
    const constant uint& total_chunks,
    const uint num_shared SPECIALIZE,
    const bool gather_input SPECIALIZE,
    threadgroup float shared_results[128],
    const uint chunk GROUPS(total_chunks),
    const uint output_tile_idx GROUPS(out_vec_size / 16),
    const uint input_tile_idx GROUPS(4),
    const uint simd_lane THREADS(32),
    const uint simd_group THREADS(2)
) {
  const uint rows = chunks[3u * chunk + 1u];
  if (8u * input_tile_idx >= rows) {
    return;
  }
  const ulong row0 = chunks[3u * chunk + 2u];
  expert_gemv<gemm::GemvTile<8, 16, 8, 1, 2, 1>>(
      chunks[3u * chunk],
      num_shared,
      routed_codes,
      routed_scales,
      routed_experts,
      routed_code_scales,
      shared_codes,
      shared_scales,
      shared_experts,
      shared_code_scales,
      a,
      activation_sums,
      [&](uint r) { return gather_input ? input_rows[row0 + r] : uint(row0) + r; },
      d + row0 * out_vec_size,
      in_vec_size,
      out_vec_size,
      rows,
      shared_results,
      input_tile_idx,
      output_tile_idx,
      simd_lane,
      simd_group
  );
}

// With an MXU: `d[r] = W~_e a[r]` for chunk `c`'s rows, 16 output rows per simdgroup; `gather_input` as above.
KERNEL(TailBitingTrellisExpertGroupedNax)(
    const device uint* routed_codes,
    const device half* routed_scales,
    const device uint* routed_experts,
    const device float* routed_code_scales,
    const device uint* shared_codes OPTIONAL(num_shared > 0),
    const device half* shared_scales OPTIONAL(num_shared > 0),
    const device uint* shared_experts OPTIONAL(num_shared > 0),
    const device float* shared_code_scales OPTIONAL(num_shared > 0),
    const device uint* chunks,
    const device uint* input_rows OPTIONAL(gather_input),
    const device bfloat* a,
    const device float* activation_sums,
    device bfloat* d,
    const constant uint& in_vec_size,
    const constant uint& out_vec_size,
    const constant uint& total_chunks,
    const uint num_shared SPECIALIZE,
    const bool gather_input SPECIALIZE,
    const uint chunk GROUPS(total_chunks),
    const uint output_block GROUPS(out_vec_size / 64),
    const uint lane THREADS(32),
    const uint simd_group THREADS(4)
) {
  const uint rows = chunks[3u * chunk + 1u];
  if (rows == 0u) {
    return;
  }
  const uint expert = chunks[3u * chunk];
  const ulong row0 = chunks[3u * chunk + 2u];
  const bool shared = expert < num_shared;
  const uint local = shared ? expert : expert - num_shared;
  const device uint* entry = (shared ? shared_experts : routed_experts) + 2u * local;
  auto run = [&](auto code, auto panels) UZU_ALWAYS_INLINE {
    tail_biting_trellis::mma_output_tile<uint(decltype(code)::value), decltype(panels)::value>(
        (shared ? shared_codes : routed_codes) + entry[0],
        (shared ? shared_scales : routed_scales) + (ulong)local * out_vec_size,
        (shared ? shared_code_scales : routed_code_scales)[local],
        a,
        activation_sums,
        [&](uint r) {
          const uint row = uint(row0) + min(r, rows - 1u);
          return gather_input ? input_rows[row] : row;
        },
        d + row0 * out_vec_size,
        in_vec_size,
        out_vec_size,
        rows,
        64u * output_block + 16u * simd_group,
        lane
    );
  };
  const uint code_index = entry[1];
  auto run_code = [&](auto panels) UZU_ALWAYS_INLINE {
    const_for_loop<0, 9, 1>([&](auto code) UZU_ALWAYS_INLINE {
      if (code_index == uint(decltype(code)::value)) {
        run(code, panels);
      }
    });
  };
  if (rows > 16u) {
    run_code(uzu::integral_constant<uint, 2>{});
  } else {
    run_code(uzu::integral_constant<uint, 1>{});
  }
}

// `hidden[r] = H_BLOCK(s_down_in * up * silu(gate))` for `[up | gate] = s_up_out * H_128(up_gate[r])`, in f32.
template <uint BLOCK>
VARIANTS(BLOCK, 128, 256, 512, 1024, 2048, 4096)
KERNEL(TailBitingTrellisExpertActivation)(
    const device bfloat* up_gate,
    const device uint* up_output_signs,
    const device uint* down_input_signs,
    const device uint* experts,
    device bfloat* hidden,
    device float* sums OPTIONAL(write_sums),
    const constant uint& rows,
    const constant uint& hidden_dim,
    const bool write_sums SPECIALIZE,
    threadgroup float exchange[BLOCK],
    const uint row GROUPS(rows),
    const uint block GROUPS(hidden_dim / BLOCK),
    const uint thread_index THREADS(BLOCK / 8)
) {
  using namespace tail_biting_trellis;
  const uint first = block * BLOCK + thread_index * ROTATE_VALUES;
  const ulong expert = experts[row];
  const device bfloat* up_source = up_gate + (ulong)row * 2u * hidden_dim + first;
  float up[ROTATE_VALUES], gate[ROTATE_VALUES];
  METAL_PRAGMA_UNROLL
  for (uint j = 0; j < ROTATE_VALUES; j++) {
    up[j] = float(up_source[j]);
    gate[j] = float(up_source[hidden_dim + j]);
  }
  butterflies_in_lanes(up, thread_index % 32u, 16u);
  butterflies_in_lanes(gate, thread_index % 32u, 16u);
  const device uint* output_signs = up_output_signs + expert * (2u * hidden_dim / 32u);
  const device uint* input_signs = down_input_signs + expert * (hidden_dim / 32u);
  const float normalization = rsqrt(128.0f);
  float values[ROTATE_VALUES];
  METAL_PRAGMA_UNROLL
  for (uint j = 0; j < ROTATE_VALUES; j++) {
    const float u = up[j] * normalization * sign_of(output_signs, first + j);
    const float g = gate[j] * normalization * sign_of(output_signs, hidden_dim + first + j);
    values[j] = u * g / (1.0f + exp(-g)) * sign_of(input_signs, first + j);
  }
  butterflies_in_block<BLOCK>(values, thread_index, exchange);
  write_rotated<BLOCK>(
      values,
      hidden + (ulong)row * hidden_dim + first,
      sums + (ulong)row * (hidden_dim / 32u) + first / 32u,
      write_sums,
      thread_index
  );
}

// `output[t] = sum_slot scores[p] * s_down_out * H_128(down[row(p)])` in f32; `row(p)` is `pair_rows[p]` if sorted.
KERNEL(TailBitingTrellisExpertCombine)(
    const device bfloat* down,
    const device uint* down_output_signs,
    const device uint* expert_ids,
    const device float* scores,
    const device uint* pair_rows OPTIONAL(sorted),
    device bfloat* output,
    const constant uint& tokens,
    const constant uint& active,
    const constant uint& model_dim,
    const bool sorted SPECIALIZE,
    const uint token GROUPS(tokens),
    const uint group GROUPS(model_dim / 512),
    const uint thread_index THREADS(64)
) {
  using namespace tail_biting_trellis;
  const uint first = group * 512u + thread_index * ROTATE_VALUES;
  float sums[ROTATE_VALUES] = {};
  for (uint slot = 0; slot < active; slot++) {
    const uint pair = token * active + slot;
    const device bfloat* source = down + (ulong)(sorted ? pair_rows[pair] : pair) * model_dim + first;
    float values[ROTATE_VALUES];
    METAL_PRAGMA_UNROLL
    for (uint j = 0; j < ROTATE_VALUES; j++) {
      values[j] = float(source[j]);
    }
    butterflies_in_lanes(values, thread_index % 32u, 16u);
    const device uint* signs = down_output_signs + (ulong)expert_ids[pair] * (model_dim / 32u);
    const float weight = scores[pair] * rsqrt(128.0f);
    METAL_PRAGMA_UNROLL
    for (uint j = 0; j < ROTATE_VALUES; j++) {
      sums[j] += weight * sign_of(signs, first + j) * values[j];
    }
  }
  device bfloat* target = output + (ulong)token * model_dim + first;
  METAL_PRAGMA_UNROLL
  for (uint j = 0; j < ROTATE_VALUES; j++) {
    target[j] = bfloat(sums[j]);
  }
}
