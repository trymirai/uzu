#include <metal_stdlib>
#include "../common/dsl.h"
#include "../matmul/tail_biting_trellis/tail_biting_trellis_gemv.h"

using namespace metal;
using namespace uzu;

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
  using Tile = gemm::GemvTile<1, 8, 32, 1, 8, 1>;
  const uint expert = expert_ids[pair];
  const bool shared = expert < num_shared;
  const uint local = shared ? expert : expert - num_shared;
  const device uint* entry = (shared ? shared_experts : routed_experts) + 2u * local;
  const device uint* codes = (shared ? shared_codes : routed_codes) + entry[0];
  const device half* scales = (shared ? shared_scales : routed_scales) + (ulong)local * out_vec_size;
  const float code_scale = (shared ? shared_code_scales : routed_code_scales)[local];
  const device bfloat* input = a + (ulong)(pair / pairs_per_input_row) * in_vec_size;
  device bfloat* output = d + (ulong)pair * out_vec_size;
  const uint code_index = entry[1];
  const_for_loop<0, 7, 1>([&](auto code) UZU_ALWAYS_INLINE {
    if (code_index == uint(decltype(code)::value)) {
      tail_biting_trellis::gemv<uint(decltype(code)::value), Tile>(
          codes,
          scales,
          input,
          nullptr,
          output,
          in_vec_size,
          out_vec_size,
          out_vec_size,
          1u,
          code_scale,
          shared_results,
          0u,
          output_tile_idx,
          simd_lane,
          simd_group
      );
    }
  });
}

KERNEL(TailBitingTrellisExpertActivation)(
    const device bfloat* up_gate,
    device bfloat* hidden,
    const constant uint& pairs,
    const constant uint& hidden_dim,
    const uint pair GROUPS(pairs),
    const uint group GROUPS(hidden_dim.div_ceil(256)),
    const uint lane THREADS(256)
) {
  const uint h = group * 256u + lane;
  if (h >= hidden_dim) {
    return;
  }
  const device bfloat* row = up_gate + (ulong)pair * 2u * hidden_dim;
  const float up = float(row[h]);
  const float gate = float(row[hidden_dim + h]);
  hidden[(ulong)pair * hidden_dim + h] = bfloat(up * gate / (1.0f + exp(-gate)));
}

KERNEL(TailBitingTrellisExpertCombine)(
    const device bfloat* down,
    const device float* scores,
    device bfloat* output,
    const constant uint& tokens,
    const constant uint& active,
    const constant uint& model_dim,
    const uint token GROUPS(tokens),
    const uint group GROUPS(model_dim.div_ceil(256)),
    const uint lane THREADS(256)
) {
  const uint n = group * 256u + lane;
  if (n >= model_dim) {
    return;
  }
  float sum = 0.0f;
  for (uint slot = 0; slot < active; slot++) {
    const uint pair = token * active + slot;
    sum += scores[pair] * float(down[(ulong)pair * model_dim + n]);
  }
  output[(ulong)token * model_dim + n] = bfloat(sum);
}
