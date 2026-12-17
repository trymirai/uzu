#include "../common/dsl.h"
#include "../generated/moe.h"
#include "../matmul/tail_biting_trellis/tail_biting_trellis_gemv.h"
#include "../matmul/tail_biting_trellis/tail_biting_trellis_rotate.h"

using namespace metal;
using namespace uzu;

struct ExpertMatrix {
  const device uint* codes;
  const device half* scales;
  float code_scale;
  uint code_index;
};

METAL_FUNC ExpertMatrix
expert_matrix(const constant uzu::moe::MoeWeights& weights, bool is_down, uint num_shared, uint expert, uint rows) {
  const bool shared = expert < num_shared;
  const uint local = shared ? expert : expert - num_shared;
  auto pick = [&](auto s_up, auto r_up, auto s_dn, auto r_dn) {
    return is_down ? (shared ? s_dn : r_dn) : (shared ? s_up : r_up);
  };
  // `(word offset, code index)` per expert.
  const uint2 entry = reinterpret_cast<const device uint2*>(pick(
      weights.shared_up_zero_points,
      weights.routed_up_zero_points,
      weights.shared_down_zero_points,
      weights.routed_down_zero_points
  ))[local];
  return {
      reinterpret_cast<const device uint*>(pick(
          weights.shared_up_weights,
          weights.routed_up_weights,
          weights.shared_down_weights,
          weights.routed_down_weights
      )) + entry.x,
      reinterpret_cast<const device half*>(pick(
          weights.shared_up_scales,
          weights.routed_up_scales,
          weights.shared_down_scales,
          weights.routed_down_scales
      )) + size_t(local) * rows,
      pick(
          weights.shared_up_global_scales,
          weights.routed_up_global_scales,
          weights.shared_down_global_scales,
          weights.routed_down_global_scales
      )[local],
      entry.y,
  };
}

// `d[p] = W~_e a[p / pairs_per_input_row]` for `e = expert_ids[p]`.
KERNEL(TailBitingTrellisExpertGemv)(
    const constant uzu::moe::MoeWeights& weights,
    const device uint* expert_ids,
    const device bfloat* a,
    device bfloat* d,
    const constant uint& in_vec_size,
    const constant uint& out_vec_size,
    const constant uint& pairs,
    const constant uint& pairs_per_input_row,
    const uint num_shared SPECIALIZE,
    const bool is_down SPECIALIZE,
    const uint pair GROUPS(pairs),
    const uint output_tile_idx GROUPS(out_vec_size / 8),
    const uint simd_lane THREADS(METAL_SIMD_SIZE),
    const uint simd_group THREADS(8)
) {
  const ExpertMatrix matrix = expert_matrix(weights, is_down, num_shared, expert_ids[pair], out_vec_size);
  const device bfloat* a_row = a + size_t(pair / pairs_per_input_row) * in_vec_size;
  device bfloat* d_row = d + size_t(pair) * out_vec_size;
  const_for_loop<0, 9, 1>([&](auto code) UZU_ALWAYS_INLINE {
    if (matrix.code_index == uint(decltype(code)::value)) {
      tail_biting_trellis::gemv<uint(decltype(code)::value), gemm::GemvTile<1, 8, 32, 1, 8, 1>>(
          matrix.codes,
          matrix.scales,
          a_row,
          nullptr,
          [](uint r) { return r; },
          d_row,
          in_vec_size,
          out_vec_size,
          out_vec_size,
          1u,
          matrix.code_scale,
          0u,
          output_tile_idx,
          simd_lane,
          simd_group
      );
    }
  });
}

// `hidden[r] = H_128(s_down_in * up * silu(gate))` for `[up | gate] = s_up_out * H_128(up_gate[r])`, in f32.
KERNEL(TailBitingTrellisExpertActivation)(
    const device bfloat* up_gate,
    const constant uzu::moe::MoeWeights& weights,
    const device uint* experts,
    device bfloat* hidden,
    const constant uint& rows,
    const constant uint& hidden_dim,
    const uint row GROUPS(rows),
    const uint group GROUPS(hidden_dim / 512),
    const uint thread_index THREADS(64)
) {
  using namespace tail_biting_trellis;
  const uint first = group * 512u + thread_index * ROTATE_VALUES;
  const ushort lane = ushort(thread_index % METAL_SIMD_SIZE);
  const uint expert = experts[row];
  const device bfloat* up_source = up_gate + size_t(row) * 2u * hidden_dim + first;
  alignas(16) float up[ROTATE_VALUES];
  alignas(16) float gate[ROTATE_VALUES];
  METAL_PRAGMA_UNROLL
  for (uint j = 0; j < ROTATE_VALUES; j++) {
    up[j] = float(up_source[j]);
    gate[j] = float(up_source[hidden_dim + j]);
  }
  hadamard::simdgroup_transform<ROTATE_VALUES, ROTATE_LANES, ROTATE_LANES - 1, false>(lane, up);
  hadamard::simdgroup_transform<ROTATE_VALUES, ROTATE_LANES, ROTATE_LANES - 1, false>(lane, gate);
  const device uint* output_signs =
      reinterpret_cast<const device uint*>(weights.up_output_signs) + size_t(expert) * (2u * hidden_dim / 32u);
  const device uint* input_signs =
      reinterpret_cast<const device uint*>(weights.down_input_signs) + size_t(expert) * (hidden_dim / 32u);
  const float normalization = rsqrt(128.0f);
  alignas(16) float values[ROTATE_VALUES];
  METAL_PRAGMA_UNROLL
  for (uint j = 0; j < ROTATE_VALUES; j++) {
    const float u = up[j] * normalization * sign_of(output_signs, first + j);
    const float g = gate[j] * normalization * sign_of(output_signs, hidden_dim + first + j);
    values[j] = u * g / (1.0f + exp(-g)) * sign_of(input_signs, first + j);
  }
  hadamard::simdgroup_transform<ROTATE_VALUES, ROTATE_LANES, ROTATE_LANES - 1, false>(lane, values);
  write_rotated(values, hidden + size_t(row) * hidden_dim + first, nullptr, false, thread_index);
}

// `output[t] = sum_slot scores[p] * s_down_out * H_128(down[p])` in f32.
KERNEL(TailBitingTrellisExpertCombine)(
    const device bfloat* down,
    const constant uzu::moe::MoeWeights& weights,
    const device uint* expert_ids,
    const device float* scores,
    device bfloat* output,
    const constant uint& tokens,
    const constant uint& active,
    const constant uint& model_dim,
    const uint token GROUPS(tokens),
    const uint group GROUPS(model_dim / 512),
    const uint thread_index THREADS(64)
) {
  using namespace tail_biting_trellis;
  const uint first = group * 512u + thread_index * ROTATE_VALUES;
  const ushort lane = ushort(thread_index % METAL_SIMD_SIZE);
  const device uint* down_output_signs = reinterpret_cast<const device uint*>(weights.down_output_signs);
  float sums[ROTATE_VALUES] = {};
  for (uint slot = 0; slot < active; slot++) {
    const uint pair = token * active + slot;
    const device bfloat* source = down + size_t(pair) * model_dim + first;
    alignas(16) float values[ROTATE_VALUES];
    METAL_PRAGMA_UNROLL
    for (uint j = 0; j < ROTATE_VALUES; j++) {
      values[j] = float(source[j]);
    }
    hadamard::simdgroup_transform<ROTATE_VALUES, ROTATE_LANES, ROTATE_LANES - 1, false>(lane, values);
    const device uint* signs = down_output_signs + size_t(expert_ids[pair]) * (model_dim / 32u);
    const float weight = scores[pair] * rsqrt(128.0f);
    METAL_PRAGMA_UNROLL
    for (uint j = 0; j < ROTATE_VALUES; j++) {
      sums[j] += weight * sign_of(signs, first + j) * values[j];
    }
  }
  device bfloat* target = output + size_t(token) * model_dim + first;
  METAL_PRAGMA_UNROLL
  for (uint j = 0; j < ROTATE_VALUES; j++) {
    target[j] = bfloat(sums[j]);
  }
}
