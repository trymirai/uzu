#include <metal_stdlib>
#include "../common/defines.h"
#include "../common/dsl.h"
#include "../hadamard_transform/hadamard_transform.h"
#include "kv_layout.h"
#include "int8_quantization.h"
#include "rope.h"
#include "../generated/qkv_norm.h"
#include "../generated/rope.h"
#include "../generated/trie.h"
#include "../vision/patch_grid.h"

namespace kv_layout = uzu::kv_layout;
using uzu::rope::RoPEKind;

template <typename T>
METAL_FUNC T prepare_norm(
    T value,
    uint channel,
    float row_scale,
    const device float* scales,
    bool has_scales,
    bool enabled,
    bool full_layer,
    float scale_offset
) {
  if (!enabled) {
    return value;
  }
  const float normalized = float(value) * row_scale;
  if (!has_scales) {
    return T(normalized);
  }
  const float scale = scales[channel] + scale_offset;
  if (full_layer) {
    return T(normalized * scale);
  }
  return T(T(normalized) * T(scale));
}

template <typename ElementT, uint HEAD_DIM>
VARIANTS(ElementT, bfloat, float)
VARIANTS(HEAD_DIM, 64, 128, 256, 512)
PUBLIC KERNEL(AttentionPrepare)(
    const device ElementT* qkvg, // [token, input_row_stride], with an optional trailing gate
    device int8_t* q_codes OPTIONAL(has_queries),
    device bfloat* q_scales OPTIONAL(has_queries),
    device int8_t* k_codes OPTIONAL(append_kv),
    device bfloat* k_scales OPTIONAL(append_kv),
    device uchar* v_codes OPTIONAL(append_kv && !pool_keys),
    device bfloat* v_scales OPTIONAL(append_kv && !pool_keys),
    const device float* rope_inverse_frequencies OPTIONAL(rope_kind != RoPEKind::None),
    const device float* query_norm_scales OPTIONAL(has_query_norm_scales),
    const device float* key_norm_scales OPTIONAL(has_key_norm_scales),
    const device float* value_norm_scales OPTIONAL(has_value_norm_scales),
    const device int* block_token_rows OPTIONAL(pool_keys),
    device ElementT* raw_keys OPTIONAL(pool_keys),
    const constant uzu::qkv_norm::QKVNormParams& norm_params,
    const constant uint32_t& num_q_heads,
    const constant float& rope_scale OPTIONAL(rope_kind != RoPEKind::None),
    const constant uint32_t& rope_position_offset OPTIONAL(rope_kind != RoPEKind::None),
    const constant uzu::rope::RoPEGridParams& rope_grid OPTIONAL(rope_kind == RoPEKind::ContiguousGrid || rope_kind == RoPEKind::InterleavedGrid),
    const constant uint32_t& kv_token_offset,
    const constant uint32_t& input_row_stride,
    const constant uint32_t& suffix_length,
    const constant uint32_t& prefix_tokens OPTIONAL(pool_keys),
    const constant uint32_t& log_scaling_position_offset OPTIONAL(has_log_scaling),
    const device uzu::trie::TrieNode* trie OPTIONAL(has_trie),
    device uint* raw_rope_coordinates OPTIONAL(pool_keys && (rope_kind == RoPEKind::ContiguousGrid || rope_kind == RoPEKind::InterleavedGrid)),
    const device float* relative_profiles OPTIONAL(has_relative_bias),
    device bfloat* relative_logits OPTIONAL(has_relative_bias),
    const RoPEKind rope_kind SPECIALIZE,
    const uint32_t rope_class_rows SPECIALIZE,
    const uint32_t rope_dim SPECIALIZE_IF(rope_kind != RoPEKind::None),
    const uint32_t num_kv_heads SPECIALIZE,
    const uint32_t backend_opaque_layout SPECIALIZE,
    const bool append_kv SPECIALIZE,
    const bool has_queries SPECIALIZE,
    const bool has_query_norm_scales SPECIALIZE,
    const bool has_key_norm_scales SPECIALIZE,
    const bool has_value_norm_scales SPECIALIZE,
    const bool pool_keys SPECIALIZE,
    const uint32_t compression_ratio SPECIALIZE,
    const bool has_trie SPECIALIZE,
    const bool has_relative_bias SPECIALIZE,
    const uint32_t relative_channels SPECIALIZE_IF(has_relative_bias),
    const uint32_t relative_extent SPECIALIZE_IF(has_relative_bias),
    const uint32_t relative_offset SPECIALIZE_IF(has_relative_bias),
    const float relative_clip_threshold SPECIALIZE_IF(has_relative_bias),
    const float relative_clip_epsilon SPECIALIZE_IF(has_relative_bias),
    const bool has_log_scaling SPECIALIZE,
    const float log_scaling_alpha SPECIALIZE_IF(has_log_scaling),
    const uint32_t log_scaling_position_floor SPECIALIZE_IF(has_log_scaling),
    threadgroup float pooled_key OPTIONAL(pool_keys)[HEAD_DIM],
    const uint32_t token_idx GROUPS(suffix_length),
    const uint32_t head_idx GROUPS(num_q_heads + num_kv_heads * (if pool_keys { 1 } else { 2 })),
    const uint32_t lane THREADS(METAL_SIMD_SIZE)
) {
  constexpr ushort VALUES_PER_LANE = HEAD_DIM / METAL_SIMD_SIZE;
  const kv_layout::KVShape shape{HEAD_DIM, num_kv_heads, static_cast<kv_layout::KVLayout>(backend_opaque_layout)};
  // The modulo tells the compiler the range, so channel offsets fold to constants.
  const ushort lane_index = ushort(lane % METAL_SIMD_SIZE);
  const bool is_query = has_queries && head_idx < num_q_heads;
  if (!append_kv && !is_query) {
    return;
  }
  const size_t query_row = is_query ? size_t(head_idx) * suffix_length + token_idx : 0;
  const bool is_key = !is_query && head_idx < num_q_heads + num_kv_heads;
  const bool is_pooled_key = pool_keys && is_key;
  const uint32_t kv_head = is_key ? head_idx - num_q_heads : head_idx - num_q_heads - num_kv_heads;

  const uint token_height = has_trie ? trie[token_idx].height : token_idx;
  const device ElementT* head = qkvg + size_t(token_idx) * input_row_stride + size_t(head_idx) * HEAD_DIM;
  const uint norm_index = is_query ? 0 : is_key ? 1 : 2;
  const uint32_t norm_op = norm_params.op[norm_index];
  const bool norm_enabled = norm_op != uint32_t(uzu::qkv_norm::QKVL2Op::None);
  const bool norm_full_layer = norm_params.full_layer[norm_index];
  const float norm_scale_offset = norm_params.scale_offset[norm_index];
  const bool has_scales = is_query ? has_query_norm_scales : is_key ? has_key_norm_scales : has_value_norm_scales;
  const device float* norm_scales = nullptr;
  if (has_scales) {
    norm_scales = is_query ? query_norm_scales : is_key ? key_norm_scales : value_norm_scales;
  }
  const bool has_mrope = rope_kind == RoPEKind::ContiguousGrid || rope_kind == RoPEKind::InterleavedGrid;
  if (is_pooled_key) {
    // One key head: cached partial block, then one raw row per draft node.
    const uint tail_rows = compression_ratio - 1;
    if (has_mrope && lane == 0) {
      const uint3 coordinates = mrope_coordinates(rope_grid, rope_class_rows, rope_position_offset, token_height);
      for (uint axis = 0; axis < 3; ++axis)
        raw_rope_coordinates[(tail_rows + token_idx) * 3 + axis] = coordinates[axis];
    }
    const uint block_start = prefix_tokens - prefix_tokens % compression_ratio;
    const uint position = prefix_tokens + token_height;
    const bool completes_block = (position + 1) % compression_ratio == 0;
    METAL_PRAGMA_UNROLL
    for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
      const uint channel = lane * VALUES_PER_LANE + v;
      raw_keys[size_t(tail_rows + token_idx) * HEAD_DIM + channel] = head[channel];
      if (!completes_block)
        k_codes[shape.k_code_index(kv_token_offset + token_idx, kv_head, channel)] = 0;
    }
    if (!completes_block) {
      if (lane == 0)
        k_scales[shape.scale_index(kv_token_offset + token_idx, kv_head)] = bfloat(1.0f);
      return;
    }
    float sums[VALUES_PER_LANE] = {};
    METAL_PRAGMA_UNROLL
    for (uint i = 0; i < compression_ratio; ++i) {
      const uint slot = uint(block_token_rows[token_idx * compression_ratio + i]);
      const device ElementT* row =
          slot >= prefix_tokens ? qkvg + size_t(slot - prefix_tokens) * input_row_stride + size_t(head_idx) * HEAD_DIM
                                : raw_keys + size_t(slot - block_start) * HEAD_DIM;
      METAL_PRAGMA_UNROLL
      for (ushort v = 0; v < VALUES_PER_LANE; ++v)
        sums[v] += float(row[lane * VALUES_PER_LANE + v]);
    }
    METAL_PRAGMA_UNROLL
    for (ushort v = 0; v < VALUES_PER_LANE; ++v)
      pooled_key[lane * VALUES_PER_LANE + v] = float(ElementT(sums[v] / compression_ratio));
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  const auto input = [&](uint channel) { return is_pooled_key ? ElementT(pooled_key[channel]) : head[channel]; };
  float row_scale = 1.0f;
  if (norm_enabled) {
    float sum = 0.0f;
    METAL_PRAGMA_UNROLL
    for (uint base = lane * 4; base < HEAD_DIM; base += METAL_SIMD_SIZE * 4) {
      METAL_PRAGMA_UNROLL
      for (uint i = 0; i < 4; ++i) {
        const float value = float(input(base + i));
        sum += value * value;
      }
    }
    const float sum_sq = simd_sum(sum);
    const float epsilon = norm_params.epsilon[norm_index];
    row_scale = norm_op == uint32_t(uzu::qkv_norm::QKVL2Op::Clip)
                    ? min(1.0f, norm_params.clip_threshold[norm_index] / (sqrt(sum_sq) + epsilon))
                    : rsqrt(sum_sq / float(HEAD_DIM) + epsilon);
  }

  const bool has_rope = rope_kind != RoPEKind::None;
  uint32_t rope_position = !has_rope ? 0
                           : is_pooled_key
                               ? max(prefix_tokens + token_height + 1, compression_ratio) - compression_ratio
                               : rope_position_offset + token_height;
  uint32_t grid_row = 0;
  uint32_t grid_column = 0;
  if (has_mrope) {
    const bool is_cached_block_start = is_pooled_key && rope_position < prefix_tokens;
    const uint3 coordinates = is_cached_block_start
                                  ? uint3(raw_rope_coordinates[0], raw_rope_coordinates[1], raw_rope_coordinates[2])
                                  : mrope_coordinates(
                                        rope_grid,
                                        rope_class_rows,
                                        rope_position_offset,
                                        is_pooled_key ? rope_position - prefix_tokens : token_height
                                    );
    rope_position = coordinates.x;
    grid_column = coordinates.y;
    grid_row = coordinates.z;
  }

  const auto normalized = [&](uint channel) {
    return prepare_norm(
        input(channel),
        channel,
        row_scale,
        norm_scales,
        has_scales,
        norm_enabled,
        norm_full_layer,
        norm_scale_offset
    );
  };
  const uint half_dim = rope_dim / 2;
  const bool paired_in_lane = half_dim % METAL_SIMD_SIZE == 0;
  float values[VALUES_PER_LANE];
  METAL_PRAGMA_UNROLL
  for (ushort value_index = 0; value_index < VALUES_PER_LANE; ++value_index) {
    const uint channel = value_index * METAL_SIMD_SIZE + lane_index;
    if (!has_rope || !(is_query || is_key) || channel >= rope_dim) {
      values[value_index] = float(normalized(channel));
      continue;
    }
    // the first half writes both channels of each pair
    if (paired_in_lane && channel >= half_dim) {
      continue;
    }

    uint32_t position = rope_position;
    if (has_mrope) {
      position += mrope_axis_offset(
          channel % half_dim,
          half_dim,
          grid_row,
          grid_column,
          rope_grid.height_pairs,
          rope_grid.width_pairs,
          rope_kind == RoPEKind::InterleavedGrid
      );
    }
    const uint paired_channel = channel < half_dim ? channel + half_dim : channel - half_dim;
    const float element = float(normalized(channel));
    const float paired = float(normalized(paired_channel));
    if (paired_in_lane) {
      const float angle = float(position) * rope_inverse_frequencies[channel];
      const float2 rotated = rope_rotate_pair(float2(element, paired), angle, rope_scale);
      values[value_index] = float(ElementT(rotated.x));
      values[value_index + half_dim / METAL_SIMD_SIZE] = float(ElementT(rotated.y));
    } else {
      values[value_index] = float(
          ElementT(rope_rotate(element, paired, rope_inverse_frequencies, rope_scale, position, channel, rope_dim))
      );
    }
  }

  METAL_PRAGMA_UNROLL
  for (ushort value_index = 0; value_index < VALUES_PER_LANE; ++value_index) {
    values[value_index] *= kv_layout::rotation_sign(value_index * METAL_SIMD_SIZE + lane_index);
  }
  hadamard::simdgroup_transform<VALUES_PER_LANE, METAL_SIMD_SIZE>(lane_index, values);

  int codes[VALUES_PER_LANE];
  const bfloat scale = kv_quantize_row<VALUES_PER_LANE>(values, codes);

  const uint32_t key = kv_token_offset + token_idx;
  const size_t scale_index = is_query ? query_row : shape.scale_index(key, kv_head);
  if (is_query) {
    METAL_PRAGMA_UNROLL
    for (ushort value_index = 0; value_index < VALUES_PER_LANE; ++value_index) {
      q_codes[scale_index * HEAD_DIM + value_index * METAL_SIMD_SIZE + lane_index] = int8_t(codes[value_index]);
    }
  } else if (is_key) {
    METAL_PRAGMA_UNROLL
    for (ushort value_index = 0; value_index < VALUES_PER_LANE; ++value_index) {
      k_codes[shape.k_code_index(key, kv_head, value_index * METAL_SIMD_SIZE + lane_index)] =
          int8_t(codes[value_index]);
    }
  } else {
    METAL_PRAGMA_UNROLL
    for (ushort value_index = 0; value_index < VALUES_PER_LANE; ++value_index) {
      v_codes[shape.v_code_index(key, kv_head, value_index * METAL_SIMD_SIZE + lane_index)] =
          uchar(codes[value_index] + kv_layout::V_CODE_BIAS);
    }
  }
  float log_scale = 1.0f;
  if (has_log_scaling && is_query) {
    const float position = float(log_scaling_position_offset + token_height + 1u);
    log_scale += log_scaling_alpha * precise::log(max(position / float(log_scaling_position_floor), 1.0f));
  }
  if (lane_index == 0) {
    (is_query ? q_scales : is_key ? k_scales : v_scales)[scale_index] = bfloat(float(scale) * log_scale);
  }
  if (has_relative_bias && is_query) {
    const device ElementT* states =
        qkvg + size_t(token_idx) * input_row_stride + relative_offset + head_idx * relative_channels;
    float squares = 0.0f;
    for (uint channel = lane_index; channel < relative_channels; channel += METAL_SIMD_SIZE) {
      const float state = float(states[channel]);
      squares = fma(state, state, squares);
    }
    const float factor =
        min(relative_clip_threshold / (precise::sqrt(simd_sum(squares)) + relative_clip_epsilon), 1.0f) * log_scale;
    device bfloat* logits = relative_logits + (size_t(token_idx) * num_q_heads + head_idx) * relative_extent;
    for (uint distance = lane_index; distance < relative_extent; distance += METAL_SIMD_SIZE) {
      float logit = 0.0f;
      for (uint channel = 0; channel < relative_channels; ++channel) {
        logit = fma(float(states[channel]) * factor, relative_profiles[channel * relative_extent + distance], logit);
      }
      logits[distance] = bfloat(logit);
    }
  }
}
