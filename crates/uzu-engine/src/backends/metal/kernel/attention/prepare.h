#pragma once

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

template <typename T>
METAL_FUNC T prepare_norm(T value, float scale, float row_scale, bool has_scales, bool enabled, bool full_layer) {
  if (!enabled) {
    return value;
  }
  const float normalized = float(value) * row_scale;
  if (!has_scales) {
    return T(normalized);
  }
  if (full_layer) {
    return T(normalized * scale);
  }
  return T(T(normalized) * T(scale));
}

template <typename ElementT, uint HEAD_DIM, bool PAIRED_IN_LANE = false>
METAL_FUNC void prepare_head(
    const device ElementT* qkvg,
    device int8_t* q_codes,
    device bfloat* q_scales,
    device int8_t* k_codes,
    device bfloat* k_scales,
    device uchar* v_codes,
    device bfloat* v_scales,
    const device float* rope_inverse_frequencies,
    const device float* query_norm_scales,
    const device float* key_norm_scales,
    const device float* value_norm_scales,
    const device int* block_token_rows,
    device ElementT* raw_keys,
    const constant uzu::qkv_norm::QKVNormParams& norm_params,
    uint32_t num_q_heads,
    uint32_t rope_dim,
    float rope_scale,
    uint32_t rope_position_offset,
    const constant uzu::rope::RoPEGridParams& rope_grid,
    uint32_t kv_token_offset,
    uint32_t input_row_stride,
    uint32_t suffix_length,
    uint32_t query_rows,
    uint32_t prefix_tokens,
    const device uzu::trie::TrieNode* trie,
    device uint* raw_rope_coordinates,
    RoPEKind rope_kind,
    uint32_t num_kv_heads,
    uint32_t backend_opaque_layout,
    bool append_kv,
    bool has_queries,
    bool has_query_norm_scales,
    bool has_key_norm_scales,
    bool has_value_norm_scales,
    bool pool_keys,
    uint32_t compression_ratio,
    bool has_trie,
    threadgroup float* pooled_key,
    uint32_t token_idx,
    uint32_t head_idx,
    uint32_t lane
) {
  constexpr ushort VALUES_PER_LANE = HEAD_DIM / METAL_SIMD_SIZE;
  const kv_layout::KVShape shape{HEAD_DIM, num_kv_heads, static_cast<kv_layout::KVLayout>(backend_opaque_layout)};
  const ushort lane_index = ushort(lane);
  const bool is_query = has_queries && head_idx < num_q_heads;
  if (!append_kv && !is_query) {
    return;
  }
  const uint32_t gqa_factor = num_q_heads / num_kv_heads;
  const size_t query_row =
      is_query ? size_t(head_idx / gqa_factor) * query_rows + size_t(head_idx % gqa_factor) * suffix_length + token_idx
               : 0;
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
      const uint3 coordinates = mrope_coordinates(rope_grid, rope_position_offset, token_height, pool_keys);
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
  // A rotation of 64 channels pairs channel c with c + 32, which sit in the same lane: one sincos serves both, and the
  // loads, the position and the sincos do not wait for the norm sum.
  const bool paired_in_lane =
      PAIRED_IN_LANE && rope_kind != RoPEKind::None && (is_query || is_key) && rope_dim == 2 * METAL_SIMD_SIZE;
  ElementT loaded[VALUES_PER_LANE];
  float scale_terms[VALUES_PER_LANE];
  float cos_scaled = 0.0f;
  float sin_scaled = 0.0f;
  if (paired_in_lane) {
    METAL_PRAGMA_UNROLL
    for (ushort value_index = 0; value_index < VALUES_PER_LANE; ++value_index) {
      const uint32_t channel = value_index * METAL_SIMD_SIZE + lane_index;
      loaded[value_index] = input(channel);
      scale_terms[value_index] = has_scales ? norm_scales[channel] + norm_scale_offset : 0.0f;
    }
    const float inverse_frequency = rope_inverse_frequencies[lane_index];
    uint32_t position = is_pooled_key ? max(prefix_tokens + token_height + 1, compression_ratio) - compression_ratio
                                      : rope_position_offset + token_height;
    if (has_mrope) {
      const bool is_cached_block_start = is_pooled_key && position < prefix_tokens;
      const uint3 coordinates = is_cached_block_start
                                    ? uint3(raw_rope_coordinates[0], raw_rope_coordinates[1], raw_rope_coordinates[2])
                                    : mrope_coordinates(
                                          rope_grid,
                                          rope_position_offset,
                                          is_pooled_key ? position - prefix_tokens : token_height,
                                          pool_keys
                                      );
      position = coordinates.x + mrope_axis_offset(
                                     lane_index,
                                     METAL_SIMD_SIZE,
                                     coordinates.z,
                                     coordinates.y,
                                     rope_grid.height_pairs,
                                     rope_grid.width_pairs,
                                     rope_kind == RoPEKind::InterleavedGrid
                                 );
    }
    float cos_val;
    const float sin_val = metal::precise::sincos(float(position) * inverse_frequency, cos_val);
    cos_scaled = cos_val * rope_scale;
    sin_scaled = sin_val * rope_scale;
  }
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

  float values[VALUES_PER_LANE];
  if (paired_in_lane) {
    METAL_PRAGMA_UNROLL
    for (ushort value_index = 0; value_index < VALUES_PER_LANE; ++value_index) {
      values[value_index] = float(prepare_norm(
          loaded[value_index],
          scale_terms[value_index],
          row_scale,
          has_scales,
          norm_enabled,
          norm_full_layer
      ));
    }
    const float low = values[0];
    const float high = values[1];
    values[0] = float(ElementT(low * cos_scaled + (-high) * sin_scaled));
    values[1] = float(ElementT(high * cos_scaled + low * sin_scaled));
  } else {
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
                                          rope_position_offset,
                                          is_pooled_key ? rope_position - prefix_tokens : token_height,
                                          pool_keys
                                      );
      rope_position = coordinates.x;
      grid_column = coordinates.y;
      grid_row = coordinates.z;
    }

    METAL_PRAGMA_UNROLL
    for (ushort value_index = 0; value_index < VALUES_PER_LANE; ++value_index) {
      const uint32_t channel = value_index * METAL_SIMD_SIZE + lane_index;
      ElementT element = prepare_norm(
          input(channel),
          channel,
          row_scale,
          norm_scales,
          has_scales,
          norm_enabled,
          norm_full_layer,
          norm_scale_offset
      );
      if (has_rope && (is_query || is_key) && channel < rope_dim) {
        const uint half_dim = rope_dim / 2;
        const uint paired_channel = channel < half_dim ? channel + half_dim : channel - half_dim;
        const float paired = float(prepare_norm(
            input(paired_channel),
            paired_channel,
            row_scale,
            norm_scales,
            has_scales,
            norm_enabled,
            norm_full_layer,
            norm_scale_offset
        ));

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
        element = ElementT(
            rope_rotate(float(element), paired, rope_inverse_frequencies, rope_scale, position, channel, rope_dim)
        );
      }
      values[value_index] = float(element);
    }
  }

  METAL_PRAGMA_UNROLL
  for (ushort value_index = 0; value_index < VALUES_PER_LANE; ++value_index) {
    values[value_index] *= kv_layout::rotation_sign(value_index * METAL_SIMD_SIZE + lane_index);
  }
  hadamard::simdgroup_transform<VALUES_PER_LANE, METAL_SIMD_SIZE>(lane_index, values);

  int codes[VALUES_PER_LANE];
  const bfloat scale = kv_quantize_row<VALUES_PER_LANE>(values, codes, pool_keys);

  const uint32_t key = kv_token_offset + token_idx;
  const size_t scale_index = is_query ? query_row : shape.scale_index(key, kv_head);
  METAL_PRAGMA_UNROLL
  for (ushort value_index = 0; value_index < VALUES_PER_LANE; ++value_index) {
    const uint32_t channel = value_index * METAL_SIMD_SIZE + lane_index;
    if (is_query) {
      q_codes[scale_index * HEAD_DIM + channel] = int8_t(codes[value_index]);
    } else if (is_key) {
      k_codes[shape.k_code_index(key, kv_head, channel)] = int8_t(codes[value_index]);
    } else {
      v_codes[shape.v_code_index(key, kv_head, channel)] = uchar(codes[value_index] + kv_layout::V_CODE_BIAS);
    }
  }
  if (lane_index == 0) {
    (is_query ? q_scales : is_key ? k_scales : v_scales)[scale_index] = scale;
  }
}
