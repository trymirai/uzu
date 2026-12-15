#pragma once

#include <metal_stdlib>
#include "../common/defines.h"
#include "../generated/rope.h"
#include "../vision/patch_grid.h"

METAL_FUNC float rope_rotate(
    float element,
    float paired,
    const device float* inverse_frequencies,
    float scale,
    uint32_t position,
    uint32_t channel,
    uint32_t rope_dim
) {
  const uint32_t half_rope_dim = rope_dim / 2;
  const float angle = float(position) * inverse_frequencies[channel % half_rope_dim];
  float cos_val;
  const float sin_val = metal::precise::sincos(angle, cos_val);
  const float signed_paired = channel < half_rope_dim ? -paired : paired;
  return element * (cos_val * scale) + signed_paired * (sin_val * scale);
}

METAL_FUNC uint32_t mrope_axis_offset(
    uint32_t pair,
    uint32_t pairs,
    uint32_t grid_row,
    uint32_t grid_column,
    uint32_t height_pairs,
    uint32_t width_pairs,
    bool interleaved_axes
) {
  if (!interleaved_axes) {
    const uint32_t position_pairs = pairs - height_pairs - width_pairs;
    if (pair < position_pairs) {
      return 0;
    }
    return pair < position_pairs + height_pairs ? grid_row : grid_column;
  }
  if (pair % 3 == 1 && pair < 3 * height_pairs) {
    return grid_row;
  }
  if (pair % 3 == 2 && pair < 3 * width_pairs) {
    return grid_column;
  }
  return 0;
}

// Quotient and remainder of a < 2^20 by b > 0 through one float reciprocal and a one-step correction.
METAL_FUNC uint2 divmod_float(const uint a, const uint b) {
  const uint estimate = uint(metal::fast::divide(float(a), float(b)));
  const int remainder = int(a) - int(estimate * b);
  const uint quotient = estimate + uint(remainder >= int(b)) - uint(remainder < 0);
  return uint2(quotient, a - quotient * b);
}

METAL_FUNC uint3 mrope_coordinates(
    const uzu::rope::RoPEGridParams grid,
    uint32_t position_offset,
    uint32_t row,
    bool float_divide = false
) {
  const uint32_t cell = grid.first_cell + row;
  const uint32_t grid_size = grid.grid_width * grid.grid_height;
  if (float_divide && (cell | grid.grid_width) < (1u << 20)) {
    const uint2 cell_parts = divmod_float(cell, grid_size);
    const uint merge = grid.merge_size;
    const uint2 block = divmod_float(cell_parts.y, merge * merge);
    const uint2 block_position = divmod_float(block.x, divmod_float(grid.grid_width, merge).x);
    const uint2 inner = divmod_float(block.y, merge);
    return uint3(
        position_offset + cell_parts.x * metal::max(grid.grid_width, grid.grid_height),
        block_position.y * merge + inner.y,
        block_position.x * merge + inner.x
    );
  }
  const uint2 patch = vision_patch_coordinates(cell % grid_size, grid.grid_width, grid.merge_size);
  return uint3(position_offset + cell / grid_size * metal::max(grid.grid_width, grid.grid_height), patch);
}

template <typename ResultT, typename ElementT>
METAL_FUNC ResultT apply_rope(
    const device ElementT* head,
    const device float* inverse_frequencies,
    float scale,
    uint32_t position,
    uint32_t head_dim_idx,
    uint32_t rope_dim
) {
  const uint32_t half_rope_dim = rope_dim / 2;
  const uint32_t paired_idx =
      head_dim_idx < half_rope_dim ? head_dim_idx + half_rope_dim : head_dim_idx - half_rope_dim;
  return static_cast<ResultT>(rope_rotate(
      float(head[head_dim_idx]),
      float(head[paired_idx]),
      inverse_frequencies,
      scale,
      position,
      head_dim_idx,
      rope_dim
  ));
}
