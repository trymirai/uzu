import definitions;
import common.hadamard;
import common.workgroup_reduction;
import generated.kv_layout;
import generated.rope;
import vision.patch_grid;

static const uint ATTENTION_MAX_HEAD_DIM = 512;
public static const uint ATTENTION_DIMS = ATTENTION_MAX_HEAD_DIM / SIMD_SIZE;

// 2π split into an f32 head and the remainder, for Cody-Waite range reduction.
static const float ROPE_TWO_PI_HI = 6.28318548202514648;
static const float ROPE_TWO_PI_LO = -1.7484555314695172e-7;

// Rotates `value` against its RoPE pair `paired` at `position`; `channel` indexes the value within the rotated
// `rope_dim` channels, whose inverse frequencies repeat across both halves.
public float rope_rotate(
    float value,
    float paired,
    Ptr<float, Access.Read> inverse_frequencies,
    float scale,
    uint position,
    uint channel,
    uint rope_dim
) {
  let half = rope_dim / 2;
  let angle = float(position) * inverse_frequencies[channel % half];
  // SPIR-V `sin`/`cos` only promise accuracy within [-π, π], and angles here reach the context length in radians.
  let turns = round(angle / ROPE_TWO_PI_HI);
  let reduced = fma(-turns, ROPE_TWO_PI_LO, fma(-turns, ROPE_TWO_PI_HI, angle));
  let signed_paired = channel < half ? -paired : paired;
  return value * (cos(reduced) * scale) + signed_paired * (sin(reduced) * scale);
}

public uint mrope_axis_offset(
    uint pair,
    uint pairs,
    uint grid_row,
    uint grid_column,
    uint height_pairs,
    uint width_pairs,
    bool interleaved_axes
) {
  if (!interleaved_axes) {
    let position_pairs = pairs - height_pairs - width_pairs;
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

public uint3 mrope_coordinates(RoPEGridParams grid, uint position_offset, uint row) {
  if (row < grid.class_rows) {
    return uint3(0);
  }
  let cell = grid.first_cell + row - grid.class_rows;
  let grid_size = grid.grid_width * grid.grid_height;
  let patch = vision_patch_coordinates(cell % grid_size, grid.grid_width, grid.merge_size);
  return uint3(
      position_offset + cell / grid_size * max(grid.grid_width, grid.grid_height),
      grid.is_width_first != 0 ? patch.yx : patch
  );
}

float rotation_sign(uint channel) {
  return ((ROTATION_SIGN_BITS[(channel / WORD_BITS) % 8] >> (channel % WORD_BITS)) & 1u) != 0 ? -1.0 : 1.0;
}

void attention_hadamard<let THREADS : uint>(inout float values[ATTENTION_DIMS], uint dims) {
  for (uint stride = 1; stride < dims; stride <<= 1) {
    for (uint a = 0; a < dims; a++) {
      if ((a & stride) == 0) {
        let low = values[a];
        let high = values[a | stride];
        values[a] = low + high;
        values[a | stride] = low - high;
      }
    }
  }
  for (uint a = 0; a < dims; a++) {
    values[a] = hadamard_transform<THREADS>(values[a], SIMD_SIZE, dims * SIMD_SIZE);
  }
}

public void attention_rotate<let THREADS : uint>(inout float values[ATTENTION_DIMS], uint dims, uint lane) {
  for (uint a = 0; a < dims; a++) {
    values[a] *= rotation_sign(lane * dims + a);
  }
  attention_hadamard<THREADS>(values, dims);
}

public void attention_unrotate<let THREADS : uint>(inout float values[ATTENTION_DIMS], uint dims, uint lane) {
  attention_hadamard<THREADS>(values, dims);
  for (uint a = 0; a < dims; a++) {
    values[a] *= rotation_sign(lane * dims + a);
  }
}

public bf16 attention_quantize<let THREADS : uint>(
    float values[ATTENTION_DIMS],
    uint dims,
    out int codes[ATTENTION_DIMS]
) {
  var largest = 0.0;
  for (uint a = 0; a < dims; a++) {
    largest = max(largest, abs(values[a]));
  }
  largest = segment_reduce<Max<float>, THREADS>(largest, SIMD_SIZE);
  let scale = bf16.fromFloat(largest > 0.0 ? largest / 127.0 : 1.0);
  let step = scale.toFloat();
  for (uint a = 0; a < dims; a++) {
    // Vulkan division may err by 2.5 ULP and move a tie; code * step is exact, so the remainder corrects the code.
    var code = rint(values[a] / step);
    let remainder = values[a] - code * step;
    if (abs(remainder) > 0.5 * step || (abs(remainder) == 0.5 * step && fmod(code, 2.0) != 0.0)) {
      code += sign(remainder);
    }
    codes[a] = int(clamp(code, -127.0, 127.0));
  }
  return scale;
}
