#include <metal_stdlib>
#include "../common/conversion.h"
#include "../common/dsl.h"
#include "../common/packed.h"
#include "../generated/d4s4.h"
#include "../generated/embedding.h"
#include "../generated/quantization_method.h"
#include "../hadamard_transform/hadamard_transform.h"
#include "quantization.h"

using namespace metal;
using namespace uzu::embedding;
using namespace uzu::quantization_method;
using uzu::read_packed;

template <typename T>
VARIANTS(T, float, bfloat)
PUBLIC KERNEL(InputEmbeddingLookup)(
    const device uint* token_ids,
    const device uint* row_positions OPTIONAL(has_row_positions),
    const device uchar* values,
    const device T* scales OPTIONAL(table_kind != EmbeddingTableKind::Dense),
    const device uchar* zero_points OPTIONAL(table_kind == EmbeddingTableKind::Quantized && quantization_method == QuantizationMethod::ScaleZeroPoint),
    const device T* biases OPTIONAL(table_kind == EmbeddingTableKind::Quantized && quantization_method == QuantizationMethod::ScaleBias),
    const device uint* hadamard_factors OPTIONAL(hadamard_size != 0),
    const device uchar* ladder_indices OPTIONAL(table_kind == EmbeddingTableKind::D4S4),
    const device half* ladder OPTIONAL(table_kind == EmbeddingTableKind::D4S4),
    const device char4* codebook OPTIONAL(table_kind == EmbeddingTableKind::D4S4),
    device T* output,
    constant uint& batch_size,
    constant uint& vocab_size,
    constant uint& first_row,
    constant uint& row_position_count,
    constant uint& model_dim,
    constant float& input_scale,
    const EmbeddingTableKind table_kind SPECIALIZE,
    const uint group_size SPECIALIZE_IF(table_kind == EmbeddingTableKind::Quantized),
    const uzu::quantization::QuantizationMode quantization_mode SPECIALIZE_IF(table_kind == EmbeddingTableKind::Quantized),
    const QuantizationMethod quantization_method SPECIALIZE_IF(table_kind == EmbeddingTableKind::Quantized),
    const uint hadamard_size SPECIALIZE,
    const bool has_row_positions SPECIALIZE,
    const bool zero_beyond_rows SPECIALIZE,
    const uint dim_idx AXIS(if hadamard_size != 0 { model_dim / HADAMARD_VECTOR_SIZE } else { model_dim }, 256),
    const uint batch_idx AXIS(batch_size, 1)
) {
  const uint first_dim = hadamard_size != 0 ? dim_idx * hadamard::VECTOR_SIZE : dim_idx;
  const uint output_idx = batch_idx * model_dim + first_dim;
  uint position = token_ids[batch_idx];
  if (has_row_positions && position < row_position_count) {
    position = row_positions[position];
  }
  if (position < first_row) {
    return;
  }
  const uint token_id = position - first_row;
  if (token_id >= vocab_size) {
    for (uint i = 0; zero_beyond_rows && i < (hadamard_size != 0 ? hadamard::VECTOR_SIZE : 1); ++i) {
      output[output_idx + i] = T(0);
    }
    return;
  }

  const auto load = [&](const uint dim_idx) -> float {
    if (table_kind == EmbeddingTableKind::Dense) {
      return float(reinterpret_cast<const device T*>(values)[token_id * model_dim + dim_idx] * T(input_scale));
    } else if (table_kind == EmbeddingTableKind::Quantized) {
      const bool is_u4 = quantization_mode == uzu::quantization::QuantizationMode::U4;
      const bool is_u2 = quantization_mode == uzu::quantization::QuantizationMode::U2;
      const uint group_idx = dim_idx / group_size;
      const uint num_groups = (model_dim + group_size - 1) / group_size;
      const uint scale_idx = token_id * num_groups + group_idx;
      const float scale = float(scales[scale_idx]);
      const uint row = token_id * (is_u2 ? model_dim / 4 : is_u4 ? model_dim / 2 : model_dim);
      float code;
      if (is_u2) {
        code = float(read_packed<2>(values, 4 * row + dim_idx));
      } else if (is_u4) {
        code = float(read_packed<4>(values, 2 * row + dim_idx));
      } else if (quantization_mode == uzu::quantization::QuantizationMode::I8) {
        code = float(reinterpret_cast<const device char*>(values)[row + dim_idx]);
      } else {
        code = float(values[row + dim_idx]);
      }
      float bias;
      if (quantization_method == QuantizationMethod::ScaleBias) {
        bias = float(biases[scale_idx]);
      } else if (quantization_method == QuantizationMethod::ScaleZeroPoint) {
        const uint zero_point = is_u2   ? read_packed<2>(zero_points, 4 * token_id * ((num_groups + 3) / 4) + group_idx)
                                : is_u4 ? read_packed<4>(zero_points, 2 * token_id * ((num_groups + 1) / 2) + group_idx)
                                        : zero_points[scale_idx];
        bias = -scale * float(zero_point);
      } else {
        bias = -scale * (is_u2 ? 2.0f : is_u4 ? 8.0f : 128.0f);
      }
      const float decoded = (scale * code + bias) * input_scale;
      return float(T(decoded));
    } else {
      const uint ladder_index = read_packed<4>(
          ladder_indices,
          token_id * (model_dim / uzu::d4s4::COLUMNS_PER_LADDER_SCALE) + dim_idx / uzu::d4s4::COLUMNS_PER_LADDER_SCALE
      );
      const char4 point =
          codebook[values[token_id * (model_dim / uzu::d4s4::VALUES_PER_CODE) + dim_idx / uzu::d4s4::VALUES_PER_CODE]];
      return float(scales[token_id]) * float(ladder[ladder_index]) *
             float(point[dim_idx % uzu::d4s4::VALUES_PER_CODE]) * input_scale;
    }
  };

  if (hadamard_size != 0) {
    float4 loaded;
    if (table_kind == EmbeddingTableKind::Dense) {
      const device T* row = reinterpret_cast<const device T*>(values) + token_id * model_dim;
      loaded = float4(load_vec4(row + first_dim) * T(input_scale));
    } else {
      loaded = float4(load(first_dim), load(first_dim + 1), load(first_dim + 2), load(first_dim + 3));
    }
    if (table_kind == EmbeddingTableKind::Quantized && metal::is_same_v<T, bfloat>) {
      loaded = uzu::bfloat_to_float(bfloat4(loaded));
    }
    const float4 transformed = hadamard::simdgroup_transform_vector(dim_idx % METAL_SIMD_SIZE, loaded, hadamard_size);
    store_vec4(output + output_idx, hadamard::apply_signs(vec<T, 4>(transformed), hadamard_factors, first_dim));
    return;
  }
  output[output_idx] = T(load(dim_idx));
}
