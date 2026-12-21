import definitions;
import common.hadamard;
import common.quantized_value;
import generated.d4s4;
import generated.embedding;
import generated.quantization;
import generated.quantization_method;

static const uint INPUT_EMBEDDING_LOOKUP_TILE = 256;

[[Variants("T", "float, bf16")]]
[[Kernel]] [[Public]]
[[Precondition("encode", "quantization_mode.is_none_or(|mode| model_dim.is_multiple_of(mode.packing_divisor()))")]]
func InputEmbeddingLookup<T: IStorageFloat>(
  Ptr<uint, Access.Read> token_ids,
  [[Optional("has_row_positions")]] Ptr<uint, Access.Read> row_positions,
  Ptr<uint8_t, Access.Read> values,
  [[Optional("table_kind != EmbeddingTableKind::Dense")]] Ptr<T, Access.Read> scales,
  [[Optional("quantization_method == Some(QuantizationMethod::ScaleZeroPoint)")]] Ptr<uint8_t, Access.Read> zero_points,
  [[Optional("quantization_method == Some(QuantizationMethod::ScaleBias)")]] Ptr<T, Access.Read> biases,
  [[Optional("hadamard_size != 0")]] Ptr<uint, Access.Read> hadamard_factors,
  [[Optional("table_kind == EmbeddingTableKind::D4S4")]] Ptr<uint8_t, Access.Read> ladder_indices,
  [[Optional("table_kind == EmbeddingTableKind::D4S4")]] Ptr<half, Access.Read> ladder,
  [[Optional("table_kind == EmbeddingTableKind::D4S4")]] Ptr<int8_t, Access.Read> codebook,
  Ptr<T, Access.ReadWrite> output,
  uint batch_size,
  uint vocab_size,
  uint first_row,
  uint row_position_count,
  uint model_dim,
  float input_scale,
  [[Groups("model_dim.div_ceil(256)")]] uint tile,
  [[Groups("batch_size")]] uint batch,
  [[Threads("256")]] uint tid,
  [[Specialize]] EmbeddingTableKind table_kind,
  [[Specialize]] [[Optional("table_kind == EmbeddingTableKind::Quantized")]] uint group_size,
  [[Specialize]] [[Optional("table_kind == EmbeddingTableKind::Quantized")]] QuantizationMode quantization_mode,
  [[Specialize]] [[Optional("table_kind == EmbeddingTableKind::Quantized")]] QuantizationMethod quantization_method,
  [[Specialize]] uint hadamard_size,
  [[Specialize]] bool has_row_positions,
  [[Specialize]] bool zero_beyond_rows,
) {
  static_assert(INPUT_EMBEDDING_LOOKUP_TILE == 256, "one tile of Threads(256) per workgroup, Groups(div_ceil(256))");
  static_assert(COLUMNS_PER_LADDER_SCALE % VALUES_PER_CODE == 0, "D4S4 rows hold whole codes");
  static_assert(CODEBOOK_SIZE == 256 && LADDER_SIZE == 16, "a code byte indexes the codebook, a nibble the ladder");
  let column = tile * INPUT_EMBEDDING_LOOKUP_TILE + subgroup_invocation();
  let active = column < model_dim;
  let index = batch * model_dim + column;
  var position = token_ids[batch];
  if (has_row_positions && position < row_position_count) {
    position = row_positions[position];
  }
  if (position < first_row) {
    return;
  }
  let token = position - first_row;
  if (token >= vocab_size) {
    if (zero_beyond_rows && active) {
      output[index] = T.fromFloat(0.0);
    }
    return;
  }
  float value = 0.0;
  if (active) {
    if (table_kind == EmbeddingTableKind.Dense) {
      let table = Ptr<T, Access.Read>(values);
      let scale = T.fromFloat(input_scale).toFloat();
      value = T.fromFloat(table[token * model_dim + column].toFloat() * scale).toFloat();
    } else if (table_kind == EmbeddingTableKind.Quantized) {
      let u4 = quantization_mode == QuantizationMode.U4;
      let u2 = quantization_mode == QuantizationMode.U2;
      let group = column / group_size;
      let groups = (model_dim - 1) / group_size + 1;
      let scale_index = token * groups + group;
      let scale = scales[scale_index].toFloat();
      let row = token * (u2 ? model_dim / 4 : u4 ? model_dim / 2 : model_dim);
      int code;
      if (u2) {
        code = int((uint(values[row + column / 4]) >> (2 * (column % 4))) & 3u);
      } else if (u4) {
        code = int(read_nibble(values, 2 * row + column));
      } else if (quantization_mode == QuantizationMode.I8) {
        code = int(int8_t(values[row + column]));
      } else {
        code = int(uint(values[row + column]));
      }
      let scale_bias = quantization_method == QuantizationMethod.ScaleBias;
      float correction;
      if (scale_bias) {
        correction = biases[scale_index].toFloat();
      } else {
        correction = quantization_method == QuantizationMethod.ScaleZeroPoint
                       ? float(u2 ? ((uint(zero_points[token * ((groups + 3) / 4) + group / 4]) >> (2 * (group % 4))) & 3u)
                                  : u4 ? read_nibble(zero_points, 2 * token * ((groups + 1) / 2) + group)
                                       : uint(zero_points[scale_index]))
                       : (u2 ? 2.0 : u4 ? 8.0 : 128.0);
      }
      value = T.fromFloat(quantized_value(scale, code, scale_bias, correction) * input_scale).toFloat();
    } else {
      let ladder_index =
        read_nibble(ladder_indices, token * (model_dim / COLUMNS_PER_LADDER_SCALE) + column / COLUMNS_PER_LADDER_SCALE);
      let code = uint(values[token * (model_dim / VALUES_PER_CODE) + column / VALUES_PER_CODE]);
      let point = float(int(codebook[VALUES_PER_CODE * code + column % VALUES_PER_CODE]));
      value = scales[token].toFloat() * ladder[ladder_index].toFloat() * point * input_scale;
    }
  }
  if (hadamard_size != 0) {
    value = hadamard_transform<INPUT_EMBEDDING_LOOKUP_TILE>(value, hadamard_size, hadamard_size);
    if (active) {
      value = value * hadamard_sign(hadamard_factors, column);
    }
  }
  if (active) {
    output[index] = T.fromFloat(value);
  }
}
