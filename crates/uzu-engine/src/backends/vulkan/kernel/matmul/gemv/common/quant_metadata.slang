import definitions;
import matmul.common.matmul;
import generated.quantization_method;
import matmul.gemv.common.quant_chunk;

public struct QuantMetadata<let ROWS_PER_LANE : uint> {
  float scale[ROWS_PER_LANE];
  float origin[ROWS_PER_LANE];
  float bias[ROWS_PER_LANE];
  bool signed_codes;
  QuantizationMethod B_PROLOGUE;
  uint BITS;

  [mutating]
  public void load<B : IStorageFloat>(
    uint group_index,
    uint weight_rows[ROWS_PER_LANE],
    QuantizedWeights<B> weights
  ) {
    B_PROLOGUE = weights.method;
    BITS = weights.u4 ? 4 : 8;
    signed_codes = weights.signed_codes;
    [unroll]
    for (uint R = 0; R < ROWS_PER_LANE; R++) {
      let group = weights.metadata(weight_rows[R], group_index);
      scale[R] = group.scale;
      origin[R] = QuantChunk.MANTISSA_BASE + float(group.zero_point);
      bias[R] = group.bias;
    }
  }

  public void decode(uint4 words[GEMV_MAX_SLICE_WORDS], uint chunk, uint row, out float values[QuantChunk.VALUES]) {
    QuantChunk.decode(words, chunk, values, origin[row], signed_codes, BITS);
  }

  public void fold<let INPUT_ROWS : uint>(
    inout float result[INPUT_ROWS][ROWS_PER_LANE],
    float partial[INPUT_ROWS][ROWS_PER_LANE],
    float input_sum[INPUT_ROWS]
  ) {
    [unroll]
    for (uint I = 0; I < INPUT_ROWS; I++) {
      [unroll]
      for (uint R = 0; R < ROWS_PER_LANE; R++) {
        result[I][R] = finish(result[I][R], partial[I][R], input_sum[I], R);
      }
    }
  }

  float finish(float prior, float partial, float input_sum, uint row) {
    var result = fma(scale[row], partial, prior);
    if (B_PROLOGUE == QuantizationMethod.ScaleBias) {
      result = fma(bias[row], input_sum, result);
    }
    return result;
  }
}
