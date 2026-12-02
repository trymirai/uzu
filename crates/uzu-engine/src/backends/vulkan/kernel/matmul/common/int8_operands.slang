import definitions;
import common.activation_quantization;
import matmul.common.matmul;
import matmul.common.trellis;

public uint biased_activations(inout uint words[8]) {
  var sum = 0u;
  [unroll]
  for (uint word = 0; word < 8; word++) {
    words[word] ^= 0x80808080u;
    sum = udot_u8x4(words[word], 0x01010101u, sum);
  }
  return sum;
}

public uint unsigned_codes(inout uint words[8], bool u4, bool signed_codes) {
  if (u4) {
    [unroll]
    for (int word = 3; word >= 0; word--) {
      let codes = words[word] ^ (signed_codes ? 0x88888888u : 0u);
      words[2 * word] = codes & 0x0f0f0f0fu;
      words[2 * word + 1] = (codes >> 4) & 0x0f0f0f0fu;
    }
  }
  var sum = 0u;
  [unroll]
  for (uint word = 0; word < 8; word++) {
    words[word] ^= !u4 && signed_codes ? 0x80808080u : 0u;
    sum = udot_u8x4(words[word], 0x01010101u, sum);
  }
  return sum;
}

public uint centered_nibbles(uint codes, uint zero_point) {
  return (codes + (128u - zero_point) * 0x01010101u) ^ 0x80808080u;
}

public uint2 centered_u4(uint word, uint zero_point, bool signed_codes) {
  let codes = word ^ (signed_codes ? 0x88888888u : 0u);
  return uint2(centered_nibbles(codes & 0x0f0f0f0fu, zero_point), centered_nibbles((codes >> 4) & 0x0f0f0f0fu, zero_point));
}

// Four 2-bit codes of byte `index` become four int8 values; ScaleBias codes have zero point 0, so no centering.
public uint expand_u2(uint word, uint index) {
  let byte = (word >> (8u * index)) & 0xffu;
  let t = (byte | (byte << 12u)) & 0x000f000fu;
  return (t | (t << 6u)) & 0x03030303u;
}

public uint centered_u8(uint word, uint zero_point, bool signed_codes) {
  return signed_codes ? word : centered_nibbles(word, zero_point);
}

public void gemv_int8_words(Ptr<uint8_t, Access.Read> source, uint start, uint count, bool u2, out uint words[8]) {
  if (u2) {
    // A 2-bit run is 8 bytes; each byte becomes one word of 4 int8 codes.
    let packed = load_aligned<uint2, 8>(source, start);
    [unroll]
    for (uint half = 0; half < 2; half++) {
      [unroll]
      for (uint component = 0; component < 4; component++) {
        words[4 * half + component] = expand_u2(packed[half], component);
      }
    }
    return;
  }
  [unroll]
  for (uint half = 0; half < 2; half++) {
    if (half * 16 >= count) {
      words[4 * half] = 0;
      words[4 * half + 1] = 0;
      words[4 * half + 2] = 0;
      words[4 * half + 3] = 0;
      continue;
    }
    let word = load_aligned<uint4, 16>(source, start + 16 * half);
    [unroll]
    for (uint component = 0; component < 4; component++) {
      words[4 * half + component] = word[component];
    }
  }
}

// The weights of the int8 kernels: quantized codes, or with TRELLIS trellis codes decoded to levels. TRELLIS is a
// compile-time parameter, so each kernel variant compiles only its own path.
public struct Int8Weights<B : IStorageFloat, let TRELLIS : bool> {
  public QuantizedWeights<B> quantized;
  public TrellisOperands trellis;

  public WeightGroup metadata(uint row, uint group) {
    return TRELLIS ? trellis_group() : quantized.metadata(row, group);
  }

  // Codes of columns column..column+31 of a row as signed int8 words, centered on their group's zero point.
  public void centered_words(uint row, uint column, out uint4 words[2]) {
    let zero_point = metadata(row, column / quantized.group_size).zero_point;
    if (TRELLIS) {
      uint levels[8];
      trellis.levels(row, column, levels);
      [unroll]
      for (uint c = 0; c < 8; c++) {
        words[c / 4][c % 4] = centered_u8(levels[c], zero_point, false);
      }
    } else if (quantized.bits == 2) {
      let packed = load_aligned<uint2, 8>(quantized.codes, quantized.code_byte(row, column));
      [unroll]
      for (uint half = 0; half < 2; half++) {
        [unroll]
        for (uint component = 0; component < 4; component++) {
          words[half][component] = expand_u2(packed[half], component);
        }
      }
    } else {
      let u4 = quantized.bits == 4;
      let source = quantized.code_byte(row, column);
      uint4 packed[2];
      [unroll]
      for (uint half = 0; half < 2; half++) {
        packed[half] = uint4(0);
        if (half == 0 || !u4) {
          packed[half] = load_aligned<uint4, 16>(quantized.codes, source + 16 * half);
        }
      }
      [unroll]
      for (uint half = 0; half < 2; half++) {
        if (u4) {
          let low = centered_u4(packed[0][2 * half], zero_point, quantized.signed_codes);
          let high = centered_u4(packed[0][2 * half + 1], zero_point, quantized.signed_codes);
          words[half] = uint4(low.x, low.y, high.x, high.y);
        } else {
          [unroll]
          for (uint component = 0; component < 4; component++) {
            words[half][component] = centered_u8(packed[half][component], 128u, quantized.signed_codes);
          }
        }
      }
    }
  }

  // Codes of columns column..column+31 of a row as stored (trellis: biased levels), four per word.
  public void words(uint row, uint column, out uint words[8]) {
    if (TRELLIS) {
      trellis.levels(row, column, words);
    } else {
      let source = quantized.code_byte(row, column);
      gemv_int8_words(quantized.codes, source, 32 * quantized.bits / 8, quantized.bits == 2, words);
    }
  }

  // Trellis applies its per-token scale after the dot, so the activation scale is 1 and no scale is read.
  public float activation_scale(Ptr<float, Access.Read> scales, uint input, uint column, uint k) {
    if (TRELLIS) {
      return 1.0;
    }
    return scales[input * (k / ACTIVATION_QUANTIZATION_TILE) + column / ACTIVATION_QUANTIZATION_TILE];
  }

  // Trellis dots are over levels and map to the projection here; quantized dots already are the projection.
  public float output(float sum, uint token, uint row) {
    return TRELLIS ? trellis.output(sum, token, row) : sum;
  }
}

public float int8_fold(float sum, float activation_scale, WeightGroup weights, int dot, bool scale_bias, int group_sum) {
  var value = fma(activation_scale * weights.scale, float(dot), sum);
  if (scale_bias) {
    value = fma(weights.bias, activation_scale * float(group_sum), value);
  }
  return value;
}

public void load_w_raw<B : IStorageFloat>(
  QuantizedWeights<B> q,
  uint row,
  uint k_col,
  out uint4 raw0,
  out uint4 raw1,
  out uint2 raw2,
) {
  let src = q.code_byte(row, k_col);
  raw0 = uint4(0u);
  raw1 = uint4(0u);
  raw2 = uint2(0u);
  if (q.bits == 2u) {
    raw2 = load_aligned<uint2, 8>(q.codes, src);
  } else if (q.bits == 4u) {
    raw0 = load_aligned<uint4, 16>(q.codes, src);
  } else {
    raw0 = load_aligned<uint4, 16>(q.codes, src);
    raw1 = load_aligned<uint4, 16>(q.codes, src + 16u);
  }
}

public void unpack_w_raw(
  uint4 raw0,
  uint4 raw1,
  uint2 raw2,
  uint bits,
  bool signed_codes,
  uint zero_point,
  out Array<uint, 8> w_u32,
) {
  if (bits == 2u) {
    [unroll]
    for (uint half_i = 0u; half_i < 2u; half_i++) {
      [unroll]
      for (uint comp = 0u; comp < 4u; comp++) {
        w_u32[half_i * 4u + comp] = expand_u2(raw2[half_i], comp);
      }
    }
  } else if (bits == 4u) {
    [unroll]
    for (uint half_i = 0u; half_i < 2u; half_i++) {
      let low = centered_u4(raw0[2u * half_i], zero_point, signed_codes);
      let high = centered_u4(raw0[2u * half_i + 1u], zero_point, signed_codes);
      w_u32[half_i * 4u] = low.x;
      w_u32[half_i * 4u + 1u] = low.y;
      w_u32[half_i * 4u + 2u] = high.x;
      w_u32[half_i * 4u + 3u] = high.y;
    }
  } else {
    [unroll]
    for (uint comp = 0u; comp < 4u; comp++) {
      w_u32[comp] = centered_u8(raw0[comp], 128u, signed_codes);
      w_u32[4u + comp] = centered_u8(raw1[comp], 128u, signed_codes);
    }
  }
}
