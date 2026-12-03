import definitions;

public static const uint GEMV_MAX_SLICE_WORDS = 2;

public struct QuantChunk {
  public static const uint VALUES = 8;
  public static const uint FLOAT_MANTISSA_BITS = 23;
  public static const uint FLOAT_EXPONENT_BIAS = 127;
  public static const uint MANTISSA_BASE_BITS = (FLOAT_EXPONENT_BIAS + FLOAT_MANTISSA_BITS) << FLOAT_MANTISSA_BITS;
  public static const float MANTISSA_BASE = 8388608.0;
  public static const uint BITS_PER_BYTE = 8;
  public static const uint WORD_BITS = 32;
  public static const uint WORD_LANES = 4;
  public static const uint WORD_BYTES = WORD_BITS / BITS_PER_BYTE;
  public static const uint VECTOR_BYTES = WORD_BYTES * WORD_LANES;
  public static const uint STORAGE_BITS = 16;
  public static const uint VALUES_PER_WORD = WORD_BITS / STORAGE_BITS;

  public static void decode(
    uint4 words[GEMV_MAX_SLICE_WORDS],
    uint chunk,
    out float values[VALUES],
    float origin,
    bool signed_codes,
    uint BITS
  ) {
    let CODES_PER_WORD = WORD_BITS / BITS;
    let bits_mask = (1u << BITS) - 1u;
    // The 8 codes of a chunk span 8 * BITS bits: half a word at 2 bits, one word at 4 bits, two words at 8 bits.
    let bit = chunk * VALUES * BITS;
    let word = bit / WORD_BITS;
    var word0 = words[word / 4u][word % 4u] >> (bit % WORD_BITS);
    if (BITS == 8) {
      let mask = signed_codes ? 0x80808080u : 0u;
      word0 ^= mask;
      let word1 = words[(word + 1u) / 4u][(word + 1u) % 4u] ^ mask;
      [unroll]
      for (uint i = 0; i < CODES_PER_WORD; i++) {
        values[i] = asfloat(((word0 >> (BITS * i)) & bits_mask) | MANTISSA_BASE_BITS) - origin;
        values[CODES_PER_WORD + i] = asfloat(((word1 >> (BITS * i)) & bits_mask) | MANTISSA_BASE_BITS) - origin;
      }
    } else {
      // Signed 2-bit codes are rejected before encode, so this flip only has to be right for 4 bits.
      word0 ^= signed_codes ? 0x88888888u : 0u;
      [unroll]
      for (uint i = 0; i < VALUES; i++) {
        values[i] = asfloat(((word0 >> (BITS * i)) & bits_mask) | MANTISSA_BASE_BITS) - origin;
      }
    }
  }

  public static void load<A : IStorageFloat>(
    bool ALIGNED,
    Ptr<A, Access.Read> source,
    out float values[VALUES],
    uint offset,
    uint extent,
    uint row
  ) {
    let PACKED_16 = __naturalStrideOf<A>() == 2;
    let element = row * extent + offset;
    if (ALIGNED) {
      load_values(false, PACKED_16, source, element, values, VALUES);
    } else {
      let valid = offset < extent ? min(extent - offset, VALUES) : 0u;
      let source_aligned = !PACKED_16 || (element & 7u) == 0;
      if (valid == VALUES && source_aligned) {
        load_values(false, PACKED_16, source, element, values, VALUES);
      } else {
        load_values(true, PACKED_16, source, element, values, valid);
      }
    }
  }

  static void load_values<A : IStorageFloat>(
    bool BOUNDED,
    bool PACKED_16,
    Ptr<A, Access.Read> source,
    uint element,
    out float values[VALUES],
    uint valid
  ) {
    if (!BOUNDED && PACKED_16) {
      let packed = load_aligned<uint4, 16>(source, element);
      [unroll]
      for (uint i = 0; i < WORD_LANES; i++) {
        values[VALUES_PER_WORD * i] = A.fromStorageBits(packed[i]).toFloat();
        values[VALUES_PER_WORD * i + 1] = A.fromStorageBits(packed[i] >> STORAGE_BITS).toFloat();
      }
    } else {
      [unroll]
      for (uint i = 0; i < VALUES; i++) {
        var value = 0.0;
        if (!BOUNDED || i < valid) {
          value = source[element + i].toFloat();
        }
        values[i] = value;
      }
    }
  }
}
