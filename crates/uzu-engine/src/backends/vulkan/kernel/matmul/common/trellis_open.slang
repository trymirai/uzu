import definitions;
import generated.trellis_open;
import matmul.common.matmul;

// Decoded levels are -54..57; the stored byte is level + 54, so the int8 dot is centered by this zero point.
public static const uint OPEN_TRELLIS_LEVEL_BIAS = 54;

// Trellis scales apply to the projection in OpenTrellisOperands.output, so a weight group only centers the levels.
public WeightGroup open_trellis_group() {
  return { 1.0, 0.0, OPEN_TRELLIS_LEVEL_BIAS };
}

uint state_field(uint word0, uint word1, uint word2, uint first_bit) {
  let word = first_bit / 32;
  let bit = first_bit % 32;
  let low = word == 0 ? word0 : (word == 1 ? word1 : word2);
  var value = low >> bit;
  if (bit + 16 > 32) {
    value |= (word == 0 ? word1 : word2) << (32 - bit);
  }
  return value & 0xFFFFu;
}

public uint hash_without_final_fold(uint code_state) {
  var hash = code_state * 0xCFCCB83Fu + 0x584B4AA3u;
  hash ^= hash >> 16;
  return hash * 0x85EBCA6Bu;
}

public uint final_fold(uint hash) {
  return hash ^ (hash >> 16);
}

// Per byte b: level + 54 = 8 * (sum of b's four 2-bit fields) + ((3 * (b & 15)) & 15).
public uint biased_weights(uint hash_bytes) {
  let nibble_field_sums = hash_bytes - 3u * ((hash_bytes >> 2) & 0x33333333u);
  let byte_field_sums = (nibble_field_sums + (nibble_field_sums >> 4)) & 0x0F0F0F0Fu;
  let low_nibble_dither = ((hash_bytes & 0x0F0F0F0Fu) * 3u) & 0x0F0F0F0Fu;
  return (byte_field_sums << 3) + low_nibble_dither;
}

uint state_pair_weights(uint first_state, uint second_state) {
  let first_hash = hash_without_final_fold(first_state);
  let second_hash = hash_without_final_fold(second_state);
  let low_halves = (first_hash & 0xFFFFu) | (second_hash << 16);
  let high_halves = (second_hash & 0xFFFF0000u) | (first_hash >> 16);
  return biased_weights(low_halves ^ high_halves);
}

// Codes of one row, each block's bits reversed (tape 2): state i is the LE 16-bit field at bit B - 16 - i * T.
public struct OpenTrellisOperands {
  public Ptr<uint8_t, Access.Read> codes;
  public Ptr<float, Access.Read> row_scales;
  public Ptr<float, Access.Read> token_scales;
  public Ptr<float, Access.Read> column_group_sums;
  public OpenTrellisCodebook codebook;
  public uint vector_width;
  public uint transition_bits;
  public uint restart_columns;
  public uint row_bytes;
  public uint k;

  // Biased levels of columns column..column+31 of a row, four per word, in column order.
  public void levels(uint row, uint column, out uint words[8]) {
    let low = quad(row, column);
    let high = quad(row, column + 16);
    [ForceUnroll]
    for (uint i = 0; i < 4; i++) {
      words[i] = low[i];
      words[4 + i] = high[i];
    }
  }

  // Maps an integer dot of biased levels to the projection (Metal's TrellisEpilogue).
  public float output(float level_dot, uint token, uint row) {
    var offsets = 0.0;
    [unroll]
    for (uint group = 0; group < COLUMN_GROUP_COUNT; group++) {
      offsets = fma(column_group_sums[token * COLUMN_GROUP_COUNT + group], codebook.offsets[group], offsets);
    }
    return fma(level_dot, codebook.scale, offsets) * row_scales[row] * token_scales[token];
  }

  // The window shape is a compile-time parameter so every write into the result uses a constant index.
  uint4 quad(uint row, uint column) {
    if (vector_width == 2) {
      return quad_windows<2, 8>(row, column);
    }
    if (restart_columns % 16 == 0) {
      return quad_windows<4, 4>(row, column);
    }
    return quad_windows<4, 2>(row, column);
  }

  uint4 quad_windows<let V : uint, let WINDOW : uint>(uint row, uint column) {
    let states_per_word = 4 / V;
    let block_columns = restart_columns != 0 ? restart_columns : k;
    let block_bits = 16 + (block_columns / V - 1) * transition_bits;
    let window_bits = 16 + (WINDOW - 1) * transition_bits;
    // Eight states with 8..11 transition bits span 72..93 bits and may reach a fourth source word.
    let wide = WINDOW == 8 && transition_bits >= 8;
    uint4 result;
    [ForceUnroll]
    for (uint window = 0; window < 16 / V / WINDOW; window++) {
      let first = column + window * WINDOW * V;
      let bit = (first / block_columns + 1) * block_bits - 16 - (first % block_columns / V + WINDOW - 1) * transition_bits;
      let byte = row * row_bytes + bit / 8;
      let shift = byte % 4 * 8 + bit % 8;
      let words = (shift + window_bits + 31) / 32;
      let word = byte / 4;
      // Repeat the last needed word instead of reading past it.
      let w0 = load_aligned<uint, 4>(codes, 4 * word);
      let w1 = load_aligned<uint, 4>(codes, 4 * (word + min(words, 2u) - 1));
      let w2 = load_aligned<uint, 4>(codes, 4 * (word + (wide ? 2u : words - 1)));
      let lo = (w0 >> shift) | ((w1 << 1) << (31 - shift));
      let mid = (w1 >> shift) | ((w2 << 1) << (31 - shift));
      var hi = w2 >> shift;
      if (wide) {
        let w3 = load_aligned<uint, 4>(codes, 4 * (word + words - 1));
        hi |= (w3 << 1) << (31 - shift);
      }
      [ForceUnroll]
      for (uint index = 0; index < WINDOW / states_per_word; index++) {
        let state_bit = (WINDOW - 1 - index * states_per_word) * transition_bits;
        let state = state_field(lo, mid, hi, state_bit);
        result[window * (WINDOW / states_per_word) + index] = V == 4
          ? biased_weights(final_fold(hash_without_final_fold(state)))
          : state_pair_weights(state, state_field(lo, mid, hi, state_bit - transition_bits));
      }
    }
    return result;
  }
}
