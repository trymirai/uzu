import definitions;
import matmul.common.matmul;
import generated.trellis_tail_biting;

uint fine_levels(Ptr<uint, Access.Read> words, uint step, uint bits) {
  if (bits == 2)
    return (words[step / 4] >> (2 * (step % 4))) & 0x03030303u;
  if (bits == 4)
    return (words[step / 2] >> (4 * (step % 2))) & 0x0f0f0f0fu;
  let group = words + 3 * (step / 8);
  let lane = step % 8;
  if (lane == 6)
    return ((group[0] >> 6) & 0x03030303u) | ((group[1] >> 4) & 0x04040404u);
  if (lane == 7)
    return ((group[1] >> 7) & 0x01010101u) | ((group[2] >> 5) & 0x06060606u);
  return (group[lane / 2] >> (3 * (lane % 2))) & 0x07070707u;
}

uint levels(Ptr<uint, Access.Read> tile, uint step, uint coarse_bits, uint fine_bits) {
  let width = coarse_bits <= 6 ? 24u : 32u;
  let path_bits = 64 * coarse_bits;
  let start = ((step + 1) * coarse_bits + path_bits - width) % path_bits;
  let word = start / 32;
  let shift = start % 32;
  var joined = tile[word] << shift;
  if (shift != 0)
    joined |= tile[(word + 1) % (2 * coarse_bits)] >> (32 - shift);
  let state = joined >> (32 - width);
  let phase = step % 4;
  if (fine_bits == 0) {
    let h = state * HASH[phase];
    return (h & 0x87878787u) * 0x11u + h;
  }
  let product = state * NIBBLES[phase];
  var coarse = (product & 0x0f0f0f0fu) + ((product >> 4) & 0x0f0f0f0fu);
  if (coarse_bits == 8)
    coarse += (state * SECOND[phase]) & 0x0f0f0f0fu;
  let fine = fine_levels(tile + 2 * coarse_bits, step, fine_bits);
  if (fine_bits == 2)
    return coarse + 4 * fine;
  return 4 * coarse + (fine_bits == 3 ? 7 : 3) * fine;
}

public struct TailBitingWeights : IGemvWeights {
  public Ptr<uint, Access.Read> codes;
  public Ptr<half, Access.Read> scales;
  public TailBitingParams params;
  public uint columns;
  public uint coarse_bits;
  public uint fine_bits;

  public float4 load(uint row, uint column) {
    let words = 2 * coarse_bits + 8 * fine_bits;
    let tile = codes + (row / 16 * (columns / 16) + column / 16) * words;
    let step = row % 16 * 4 + column % 16 / 4;
    let packed = levels(tile, step, coarse_bits, fine_bits);
    let values = float4((packed >> uint4(0, 8, 16, 24)) & 255u);
    precise float4 weights = (values - params.center) * params.code_scale * float(scales[row]);
    return weights;
  }

  public float accumulate<T : IStorageFloat>(Ptr<T, Access.Read> x, uint row, uint lane, uint lanes) {
    var sum = 0.0;
    for (uint j = lane * 4; j < columns; j += lanes * 4)
      sum += dot(load(row, j), load_float4_aligned(x, j));
    return sum;
  }
}
