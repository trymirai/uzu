use half::f16;

use crate::backends::common::kernel::matmul::tail_biting_trellis::TailBitingTrellisCode;

const HASH_MULTIPLIERS: [u32; 4] = [0x229C_08B7, 0x1721_C301, 0x1CBE_79B1, 0xEF93_FDED];
const SPLIT_MULTIPLIERS_0: [u32; 4] = [0xA4B0_A0D3, 0x56A3_8BFB, 0x67BC_822D, 0xED74_4423];
const SPLIT_MULTIPLIERS_1: [u32; 4] = [0xCA26_0199, 0xE0A3_BAE7, 0x3054_1CA5, 0x6764_AA37];

/// MSB-first stream bit `x` of a circular stream of `bits` bits.
fn stream_bit(
    words: &[u32],
    bits: i64,
    x: i64,
) -> u32 {
    let x = x.rem_euclid(bits);
    (words[(x >> 5) as usize] >> (31 - (x & 31))) & 1
}

/// The four `q` of step `t` of a 256-value tile, packed little-endian.
fn step_word(
    code: TailBitingTrellisCode,
    tile: &[u32],
    t: u32,
) -> u32 {
    let spec = code.spec();
    let bits = i64::from(64 * spec.coarse_bits);
    let end = i64::from((t + 1) * spec.coarse_bits);
    let x = (end - i64::from(spec.l)..end).fold(0u32, |s, b| (s << 1) | stream_bit(tile, bits, b));
    let phase = (t & 3) as usize;
    if spec.fine_bits == 0 {
        let r1 = x.wrapping_mul(HASH_MULTIPLIERS[phase]);
        return (r1 & 0x8787_8787).wrapping_mul(0x11).wrapping_add(r1);
    }
    let a = x.wrapping_mul(SPLIT_MULTIPLIERS_0[phase]);
    let mut coarse = (a & 0x0F0F_0F0F) + ((a >> 4) & 0x0F0F_0F0F);
    if !spec.one_multiply {
        coarse += x.wrapping_mul(SPLIT_MULTIPLIERS_1[phase]) & 0x0F0F_0F0F;
    }
    let fine_words = &tile[spec.coarse_words() as usize..];
    let t = t as usize;
    let fine = match spec.fine_bits {
        2 => (fine_words[t >> 2] >> (2 * (t & 3))) & 0x0303_0303,
        3 => {
            let [u0, u1, u2] = [fine_words[3 * (t >> 3)], fine_words[3 * (t >> 3) + 1], fine_words[3 * (t >> 3) + 2]];
            match t & 7 {
                0 => u0 & 0x0707_0707,
                1 => (u0 >> 3) & 0x0707_0707,
                2 => u1 & 0x0707_0707,
                3 => (u1 >> 3) & 0x0707_0707,
                4 => u2 & 0x0707_0707,
                5 => (u2 >> 3) & 0x0707_0707,
                6 => ((u0 >> 6) & 0x0303_0303) | ((u1 >> 4) & 0x0404_0404),
                _ => ((u1 >> 7) & 0x0101_0101) | ((u2 >> 5) & 0x0606_0606),
            }
        },
        4 => (fine_words[t >> 1] >> (4 * (t & 1))) & 0x0F0F_0F0F,
        bits => panic!("no tail-biting trellis code has {bits} fine bits"),
    };
    spec.coarse_scale.wrapping_mul(coarse).wrapping_add(spec.fine_scale.wrapping_mul(fine))
}

/// The 256 `q` of one tile in tile order (row-major).
pub fn decode_tile(
    code: TailBitingTrellisCode,
    tile: &[u32],
) -> [u8; 256] {
    assert_eq!(tile.len(), code.spec().words() as usize);
    let mut q = [0u8; 256];
    for t in 0..64u32 {
        q[4 * t as usize..4 * t as usize + 4].copy_from_slice(&step_word(code, tile, t).to_le_bytes());
    }
    q
}

/// The `[n][k]` stored-basis weights of an `n x k` matrix: `((q - centre) * code_scale) * row_scale`, in f32.
// Only the tests decode until the CPU kernel lands.
#[cfg_attr(not(test), expect(dead_code))]
pub fn decode_matrix(
    code: TailBitingTrellisCode,
    codes: &[u32],
    row_scales: &[f16],
    code_scale: f32,
    n: u32,
    k: u32,
) -> Vec<f32> {
    let words = code.spec().words() as usize;
    let tiles_per_row = (k / 16) as usize;
    assert_eq!(codes.len() as u64, code.matrix_words(n, k));
    assert_eq!(row_scales.len(), n as usize);
    let centre = code.spec().centre256 as f32 / 256.0;
    let mut weights = vec![0f32; (n * k) as usize];
    for (index, tile) in codes.chunks_exact(words).enumerate() {
        let (i, j) = (index / tiles_per_row, index % tiles_per_row);
        for (p, &q) in decode_tile(code, tile).iter().enumerate() {
            let row = 16 * i + p / 16;
            weights[row * k as usize + 16 * j + p % 16] =
                (f32::from(q) - centre) * code_scale * row_scales[row].to_f32();
        }
    }
    weights
}
