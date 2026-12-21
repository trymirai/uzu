use half::f16;

use crate::backends::common::{
    gpu_types::trellis_tail_biting::{HASH, NIBBLES, SECOND},
    kernel::matmul::TailBitingEncoding,
};

// The circular path is MSB first. Each window ends at the end of its transition.
fn state(
    path: &[u32],
    step: usize,
    bits: usize,
) -> u32 {
    let width = if bits <= 6 {
        24
    } else {
        32
    };
    let start = ((step + 1) * bits + 64 * bits - width) % (64 * bits);
    let word = start / 32;
    let shift = start % 32;
    let mut joined = path[word] << shift;
    if shift != 0 {
        joined |= path[(word + 1) % path.len()] >> (32 - shift);
    }
    joined >> (32 - width)
}

fn fine_levels(
    words: &[u32],
    step: usize,
    bits: usize,
) -> u32 {
    match bits {
        2 => (words[step / 4] >> (2 * (step % 4))) & 0x03030303,
        4 => (words[step / 2] >> (4 * (step % 2))) & 0x0f0f0f0f,
        3 => {
            let group = &words[3 * (step / 8)..];
            let value = match step % 8 {
                6 => ((group[0] >> 6) & 0x03030303) | ((group[1] >> 4) & 0x04040404),
                7 => ((group[1] >> 7) & 0x01010101) | ((group[2] >> 5) & 0x06060606),
                lane => group[lane / 2] >> (3 * (lane % 2)),
            };
            value & 0x07070707
        },
        _ => unreachable!(),
    }
}

fn levels(
    tile: &[u32],
    step: usize,
    coarse_bits: usize,
    fine_bits: usize,
) -> [u8; 4] {
    let (path, fine) = tile.split_at(2 * coarse_bits);
    let state = state(path, step, coarse_bits);
    let phase = step % 4;
    if fine_bits == 0 {
        let h = state.wrapping_mul(HASH[phase]);
        return (h & 0x87878787).wrapping_mul(0x11).wrapping_add(h).to_le_bytes();
    }
    let product = state.wrapping_mul(NIBBLES[phase]);
    let mut coarse = (product & 0x0f0f0f0f) + ((product >> 4) & 0x0f0f0f0f);
    if coarse_bits == 8 {
        coarse += state.wrapping_mul(SECOND[phase]) & 0x0f0f0f0f;
    }
    let fine = fine_levels(fine, step, fine_bits);
    match fine_bits {
        2 => coarse + 4 * fine,
        3 => 4 * coarse + 7 * fine,
        4 => 4 * coarse + 3 * fine,
        _ => unreachable!(),
    }
    .to_le_bytes()
}

pub fn decode(
    codes: &[u32],
    scales: &[f16],
    columns: usize,
    encoding: TailBitingEncoding,
) -> Vec<f32> {
    let words = encoding.layout.words_per_tile() as usize;
    let tiles_per_row = columns / 16;
    let mut decoded = Vec::with_capacity(scales.len() * columns);
    for (row, scale) in scales.iter().enumerate() {
        let start = row / 16 * tiles_per_row * words;
        for tile in codes[start..start + tiles_per_row * words].chunks_exact(words) {
            for phase in 0..4 {
                let values = levels(
                    tile,
                    row % 16 * 4 + phase,
                    encoding.layout.coarse_bits as usize,
                    encoding.layout.fine_bits as usize,
                );
                decoded
                    .extend(values.map(|v| {
                        (f32::from(v) - encoding.params.center) * encoding.params.code_scale * scale.to_f32()
                    }));
            }
        }
    }
    decoded
}
