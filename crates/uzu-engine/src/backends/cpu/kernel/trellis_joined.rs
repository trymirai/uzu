use half::f16;

use crate::backends::common::{
    gpu_types::trellis_joined::{FIRST, SECOND},
    kernel::matmul::TailBitingEncoding,
};

/// The newest bits of the path along one block of 16 rows. A run starts from zero.
#[derive(Clone, Copy)]
enum State {
    One(u32),
    Two([u16; 2]),
}

/// All new bits of one history in one pair of rows, the first quartet on top.
fn pair_bits(
    tile: &[u32],
    pair: usize,
    history: usize,
    coarse_bits: u32,
) -> u64 {
    let half = |word: u32, index: usize| u64::from(word >> (16 * index) & 0xFFFF);
    let byte = |word: u32| u64::from(word >> (16 * (pair % 2) + 8 * (1 - history)) & 0xFF);
    match coarse_bits {
        6 => byte(tile[8 + pair / 2]) << 16 | half(tile[pair], history),
        8 => u64::from(tile[2 * pair + history]),
        10 => byte(tile[16 + pair / 2]) << 32 | u64::from(tile[2 * pair + history]),
        12 => half(tile[16 + pair], history) << 32 | u64::from(tile[2 * pair + history]),
        _ => unreachable!(),
    }
}

fn free_levels(
    words: &[u32],
    pair: usize,
    quartet: usize,
    fine_bits: u32,
) -> u32 {
    match fine_bits {
        1 => (words[pair] >> quartet & 0x01010101) << 4,
        2 => (words[2 * pair + quartet / 4] >> (2 * (quartet % 4)) & 0x03030303) << 3,
        3 => {
            let words = &words[3 * pair..];
            match quartet {
                6 => (words[0] & 0x03030303) << 2 | (words[2] & 0x01010101) << 4,
                7 => (words[1] & 0x03030303) << 2 | (words[2] & 0x02020202) << 3,
                _ => words[quartet / 2] >> (3 * (quartet % 2)) & 0x1C1C1C1C,
            }
        },
        _ => unreachable!(),
    }
}

fn advance(
    state: State,
    tile: &[u32],
    step: usize,
    encoding: TailBitingEncoding,
) -> (State, u32) {
    let (pair, quartet) = (step / 8, step % 8);
    match state {
        State::One(state) => {
            let end = 10 * (step + 1);
            let last = (end - 1) / 32;
            let word = u64::from(tile[last.saturating_sub(1)]) << 32 | u64::from(tile[last]);
            let state = state << 10 | (word >> (32 * (last + 1) - end)) as u32 & 0x3FF;
            (State::One(state), state)
        },
        State::Two(histories) => {
            let bits = encoding.layout.coarse_bits / 2;
            let [a, b] = [0, 1].map(|history| {
                let new = pair_bits(tile, pair, history, encoding.layout.coarse_bits) >> (bits * (7 - quartet as u32));
                (u32::from(histories[history]) << bits) as u16 | (new & ((1 << bits) - 1)) as u16
            });
            let state = if quartet % 2 == 0 {
                u32::from(b) << 16 | u32::from(a)
            } else {
                u32::from(a) << 16 | u32::from(b)
            };
            (State::Two([a, b]), state)
        },
    }
}

fn levels(
    state: u32,
    tile: &[u32],
    step: usize,
    encoding: TailBitingEncoding,
) -> [u8; 4] {
    let (pair, quartet) = (step / 8, step % 8);
    let x = state.wrapping_mul(FIRST[quartet]);
    if encoding.layout.fine_bits == 0 {
        return x.wrapping_mul(9).wrapping_add((x & 0x99999999).wrapping_mul(25)).wrapping_add(12).to_le_bytes();
    }
    let y = state.wrapping_mul(SECOND[quartet]);
    let free = free_levels(&tile[2 * encoding.layout.coarse_bits as usize..], pair, quartet, encoding.layout.fine_bits);
    ((x & 0x1F1F1F1F) + (y & 0x1F1F1F1F) + (x >> 3 & 0x1C1C1C1C) + (y >> 3 & 0x1C1C1C1C) + free).to_le_bytes()
}

pub fn decode(
    codes: &[u32],
    scales: &[f16],
    columns: usize,
    encoding: TailBitingEncoding,
) -> Vec<f32> {
    let layout = encoding.layout;
    let words = layout.words_per_tile() as usize;
    let mut decoded = vec![0.0; scales.len() * columns];
    for ((run, rows), scales) in
        codes.chunks_exact(columns / 16 * words).zip(decoded.chunks_mut(16 * columns)).zip(scales.chunks(16))
    {
        let mut state = if layout.has_one_history() {
            State::One(0)
        } else {
            State::Two([0; 2])
        };
        for (tile_index, tile) in run.chunks_exact(words).enumerate() {
            for step in 0..64 {
                let value;
                (state, value) = advance(state, tile, step, encoding);
                let row = step / 4;
                if row >= scales.len() {
                    continue;
                }
                let start = row * columns + 16 * tile_index + 4 * (step % 4);
                let scale = encoding.params.code_scale * scales[row].to_f32();
                for (weight, level) in rows[start..start + 4].iter_mut().zip(levels(value, tile, step, encoding)) {
                    *weight = (f32::from(level) - encoding.params.center) * scale;
                }
            }
        }
    }
    decoded
}
