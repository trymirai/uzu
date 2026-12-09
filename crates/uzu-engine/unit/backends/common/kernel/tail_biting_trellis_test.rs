use half::f16;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::{
        common::kernel::matmul::tail_biting_trellis::TailBitingTrellisCode,
        cpu::kernel::matmul::tail_biting_trellis::{decode_matrix, decode_tile},
    },
    config::weight_matrix::{AnyWeightMatrixSpec, tail_biting_trellis_spec::TailBitingTrellisSpec},
};

/// The format's reference vectors: per code, a check of the 256 values of the xorshift32 tile, a typical code scale,
/// and the f32 bits of the first four stored-basis weights with row scale f16 0x3555.
const REFERENCE_VECTORS: [(TailBitingTrellisCode, u32, u32, [u32; 4]); 7] = [
    (TailBitingTrellisCode::Bits2, 0x0043_D88E, 0x3C99_E99B, [0xBF2D_ADD8, 0x3E82_4B99, 0xBD6F_EDC0, 0x3E04_5C8C]),
    (TailBitingTrellisCode::Bits2p5, 0x003F_11F1, 0x3CA8_4241, [0x3E17_B545, 0xBE8D_6D5D, 0xBD9F_2EBE, 0xBE0E_AC46]),
    (TailBitingTrellisCode::Bits3, 0x0040_FF36, 0x3CAB_35F1, [0x3F55_53CD, 0x3EA2_C4EE, 0x3F38_CC96, 0x3E21_806D]),
    (TailBitingTrellisCode::Bits3p5, 0x000A_6906, 0x3E14_F4B8, [0xBF3A_2642, 0xBEAD_BD4F, 0x3E14_EB69, 0x0000_0000]),
    (TailBitingTrellisCode::Bits4, 0x000E_8E63, 0x3DF6_2ACF, [0x3E0F_8FFF, 0x3DCD_16DA, 0xBEAE_536D, 0x3E99_D124]),
    (TailBitingTrellisCode::Bits5, 0x0039_5CEA, 0x3D07_3D59, [0xBD4A_CF58, 0x3E5B_B5F4, 0xBD92_794E, 0x3F08_9D72]),
    (TailBitingTrellisCode::Bits6, 0x0038_D490, 0x3D16_A4F8, [0xBE03_C81C, 0xBCFB_0341, 0x3D2F_B57B, 0x3F2B_009E]),
];

fn xorshift_words(
    seed: u32,
    count: usize,
) -> Vec<u32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        })
        .collect()
}

#[uzu_test]
fn tail_biting_trellis_tiles_match_the_format_vectors() {
    for (code, check, code_scale_bits, first_weights) in REFERENCE_VECTORS {
        let tile = xorshift_words(0x1234_5678, code.spec().words() as usize);
        let values = decode_tile(code, &tile);
        let weighted = values
            .iter()
            .enumerate()
            .fold(0u32, |acc, (index, &value)| acc.wrapping_add((index as u32 + 1).wrapping_mul(u32::from(value))));
        assert_eq!(weighted, check, "{code:?}");

        // A 32 x 32 matrix of four copies of the tile: its first row starts with the tile's first row.
        let codes = tile.repeat(4);
        let row_scales = vec![f16::from_bits(0x3555); 32];
        let weights = decode_matrix(code, &codes, &row_scales, f32::from_bits(code_scale_bits), 32, 32);
        assert_eq!(weights[..4].iter().map(|weight| weight.to_bits()).collect::<Vec<_>>(), first_weights, "{code:?}");
    }
}

#[uzu_test]
fn tail_biting_trellis_spec_reads_bits_per_weight_as_numbers() {
    let spec = r#"{"type": "TailBitingTrellisSpec", "input_hadamard_block": 512, "output_hadamard_block": 128,
        "bits_per_weight": [2, 2.5, 3.0, 3.5, 4, 5, 6.0], "code_scales": [1, 1, 1, 1, 1, 1, 1]}"#;
    let AnyWeightMatrixSpec::TailBitingTrellisSpec(spec) = serde_json::from_str(spec).unwrap() else {
        panic!("not a TailBitingTrellisSpec");
    };
    assert_eq!(*spec.bits_per_weight, TailBitingTrellisCode::ALL);
    spec.assert_shape(7, 256, 512);
    let wrong = r#"{"type": "TailBitingTrellisSpec", "input_hadamard_block": 512, "output_hadamard_block": 128,
        "bits_per_weight": [2.25], "code_scales": [1]}"#;
    assert!(serde_json::from_str::<TailBitingTrellisSpec>(wrong).is_err());
}
