#[cfg(backend = "metal")]
use futures::executor::block_on;
#[cfg(backend = "metal")]
use half::bf16;
use half::f16;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::{
        common::kernel::matmul::tail_biting_trellis::TailBitingTrellisCode,
        cpu::kernel::matmul::tail_biting_trellis::{decode_matrix, decode_tile},
    },
    config::weight_matrix::{AnyWeightMatrixSpec, tail_biting_trellis_spec::TailBitingTrellisSpec},
};
#[cfg(backend = "metal")]
use crate::{
    backends::{
        common::{
            Backend, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context, Kernels,
            kernel::matmul::tail_biting_trellis::{TailBitingTrellisKernel, TailBitingTrellisMatrix},
        },
        cpu::Cpu,
        metal::Metal,
    },
    tests::helpers::{buffer_to_vec, create_buffer, create_buffer_with_data, create_context},
};

const REFERENCE_VECTORS: [(TailBitingTrellisCode, u32, u32, [u32; 4]); 9] = [
    (TailBitingTrellisCode::Bits1, 0x003D_D098, 0x3C93_986F, [0xBF04_BC2A, 0xBE1B_E4AC, 0xBF03_32AC, 0x3E4E_DB61]),
    (TailBitingTrellisCode::Bits1p5, 0x0041_4C64, 0x3C93_986F, [0x3DC0_5FF4, 0xBE9D_DFE8, 0xBC67_B6E2, 0xBECB_FCA9]),
    (TailBitingTrellisCode::Bits2, 0x0043_D88E, 0x3C99_E99B, [0xBF2D_ADD8, 0x3E82_4B99, 0xBD6F_EDC0, 0x3E04_5C8C]),
    (TailBitingTrellisCode::Bits2p5, 0x003F_11F1, 0x3CA8_4241, [0x3E17_B545, 0xBE8D_6D5D, 0xBD9F_2EBE, 0xBE0E_AC46]),
    (TailBitingTrellisCode::Bits3, 0x0040_FF36, 0x3CAB_35F1, [0x3F55_53CD, 0x3EA2_C4EE, 0x3F38_CC96, 0x3E21_806D]),
    (TailBitingTrellisCode::Bits3p5, 0x000A_6906, 0x3E14_F4B8, [0xBF3A_2642, 0xBEAD_BD4F, 0x3E14_EB69, 0x0000_0000]),
    (TailBitingTrellisCode::Bits4, 0x000E_8E63, 0x3DF6_2ACF, [0x3E0F_8FFF, 0x3DCD_16DA, 0xBEAE_536D, 0x3E99_D124]),
    (TailBitingTrellisCode::Bits5, 0x0039_5CEA, 0x3D07_3D59, [0xBD4A_CF58, 0x3E5B_B5F4, 0xBD92_794E, 0x3F08_9D72]),
    (TailBitingTrellisCode::Bits6, 0x0038_D490, 0x3D16_A4F8, [0xBE03_C81C, 0xBCFB_0341, 0x3D2F_B57B, 0x3F2B_009E]),
];

fn xorshift_words(
    mut state: u32,
    count: usize,
) -> Vec<u32> {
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
fn tail_biting_trellis_reference_vectors() {
    for (code, check, code_scale_bits, first_weights) in REFERENCE_VECTORS {
        let tile = xorshift_words(0x1234_5678, code.spec().words() as usize);
        let values = decode_tile(code, &tile);
        let weighted = values
            .iter()
            .enumerate()
            .fold(0u32, |acc, (i, &v)| acc.wrapping_add((i as u32 + 1).wrapping_mul(u32::from(v))));
        assert_eq!(weighted, check, "{code:?}");

        let weights = decode_matrix(
            code,
            &tile.repeat(4),
            &[f16::from_bits(0x3555); 32],
            f32::from_bits(code_scale_bits),
            32,
            32,
        );
        assert_eq!(weights[..4].iter().map(|w| w.to_bits()).collect::<Vec<_>>(), first_weights, "{code:?}");
    }
}

#[uzu_test]
fn tail_biting_trellis_spec_reads_from_hybrid_spec() {
    let hybrid = |input_block: u32, bits_per_weight: &str| {
        format!(
            r#"{{"type": "HybridSpec", "adapter_spec": null, "quantization_spec": {{"type": "TailBitingTrellisSpec",
            "bits_per_weight": {bits_per_weight}, "code_scales": [1, 1, 1, 1, 1, 1, 1, 1, 1]}},
            "incoherence_spec": {{"type": "PackedHadamardSpec", "block_size": {input_block},
            "processing_mode": "input_output", "output_block_size": 128}}}}"#
        )
    };
    let all_codes = "[1, 1.5, 2, 2.5, 3.0, 3.5, 4, 5, 6.0]";
    let spec: AnyWeightMatrixSpec = serde_json::from_str(&hybrid(512, all_codes)).unwrap();
    let (trellis, hadamard) = TailBitingTrellisSpec::from_hybrid(&spec).unwrap();
    assert_eq!(*trellis.bits_per_weight, TailBitingTrellisCode::ALL);
    assert!(trellis.validate(hadamard, 9, 256, 512).is_ok());
    assert!(trellis.validate(hadamard, 9, 0, 512).is_err());
    assert!(trellis.validate(hadamard, 9, 256, 1024).is_err());
    assert!(serde_json::from_str::<AnyWeightMatrixSpec>(&hybrid(512, "[2.25]")).is_err());
}

#[cfg(backend = "metal")]
struct Case<'a> {
    code: TailBitingTrellisCode,
    rows: u32,
    columns: u32,
    codes: &'a [u32],
    row_scales: &'a [f16],
    input_signs: &'a [u32],
    output_signs: &'a [u32],
}

#[cfg(backend = "metal")]
fn run_linear<B: Backend>(
    context: &B::Context,
    kernel: &<B::Kernels as Kernels<B>>::TailBitingTrellisKernel,
    case: &Case<'_>,
    input: &[bf16],
    batch: u32,
) -> (Vec<f32>, Vec<bf16>) {
    let codes = create_buffer_with_data::<B, u32>(context, case.codes);
    let row_scales = create_buffer_with_data::<B, f16>(context, case.row_scales);
    let input_signs = create_buffer_with_data::<B, u32>(context, case.input_signs);
    let output_signs = create_buffer_with_data::<B, u32>(context, case.output_signs);
    let input = create_buffer_with_data::<B, bf16>(context, input);
    let mut rotated = create_buffer::<B, bf16>(context, (batch * case.columns) as usize);
    let mut sums = create_buffer::<B, f32>(context, (batch * case.columns / 32) as usize);
    let mut output = create_buffer::<B, bf16>(context, (batch * case.rows) as usize);
    let mut decoded = create_buffer::<B, bf16>(context, (case.rows * case.columns) as usize);
    let mut cb = context.create_command_buffer(None, None).unwrap();
    let matrix = TailBitingTrellisMatrix {
        codes: &codes,
        row_scales: &row_scales,
        code: case.code,
        code_scale: 1.0 / 64.0,
        rows: case.rows,
        columns: case.columns,
    };
    kernel.encode_rotate_input(&input, &input_signs, &mut rotated, &mut sums, batch, case.columns, &mut cb).unwrap();
    kernel.encode_gemv(matrix, &rotated, &sums, &mut output, batch, case.rows, &mut cb).unwrap();
    kernel.encode_rotate_output(&mut output, &output_signs, batch, case.rows, case.rows, &mut cb).unwrap();
    kernel.encode_decode(matrix, &mut decoded, &mut cb).unwrap();
    block_on(cb.end_encoding().submit().wait_until_completed()).unwrap();
    (
        buffer_to_vec::<B, bf16>(context, &output).iter().map(|v| v.to_f32()).collect(),
        buffer_to_vec::<B, bf16>(context, &decoded),
    )
}

#[cfg(backend = "metal")]
#[uzu_test]
fn tail_biting_trellis_metal_matches_cpu() {
    let cpu = create_context::<Cpu>();
    let cpu_kernel = <<Cpu as Backend>::Kernels as Kernels<Cpu>>::TailBitingTrellisKernel::new(&cpu).unwrap();
    let metal = create_context::<Metal>();
    let metal_kernel = <<Metal as Backend>::Kernels as Kernels<Metal>>::TailBitingTrellisKernel::new(&metal).unwrap();

    // K = 512 hits the 32-lane GEMV, K = 1152 hits the 8-lane GEMV (with a 128 input block).
    for (index, code) in TailBitingTrellisCode::ALL.into_iter().enumerate() {
        for (rows, columns) in [(256u32, 512u32), (128, 1152)] {
            let words = code.matrix_words(rows, columns) as usize;
            let noise = xorshift_words(
                0x9E37_79B9 ^ (index as u32 * 7919 + columns),
                words + rows as usize + (columns + rows) as usize / 32,
            );
            let (codes, rest) = noise.split_at(words);
            let (raw_scales, signs) = rest.split_at(rows as usize);
            let (input_signs, output_signs) = signs.split_at(columns as usize / 32);
            let row_scales: Vec<f16> =
                raw_scales.iter().map(|w| f16::from_f32(0.5 + (w % 1024) as f32 / 2048.0)).collect();
            let case = Case {
                code,
                rows,
                columns,
                codes,
                row_scales: &row_scales,
                input_signs,
                output_signs,
            };
            for batch in [1u32, 2, 4, 8] {
                let input: Vec<bf16> = xorshift_words(columns + batch, (batch * columns) as usize)
                    .iter()
                    .map(|w| bf16::from_f32((*w % 2001) as f32 / 1000.0 - 1.0))
                    .collect();
                let (cpu_out, cpu_dec) = run_linear::<Cpu>(&cpu, &cpu_kernel, &case, &input, batch);
                let (metal_out, metal_dec) = run_linear::<Metal>(&metal, &metal_kernel, &case, &input, batch);
                let scale = cpu_out.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                for (i, (&actual, &expected)) in metal_out.iter().zip(&cpu_out).enumerate() {
                    assert!(
                        (actual - expected).abs() <= 2e-2 * scale,
                        "{code:?} {rows}x{columns} M={batch} [{i}] {actual} vs {expected}"
                    );
                }
                if batch == 1 {
                    assert_eq!(metal_dec, cpu_dec, "{code:?} {rows}x{columns} decode");
                }
            }
        }
    }
}
