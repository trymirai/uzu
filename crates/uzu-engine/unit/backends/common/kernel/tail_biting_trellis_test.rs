use futures::executor::block_on;
use half::{bf16, f16};
use uzu_engine_macros::uzu_test;

#[cfg(backend = "metal")]
use crate::backends::metal::Metal;
use crate::{
    backends::{
        common::{
            Backend, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context, Kernels,
            kernel::matmul::tail_biting_trellis::{
                TailBitingTrellisCode, TailBitingTrellisKernel, TailBitingTrellisMatrix, decode_matrix, decode_tile,
                input_block,
            },
        },
        cpu::Cpu,
    },
    config::weight_matrix::{AnyWeightMatrixSpec, tail_biting_trellis_spec::TailBitingTrellisSpec},
    tests::helpers::{buffer_to_vec, create_buffer, create_buffer_with_data, create_context},
};

/// The format's reference vectors: per code, the sum and check of the 256 values of the xorshift32 tile, a typical
/// code scale, and the f32 bits of the first four stored-basis weights with row scale f16 0x3555.
const REFERENCE_VECTORS: [(TailBitingTrellisCode, u64, u32, u32, [u32; 4]); 7] = [
    (
        TailBitingTrellisCode::Bits2,
        32953,
        0x0043_D88E,
        0x3C99_E99B,
        [0xBF2D_ADD8, 0x3E82_4B99, 0xBD6F_EDC0, 0x3E04_5C8C],
    ),
    (
        TailBitingTrellisCode::Bits2p5,
        31815,
        0x003F_11F1,
        0x3CA8_4241,
        [0x3E17_B545, 0xBE8D_6D5D, 0xBD9F_2EBE, 0xBE0E_AC46],
    ),
    (
        TailBitingTrellisCode::Bits3,
        33981,
        0x0040_FF36,
        0x3CAB_35F1,
        [0x3F55_53CD, 0x3EA2_C4EE, 0x3F38_CC96, 0x3E21_806D],
    ),
    (
        TailBitingTrellisCode::Bits3p5,
        5395,
        0x000A_6906,
        0x3E14_F4B8,
        [0xBF3A_2642, 0xBEAD_BD4F, 0x3E14_EB69, 0x0000_0000],
    ),
    (
        TailBitingTrellisCode::Bits4,
        7444,
        0x000E_8E63,
        0x3DF6_2ACF,
        [0x3E0F_8FFF, 0x3DCD_16DA, 0xBEAE_536D, 0x3E99_D124],
    ),
    (
        TailBitingTrellisCode::Bits5,
        29464,
        0x0039_5CEA,
        0x3D07_3D59,
        [0xBD4A_CF58, 0x3E5B_B5F4, 0xBD92_794E, 0x3F08_9D72],
    ),
    (
        TailBitingTrellisCode::Bits6,
        29236,
        0x0038_D490,
        0x3D16_A4F8,
        [0xBE03_C81C, 0xBCFB_0341, 0x3D2F_B57B, 0x3F2B_009E],
    ),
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
    for (code, sum, check, code_scale_bits, first_weights) in REFERENCE_VECTORS {
        let tile = xorshift_words(0x1234_5678, code.spec().words() as usize);
        let values = decode_tile(code, &tile);
        assert_eq!(values.iter().map(|&value| u64::from(value)).sum::<u64>(), sum, "{code:?}");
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

fn hadamard(values: &mut [f64]) {
    let mut stride = 1;
    while stride < values.len() {
        for start in (0..values.len()).step_by(2 * stride) {
            for index in start..start + stride {
                let (low, high) = (values[index], values[index + stride]);
                values[index] = low + high;
                values[index + stride] = low - high;
            }
        }
        stride *= 2;
    }
    let normalization = 1.0 / (values.len() as f64).sqrt();
    values.iter_mut().for_each(|value| *value *= normalization);
}

fn sign(
    signs: &[u32],
    index: usize,
) -> f64 {
    if (signs[index / 32] >> (index % 32)) & 1 == 1 {
        -1.0
    } else {
        1.0
    }
}

struct Case {
    code: TailBitingTrellisCode,
    rows: u32,
    columns: u32,
    codes: Vec<u32>,
    row_scales: Vec<f16>,
    input_signs: Vec<u32>,
    output_signs: Vec<u32>,
    code_scale: f32,
}

impl Case {
    fn new(
        code: TailBitingTrellisCode,
        rows: u32,
        columns: u32,
        seed: u32,
    ) -> Self {
        let words = code.matrix_words(rows, columns) as usize;
        let noise = xorshift_words(seed, words + rows as usize + (columns + rows) as usize / 32);
        let (codes, rest) = noise.split_at(words);
        let (row_scales, signs) = rest.split_at(rows as usize);
        let (input_signs, output_signs) = signs.split_at(columns as usize / 32);
        Self {
            code,
            rows,
            columns,
            codes: codes.to_vec(),
            row_scales: row_scales.iter().map(|word| f16::from_f32(0.5 + (word % 1024) as f32 / 2048.0)).collect(),
            input_signs: input_signs.to_vec(),
            output_signs: output_signs.to_vec(),
            code_scale: 1.0 / 64.0,
        }
    }

    /// `W x` in f64 from the format's definition: `s_out * H_out(W~ H_in(s_in * x))`.
    fn reference(
        &self,
        input: &[bf16],
    ) -> Vec<f64> {
        let (rows, columns) = (self.rows as usize, self.columns as usize);
        let weights = decode_matrix(self.code, &self.codes, &self.row_scales, self.code_scale, self.rows, self.columns);
        let mut output = Vec::new();
        for x in input.chunks_exact(columns) {
            let mut rotated: Vec<f64> = x
                .iter()
                .enumerate()
                .map(|(index, value)| f64::from(value.to_f32()) * sign(&self.input_signs, index))
                .collect();
            rotated.chunks_exact_mut(input_block(self.columns) as usize).for_each(hadamard);
            let mut y: Vec<f64> = weights
                .chunks_exact(columns)
                .map(|row| row.iter().zip(&rotated).map(|(weight, value)| f64::from(*weight) * value).sum())
                .collect();
            y.as_chunks_mut::<128>().0.iter_mut().for_each(|block| hadamard(block));
            output.extend(y.iter().enumerate().map(|(index, value)| value * sign(&self.output_signs, index)));
        }
        assert_eq!(output.len(), input.len() / columns * rows);
        output
    }

    fn matrix<T>(
        &self,
        codes: T,
        row_scales: T,
    ) -> TailBitingTrellisMatrix<T> {
        TailBitingTrellisMatrix {
            codes,
            row_scales,
            code: self.code,
            code_scale: self.code_scale,
            rows: self.rows,
            columns: self.columns,
        }
    }

    /// Rotate, GEMV and rotate back on backend `B`.
    fn run<B: Backend>(
        &self,
        context: &B::Context,
        kernel: &<B::Kernels as Kernels>::TailBitingTrellisKernel,
        input: &[bf16],
        batch: u32,
    ) -> Vec<f32> {
        let codes = create_buffer_with_data::<B, u32>(context, &self.codes);
        let row_scales = create_buffer_with_data::<B, f16>(context, &self.row_scales);
        let input_signs = create_buffer_with_data::<B, u32>(context, &self.input_signs);
        let output_signs = create_buffer_with_data::<B, u32>(context, &self.output_signs);
        let input = create_buffer_with_data::<B, bf16>(context, input);
        let mut rotated = create_buffer::<B, bf16>(context, (batch * self.columns) as usize);
        let mut sums = create_buffer::<B, f32>(context, (batch * self.columns / 32) as usize);
        let mut output = create_buffer::<B, bf16>(context, (batch * self.rows) as usize);
        let mut command_buffer = context.create_command_buffer(None, None).unwrap();
        kernel
            .encode_rotate_input(
                &input,
                &input_signs,
                &mut rotated,
                &mut sums,
                batch,
                self.columns,
                &mut command_buffer,
            )
            .unwrap();
        let matrix = self.matrix(&codes, &row_scales);
        kernel.encode_gemv(matrix, &rotated, &sums, &mut output, batch, self.rows, &mut command_buffer).unwrap();
        kernel
            .encode_rotate_output(&mut output, &output_signs, batch, self.rows, self.rows, &mut command_buffer)
            .unwrap();
        block_on(command_buffer.end_encoding().submit().wait_until_completed()).unwrap();
        buffer_to_vec::<B, bf16>(context, &output).iter().map(|value| value.to_f32()).collect()
    }

    /// The stored-basis weights decoded on backend `B`.
    #[cfg(backend = "metal")]
    fn decode<B: Backend>(
        &self,
        context: &B::Context,
        kernel: &<B::Kernels as Kernels>::TailBitingTrellisKernel,
    ) -> Vec<bf16> {
        let codes = create_buffer_with_data::<B, u32>(context, &self.codes);
        let row_scales = create_buffer_with_data::<B, f16>(context, &self.row_scales);
        let mut weights = create_buffer::<B, bf16>(context, (self.rows * self.columns) as usize);
        let mut command_buffer = context.create_command_buffer(None, None).unwrap();
        kernel.encode_decode(self.matrix(&codes, &row_scales), &mut weights, &mut command_buffer).unwrap();
        block_on(command_buffer.end_encoding().submit().wait_until_completed()).unwrap();
        buffer_to_vec::<B, bf16>(context, &weights)
    }
}

/// bf16 rounds the rotated input, the GEMV output and the rotated output: allow a few bf16 steps of the output scale.
fn assert_close(
    actual: &[f32],
    expected: &[f64],
    label: &str,
) {
    let scale = expected.iter().map(|value| value.abs()).fold(0.0, f64::max);
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert!((f64::from(actual) - expected).abs() <= 2e-2 * scale, "{label}: [{index}] {actual} vs {expected}");
    }
}

#[uzu_test]
fn tail_biting_trellis_linear_steps_match_the_format() {
    let cpu = create_context::<Cpu>();
    let cpu_kernel = <<Cpu as Backend>::Kernels as Kernels>::TailBitingTrellisKernel::new(&cpu).unwrap();
    #[cfg(backend = "metal")]
    let metal = create_context::<Metal>();
    #[cfg(backend = "metal")]
    let metal_kernel = <<Metal as Backend>::Kernels as Kernels>::TailBitingTrellisKernel::new(&metal).unwrap();
    // K = 512 and 2048 reach the 32-lane GEMV, K = 1152 the eight-lane one (with a 128 input block).
    for (index, code) in TailBitingTrellisCode::ALL.into_iter().enumerate() {
        for (rows, columns) in [(256, 512), (128, 2048), (256, 1152)] {
            let case = Case::new(code, rows, columns, 0x9E37_79B9 ^ (index as u32 * 7919 + columns));
            for batch in [1u32, 2, 3, 4, 8] {
                let input: Vec<bf16> = xorshift_words(columns + batch, (batch * columns) as usize)
                    .iter()
                    .map(|word| bf16::from_f32((*word % 2001) as f32 / 1000.0 - 1.0))
                    .collect();
                let expected = case.reference(&input);
                let label = format!("{code:?} {rows}x{columns} M={batch}");
                assert_close(&case.run::<Cpu>(&cpu, &cpu_kernel, &input, batch), &expected, &label);
                #[cfg(backend = "metal")]
                assert_close(&case.run::<Metal>(&metal, &metal_kernel, &input, batch), &expected, &label);
            }
            #[cfg(backend = "metal")]
            assert_eq!(
                case.decode::<Metal>(&metal, &metal_kernel),
                case.decode::<Cpu>(&cpu, &cpu_kernel),
                "{code:?} decode"
            );
        }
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
