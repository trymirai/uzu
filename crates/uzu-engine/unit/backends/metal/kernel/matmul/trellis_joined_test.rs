use half::{bf16, f16};
use uzu_engine_macros::uzu_test;

use crate::{
    backends::{
        common::{
            Backend, Context, Kernels,
            kernel::{
                ActivationQuantization,
                matmul::{
                    MatmulA, MatmulArguments, MatmulB, MatmulDOps, MatmulGather, MatmulKernel, MatmulOutput,
                    TailBitingEncoding, TrellisEncoding,
                },
            },
        },
        cpu::Cpu,
        metal::{
            Metal,
            gpu_types::gemm::GemmTiling,
            kernel::matmul::gemm::{GemmEngine, GemmPlan},
        },
    },
    data_type::DataType,
    tests::helpers::{buffer_to_vec, create_buffer, create_buffer_with_data, create_context, submit_command_buffer},
};

const RATES: [f32; 7] = [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0];
const BATCHES: [usize; 11] = [1, 2, 3, 4, 8, 9, 16, 17, 32, 67, 130];
const INT8_K: usize = 512;

#[derive(Clone, Copy, Debug)]
enum Path {
    Selected,
    Engine(GemmEngine),
    Int8(Option<GemmPlan>),
}

/// Codes with integer inputs, so that every product before the final rounding to bf16 is exact.
struct Projection<'a> {
    codes: &'a [u32],
    encoding: TailBitingEncoding,
    inputs: Vec<i8>,
    row_scales: Vec<f16>,
    m: usize,
    k: usize,
}

impl<'a> Projection<'a> {
    fn new(
        codes: &'a [u32],
        encoding: TailBitingEncoding,
        (m, n, k): (usize, usize, usize),
    ) -> Self {
        Self {
            codes,
            encoding,
            inputs: (0..m * k).map(|i| ((i * 7919 + i / 13) % 7) as i8 - 3).collect(),
            row_scales: (0..n).map(|row| f16::from_f32(1.0 / (1 << (row % 4)) as f32)).collect(),
            m,
            k,
        }
    }

    fn run<B: Backend>(
        &self,
        context: &B::Context,
        encode: impl FnOnce(
            MatmulArguments<
                '_,
                B,
                &B::GlobalGpuBuffer,
                &B::GlobalGpuBuffer,
                &mut B::GlobalGpuBuffer,
                &B::GlobalGpuBuffer,
            >,
            &mut B::Encoder,
        ),
        int8: bool,
    ) -> Vec<bf16> {
        let n = self.row_scales.len();
        let codes = create_buffer_with_data::<B, _>(context, self.codes);
        let row_scales = create_buffer_with_data::<B, _>(context, &self.row_scales);
        let values: Vec<bf16> = self.inputs.iter().map(|&value| bf16::from_f32(f32::from(value))).collect();
        let full = create_buffer_with_data::<B, _>(context, &values);
        let bytes = create_buffer_with_data::<B, _>(context, &self.inputs);
        let sums: Vec<i32> =
            self.inputs.chunks_exact(self.k).map(|row| row.iter().copied().map(i32::from).sum()).collect();
        let sums = create_buffer_with_data::<B, _>(context, &sums);
        let ones = create_buffer_with_data::<B, _>(context, &vec![1.0f32; self.m]);
        let mut output = create_buffer::<B, bf16>(context, self.m * n);
        let mut command_buffer = context.create_command_buffer(None, None).unwrap();
        let arguments = MatmulArguments {
            a: if int8 {
                MatmulA::Int8Symmetric {
                    values: &bytes,
                    scales: &ones,
                    group_sums: Some(&sums),
                    quantization: ActivationQuantization::per_row(self.k as u32).unwrap(),
                }
            } else {
                MatmulA::full_precision(&full)
            },
            b: MatmulB::Trellis {
                codes: &codes,
                row_scales: &row_scales,
                encoding: TrellisEncoding::TailBiting(self.encoding),
            },
            b_leading_dimension: None,
            b_transpose: true,
            output: MatmulOutput::new(&mut output, MatmulDOps::none()),
            gather: None::<MatmulGather<&B::GlobalGpuBuffer>>,
            m: self.m as u32,
            n: n as u32,
            k: self.k as u32,
        };
        encode(arguments, &mut command_buffer);
        submit_command_buffer(command_buffer);
        buffer_to_vec::<B, bf16>(context, &output)
    }

    fn check<B: Backend>(
        &self,
        actual: &[bf16],
        expected: impl Fn(usize, usize) -> f32,
        label: &str,
    ) {
        for (token, row) in actual.chunks_exact(self.row_scales.len()).enumerate() {
            for (output, &value) in row.iter().enumerate() {
                let reference = expected(token, output);
                assert_eq!(value, bf16::from_f32(reference), "{label}, token {token}, output {output}");
            }
        }
    }
}

fn plan(tiling: GemmTiling) -> GemmPlan {
    GemmPlan {
        engine: GemmEngine::Mxu,
        tiling,
        split_k: 1,
    }
}

fn check(
    codes: &[u32],
    levels: &[u8],
    bits: f32,
    n: usize,
    k: usize,
) {
    let encoding = TailBitingEncoding::joined(bits, 1.0 / 32.0).unwrap();
    let cpu = create_context::<Cpu>();
    let metal = create_context::<Metal>();
    let cpu_kernel = <<Cpu as Backend>::Kernels as Kernels<Cpu>>::MatmulKernel::new(
        &cpu,
        DataType::BF16,
        DataType::BF16,
        DataType::BF16,
    )
    .unwrap();
    let kernel = <<Metal as Backend>::Kernels as Kernels<Metal>>::MatmulKernel::new(
        &metal,
        DataType::BF16,
        DataType::BF16,
        DataType::BF16,
    )
    .unwrap();
    let mut paths = vec![Path::Selected, Path::Engine(GemmEngine::Simdgroup)];
    if metal.supports_mxu && encoding.layout.fine_bits != 0 && k.is_multiple_of(64) {
        paths.push(Path::Engine(GemmEngine::Mxu));
    }
    if metal.supports_mxu && k == INT8_K {
        paths.push(Path::Int8(None));
        paths.extend(
            [
                GemmTiling::Tile64x32x256_Simdgroups1x2,
                GemmTiling::Tile64x32x128_Simdgroups1x2x2,
                GemmTiling::Tile64x16x256_Simdgroups1x1x4,
                GemmTiling::Tile16x32x256_Simdgroups1x1,
                GemmTiling::Tile16x32x128_Simdgroups1x2x2,
                GemmTiling::Tile16x16x256_Simdgroups1x1x4,
            ]
            .map(|tiling| Path::Int8(Some(plan(tiling)))),
        );
    }
    for m in BATCHES {
        let projection = Projection::new(codes, encoding, (m, n, k));
        let expected = |token: usize, output: usize| {
            let sum: f32 = levels[output * k..(output + 1) * k]
                .iter()
                .zip(&projection.inputs[token * k..])
                .map(|(&level, &input)| (f32::from(level) - encoding.params.center) * f32::from(input))
                .sum();
            sum * encoding.params.code_scale * projection.row_scales[output].to_f32()
        };
        let label = |path: &str| format!("{path}, {bits} bits, M={m}, N={n}, K={k}");
        let actual =
            projection.run::<Cpu>(&cpu, |arguments, encoder| cpu_kernel.encode(arguments, encoder).unwrap(), false);
        projection.check::<Cpu>(&actual, expected, &label("CPU"));
        for &path in &paths {
            // Main keeps single rows off the MXU below three free bits.
            if m == 1 && encoding.layout.fine_bits < 3 && matches!(path, Path::Engine(GemmEngine::Mxu)) {
                continue;
            }
            let actual = projection.run::<Metal>(
                &metal,
                |arguments, encoder| match path {
                    Path::Selected | Path::Int8(None) => kernel.encode(arguments, encoder).unwrap(),
                    Path::Engine(engine) => kernel.encode_with_gemm_engine(arguments, engine, encoder).unwrap(),
                    Path::Int8(Some(plan)) => kernel.gemm.encode_plan(arguments, plan, encoder).unwrap(),
                },
                matches!(path, Path::Int8(_)),
            );
            projection.check::<Metal>(&actual, expected, &label(&format!("{path:?}")));
        }
    }
}

/// `JOINED_FIXTURE` holds codes written by the encoder's packer and the levels they stand for: per rate and K, the
/// words of 48 rows, then 48 x K bytes.
#[uzu_test]
#[ignore]
fn joined_runs_match_the_encoder() {
    const N: usize = 48;
    let file = std::fs::read(std::env::var("JOINED_FIXTURE").expect("JOINED_FIXTURE is not set")).unwrap();
    let mut rest = file.as_slice();
    for bits in RATES {
        let layout = TailBitingEncoding::joined(bits, 1.0).unwrap().layout;
        for k in [16, 128, 192, 256, 384, 512] {
            let (codes, tail) = rest.split_at(layout.code_words(N as u32, k as u32) as usize * size_of::<u32>());
            let (levels, tail) = tail.split_at(N * k);
            rest = tail;
            let codes: Vec<u32> = codes.as_chunks::<4>().0.iter().map(|&word| u32::from_le_bytes(word)).collect();
            for n in [N, N - 3, 17] {
                check(&codes, levels, bits, n, k);
            }
        }
        println!("{bits} bits: every K, N, M and kernel path is exact");
    }
    assert!(rest.is_empty());
}
