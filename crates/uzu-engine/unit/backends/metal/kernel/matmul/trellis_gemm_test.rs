use half::{bf16, f16};
use rstest::rstest;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::{
        common::{
            Backend, BufferMut, CommandBufferEncoding, Context,
            gpu_types::gemm::GemmDTransform,
            kernel::{
                ActivationQuantization, ActivationTransform,
                matmul::{
                    ActivationFormat, MatmulA, MatmulArguments, MatmulB, MatmulDOps, MatmulGather, MatmulKernel,
                    MatmulOutput, MatmulShape, OpenTrellisLayout, TailBitingEncoding, TrellisEncoding, WeightFormat,
                },
            },
        },
        metal::{
            Metal,
            context::MetalContext,
            gpu_types::gemm::GemmTiling,
            kernel::matmul::{
                GemmKernel, MatmulMetalKernel,
                gemm::{GemmEngine, GemmPlan},
            },
        },
    },
    data_type::DataType,
    tests::{
        helpers::{buffer_to_vec, create_buffer_with_data, create_sign_buffer, submit_command_buffer},
        matmul::trellis_open::{
            OpenTrellisOperands, V2_T4, V2_T6, V4_T6, V4_T6_R40, V4_T7, V4_T8, V4_T8_NO_RESTART, assert_matches_cpu,
            run_cpu,
        },
        util::shared_metal_context,
    },
};

fn run_metal_forced(
    context: &MetalContext,
    operands: &OpenTrellisOperands,
    tiling: GemmTiling,
    split_k: u32,
) -> Vec<bf16> {
    let mut buffers = operands.allocate::<Metal>(context);
    let mut command_buffer = context.create_command_buffer(None, None).unwrap();
    let arguments = operands.arguments(&mut buffers);
    let gemm = GemmKernel::new(DataType::BF16, DataType::BF16, DataType::BF16);
    let engine = if tiling.is_mxu_variant() {
        GemmEngine::Mxu
    } else {
        GemmEngine::Simdgroup
    };
    let plan = GemmPlan {
        engine,
        tiling,
        split_k,
    };
    gemm.encode_plan(arguments, plan, &mut command_buffer).unwrap();
    submit_command_buffer(command_buffer);
    buffer_to_vec::<Metal, bf16>(context, &buffers.output)
}

fn run_forced(
    context: &MetalContext,
    format: OpenTrellisLayout,
    dimensions: (usize, usize, usize),
    tiling: GemmTiling,
    split_k: u32,
) {
    let operands = OpenTrellisOperands::new(format, dimensions, None);
    let expected = run_cpu(&operands);
    let actual = run_metal_forced(context, &operands, tiling, split_k);
    assert_matches_cpu(&format!("{format:?} {dimensions:?} forced {tiling:?} metal vs cpu"), &expected, &actual);
}

// The forced Metal plans cover the simdgroup and MXU GEMM kernels that the default plan does not reach here.
fn run_forced_plans(format: OpenTrellisLayout) {
    let context = shared_metal_context();
    let whole_blocks = |k: usize| k.is_multiple_of(format.restart_columns.unwrap_or(1) as usize);
    // Simdgroup plans with m up to 8 run the decode kernel. K fits every restart size.
    for m in 1..=8 {
        run_forced(&context, format, (m, 37, 4160), GemmTiling::Tile16x32x32_Simdgroups2x1, 1);
    }
    // The forced plans' K are whole 64-column blocks.
    if whole_blocks(64) {
        for k in [512, 2048] {
            run_forced(&context, format, (1, 1, k), GemmTiling::Tile16x32x32_Simdgroups2x1, 1);
            if context.supports_mxu {
                run_forced(&context, format, (1, 1, k), GemmTiling::Tile16x32x256_Simdgroups1x1, 1);
            }
        }
        if context.supports_mxu {
            run_forced(&context, format, (129, 132, 1024), GemmTiling::Tile128x128x256_Simdgroups4x4, 1);
            run_forced(&context, format, (129, 132, 64), GemmTiling::Tile128x128x256_Simdgroups4x4, 1);
            run_forced(&context, format, (17, 80, 192), GemmTiling::Tile32x64x256_Simdgroups2x2, 1);
            run_forced(&context, format, (17, 80, 192), GemmTiling::Tile16x32x256_Simdgroups1x1, 1);
            run_forced(&context, format, (7, 80, 192), GemmTiling::Tile16x32x256_Simdgroups1x1, 1);
        }
        run_forced(&context, format, (9, 68, 6144), GemmTiling::Tile16x32x32_Simdgroups2x1, 4);
        run_forced(&context, format, (33, 68, 6144), GemmTiling::Tile32x32x32_Simdgroups2x2, 4);
        run_forced(&context, format, (65, 68, 6144), GemmTiling::Tile64x64x32_Simdgroups2x2, 4);
    }
}

#[rstest]
#[test_attr(uzu_test)]
#[case::v4_t8(V4_T8)]
#[case::v2_t6(V2_T6)]
#[case::v2_t4(V2_T4)]
#[case::v4_t6(V4_T6)]
#[case::v4_t7(V4_T7)]
#[case::v4_t6_r40(V4_T6_R40)]
#[case::v4_t8_no_restart(V4_T8_NO_RESTART)]
#[case::v2_t1(OpenTrellisLayout { transition_bits: 1, ..V2_T4 })]
#[case::v2_t9(OpenTrellisLayout { transition_bits: 9, ..V2_T4 })]
#[case::v2_t10(OpenTrellisLayout { transition_bits: 10, ..V2_T4 })]
#[case::v4_t1(OpenTrellisLayout { transition_bits: 1, ..V4_T8_NO_RESTART })]
#[case::v4_t2(OpenTrellisLayout { transition_bits: 2, ..V4_T8_NO_RESTART })]
fn open_trellis_forced_plans_match_cpu_reference(#[case] format: OpenTrellisLayout) {
    run_forced_plans(format);
}

fn check_prefill(
    k: u32,
    m: u32,
) {
    const N: u32 = 45;
    const STRIDE: u32 = 53;
    let context = shared_metal_context();
    if !context.supports_mxu {
        return;
    }
    let kernel = MatmulMetalKernel::new(&context, DataType::BF16, DataType::BF16, DataType::BF16).unwrap();
    let mut input = vec![bf16::ZERO; (m * k) as usize];
    let mut signs = vec![1i32; k as usize];
    signs[0] = -1;
    let amplitude = |token: usize| [0.0, -2.0, 0.5, 1.0][token % 4];
    for (token, row) in input.chunks_exact_mut(k as usize).enumerate() {
        let scale = amplitude(token);
        row[0] = bf16::from_f32(30.25 * scale);
        row[512] = bf16::from_f32(-95.0 * scale);
        row[k as usize - 128] = bf16::from_f32(127.0 * scale);
    }
    let input = create_buffer_with_data::<Metal, _>(&context, &input);
    let signs = create_sign_buffer::<Metal>(&context, &signs);
    let scales = create_buffer_with_data::<Metal, _>(&context, &[f16::ONE; N as usize]);
    for (bits, refined) in [(3.5, 12.0), (4.0, 12.0), (5.0, 49.0), (6.0, 45.0)] {
        let encoding = TailBitingEncoding::new(bits, 1.0 / 32.0).unwrap();
        let trellis = TrellisEncoding::TailBiting(encoding);
        let shape = MatmulShape {
            m,
            n: N,
            k,
            a: ActivationFormat::Bf16,
            b: WeightFormat::Trellis(trellis.layout()),
            b_transpose: true,
            b_leading_dimension: None,
            gathered: false,
            d_transform: GemmDTransform::empty(),
        };
        let layout = Default::default();
        let prepared = kernel.activation_preparation(&shape, layout, &context);
        let format = kernel.select_activation_format(&shape, layout, prepared, &context);
        assert!(matches!(format, ActivationFormat::Int8(_)));
        let transform = ActivationTransform::<Metal>::quantize(&context, DataType::BF16, 128, format).unwrap();
        let mut weights = vec![0u32; encoding.layout.code_words(48, k) as usize];
        let panel = weights.len() / 3;
        for tile in weights[panel..2 * panel].chunks_exact_mut(encoding.layout.words_per_tile() as usize) {
            tile[2 * encoding.layout.coarse_bits as usize..].fill(u32::MAX);
        }
        let codes = create_buffer_with_data::<Metal, _>(&context, &weights);
        let mut output = create_buffer_with_data::<Metal, _>(&context, &vec![bf16::ONE; (m * STRIDE) as usize]);
        let mut cb = context.create_command_buffer(None, None).unwrap();
        let x = transform.prepare_quantized(&input, Some(&signs), m, k, &mut cb).unwrap();
        kernel
            .encode(
                MatmulArguments {
                    a: x.as_ref(),
                    b: MatmulB::Trellis {
                        codes: &codes,
                        row_scales: &scales,
                        encoding: trellis,
                    },
                    b_leading_dimension: None,
                    b_transpose: true,
                    output: MatmulOutput {
                        values: &mut output,
                        row_stride: Some(STRIDE),
                        ops: MatmulDOps::none(),
                    },
                    gather: None::<MatmulGather<&<Metal as Backend>::GlobalGpuBuffer>>,
                    m,
                    n: N,
                    k,
                },
                &mut cb,
            )
            .unwrap();
        submit_command_buffer(cb);
        let result = buffer_to_vec::<Metal, bf16>(&context, &output);
        for (token, row) in result.as_chunks::<{ STRIDE as usize }>().0.iter().enumerate() {
            // The signed first impulse rounds from -30.25 to -30 in the shared scale.
            let sum = (127.0 - 95.0 - 30.0) * amplitude(token) * 128.0_f32.sqrt();
            for (column, &value) in row[..N as usize].iter().enumerate() {
                let level = if (16..32).contains(&column) {
                    refined
                } else {
                    0.0
                };
                let expected = bf16::from_f32((level - encoding.params.center) * encoding.params.code_scale * sum);
                assert_eq!(value, expected, "{bits} bpw, token {token}, column {column}");
            }
            assert!(row[N as usize..].iter().all(|&x| x == bf16::ONE));
        }
    }
}

#[uzu_test]
fn tail_biting_prefill_quantizes_rotated_rows() {
    check_prefill(2048, 17);
    check_prefill(2048, 67);
    check_prefill(4096, 129);
    check_prefill(6144, 33);
}

#[uzu_test]
fn tail_biting_int8_matches_full_precision() {
    const K: u32 = 512;
    let context = shared_metal_context();
    if !context.supports_mxu {
        return;
    }
    let kernel = MatmulMetalKernel::new(&context, DataType::BF16, DataType::BF16, DataType::BF16).unwrap();
    for (bits, m, n) in [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0]
        .into_iter()
        .flat_map(|bits| [(2, 45), (16, 4096), (17, 45), (64, 4096), (67, 48), (323, 2048)].map(|(m, n)| (bits, m, n)))
    {
        let encoding = TailBitingEncoding::new(bits, 1.0 / 32.0).unwrap();
        let codes: Vec<u32> =
            (0..encoding.layout.code_words(n, K)).map(|i| i.wrapping_mul(0x9E37_79B9).rotate_left(i % 31)).collect();
        let codes = create_buffer_with_data::<Metal, _>(&context, &codes);
        let scales = create_buffer_with_data::<Metal, _>(&context, &vec![f16::ONE; n as usize]);
        let x: Vec<i8> = (0..m * K).map(|i| (i.wrapping_mul(0x9E37_79B9) >> 25) as i8 - 63).collect();
        let sums: Vec<i32> =
            x.as_chunks::<{ K as usize }>().0.iter().map(|row| row.iter().copied().map(i32::from).sum()).collect();
        let values: Vec<bf16> = x.iter().map(|&v| bf16::from_f32(f32::from(v))).collect();
        let run = |a: MatmulA<&<Metal as Backend>::GlobalGpuBuffer>| {
            let mut output = create_buffer_with_data::<Metal, _>(&context, &vec![bf16::ONE; (m * n) as usize]);
            let mut cb = context.create_command_buffer(None, None).unwrap();
            kernel
                .encode(
                    MatmulArguments {
                        a,
                        b: MatmulB::Trellis {
                            codes: &codes,
                            row_scales: &scales,
                            encoding: TrellisEncoding::TailBiting(encoding),
                        },
                        b_leading_dimension: None,
                        b_transpose: true,
                        output: MatmulOutput::new(&mut output, MatmulDOps::none()),
                        gather: None::<MatmulGather<&<Metal as Backend>::GlobalGpuBuffer>>,
                        m,
                        n,
                        k: K,
                    },
                    &mut cb,
                )
                .unwrap();
            submit_command_buffer(cb);
            buffer_to_vec::<Metal, bf16>(&context, &output)
        };
        let int8 = run(MatmulA::Int8Symmetric {
            values: &create_buffer_with_data::<Metal, _>(&context, &x),
            scales: &create_buffer_with_data::<Metal, _>(&context, &vec![1.0f32; m as usize]),
            group_sums: Some(&create_buffer_with_data::<Metal, _>(&context, &sums)),
            quantization: ActivationQuantization::per_row(K).unwrap(),
        });
        let full = run(MatmulA::full_precision(&create_buffer_with_data::<Metal, _>(&context, &values)));
        for (index, (&a, &b)) in int8.iter().zip(&full).enumerate() {
            let tolerance = (b.to_f32().abs() / 128.0).max(0.25);
            assert!((a.to_f32() - b.to_f32()).abs() <= tolerance, "{bits} bpw, M={m}, N={n}, {index}: {a} vs {b}");
        }
    }
}

#[uzu_test]
fn tail_biting_int8_forced_plans_match_reference() {
    let context = shared_metal_context();
    if !context.supports_mxu {
        return;
    }
    const K: u32 = 512;
    const STRIDE: u32 = 48;
    let gemm = GemmKernel::new(DataType::BF16, DataType::BF16, DataType::BF16);
    let encoding = TailBitingEncoding::new(5.0, 1.0 / 64.0).unwrap();
    let trellis = TrellisEncoding::TailBiting(encoding);
    let mut weights = vec![0u32; encoding.layout.code_words(48, K) as usize];
    let panel = weights.len() / 3;
    for tile in weights[panel..2 * panel].chunks_exact_mut(encoding.layout.words_per_tile() as usize) {
        tile[2 * encoding.layout.coarse_bits as usize..].fill(u32::MAX);
    }
    let codes = create_buffer_with_data::<Metal, _>(&context, &weights);
    let mut signs_vec = vec![1i32; K as usize];
    signs_vec[0] = -1;
    let signs = create_sign_buffer::<Metal>(&context, &signs_vec);
    let quant = ActivationFormat::Int8(ActivationQuantization::per_row(K).unwrap());
    let transform = ActivationTransform::<Metal>::quantize(&context, DataType::BF16, 128, quant).unwrap();
    let amplitude = |token: usize| [0.0, -2.0, 0.5, 1.0][token % 4];
    let plans = [
        (
            GemmPlan {
                engine: GemmEngine::Mxu,
                tiling: GemmTiling::Tile64x32x256_Simdgroups1x2,
                split_k: 1,
            },
            45u32,
        ),
        (
            GemmPlan {
                engine: GemmEngine::Mxu,
                tiling: GemmTiling::Tile64x32x256_Simdgroups1x2,
                split_k: 2,
            },
            48u32,
        ),
        (
            GemmPlan {
                engine: GemmEngine::Mxu,
                tiling: GemmTiling::Tile64x32x128_Simdgroups1x2x2,
                split_k: 1,
            },
            45u32,
        ),
        (
            GemmPlan {
                engine: GemmEngine::Mxu,
                tiling: GemmTiling::Tile64x32x128_Simdgroups1x2x2,
                split_k: 1,
            },
            48u32,
        ),
        (
            GemmPlan {
                engine: GemmEngine::Mxu,
                tiling: GemmTiling::Tile64x16x256_Simdgroups1x1x4,
                split_k: 1,
            },
            45u32,
        ),
        (
            GemmPlan {
                engine: GemmEngine::Mxu,
                tiling: GemmTiling::Tile16x32x256_Simdgroups1x1,
                split_k: 1,
            },
            45u32,
        ),
        (
            GemmPlan {
                engine: GemmEngine::Mxu,
                tiling: GemmTiling::Tile16x32x128_Simdgroups1x2x2,
                split_k: 1,
            },
            48u32,
        ),
        (
            GemmPlan {
                engine: GemmEngine::Mxu,
                tiling: GemmTiling::Tile16x16x256_Simdgroups1x1x4,
                split_k: 1,
            },
            45u32,
        ),
    ];
    let scales = create_buffer_with_data::<Metal, _>(&context, &[f16::ONE; STRIDE as usize]);
    for m in [2u32, 8, 16, 17, 32, 33, 64, 67] {
        let mut x = vec![bf16::ZERO; (m * K) as usize];
        for (token, row) in x.as_chunks_mut::<{ K as usize }>().0.iter_mut().enumerate() {
            let a = amplitude(token);
            row[0] = bf16::from_f32(30.25 * a);
            row[128] = bf16::from_f32(127.0 * a);
            row[256] = bf16::from_f32(-95.0 * a);
        }
        let input = create_buffer_with_data::<Metal, _>(&context, &x);
        for (plan, n) in plans {
            let mut output = create_buffer_with_data::<Metal, _>(&context, &vec![bf16::ONE; (m * STRIDE) as usize]);
            let mut cb = context.create_command_buffer(None, None).unwrap();
            let prepared = transform.prepare_quantized(&input, Some(&signs), m, K, &mut cb).unwrap();
            gemm.encode_plan(
                MatmulArguments {
                    a: prepared.as_ref(),
                    b: MatmulB::Trellis {
                        codes: &codes,
                        row_scales: &scales,
                        encoding: trellis,
                    },
                    b_leading_dimension: None,
                    b_transpose: true,
                    output: MatmulOutput {
                        values: &mut output,
                        row_stride: Some(STRIDE),
                        ops: MatmulDOps::none(),
                    },
                    gather: None::<MatmulGather<&<Metal as Backend>::GlobalGpuBuffer>>,
                    m,
                    n,
                    k: K,
                },
                plan,
                &mut cb,
            )
            .unwrap();
            submit_command_buffer(cb);
            let result = buffer_to_vec::<Metal, bf16>(&context, &output);
            for (token, row) in result.as_chunks::<{ STRIDE as usize }>().0.iter().enumerate() {
                let sum = (127.0 - 95.0 - 30.0) * amplitude(token) * 128.0_f32.sqrt();
                for (column, &value) in row[..n as usize].iter().enumerate() {
                    let level = if (16..32).contains(&column) {
                        49.0
                    } else {
                        0.0
                    };
                    let expected = bf16::from_f32((level - encoding.params.center) * encoding.params.code_scale * sum);
                    assert_eq!(
                        value, expected,
                        "{:?} split_k={} m={m} n={n} token={token} col={column}",
                        plan.tiling, plan.split_k
                    );
                }
                assert!(row[n as usize..].iter().all(|&v| v == bf16::ONE));
            }
        }
    }
}

#[uzu_test]
fn tail_biting_shares_paired_rows_between_adjacent_outputs() {
    const K: u32 = 1536;
    const COLUMNS: u32 = 32;
    const STRIDE: u32 = 2 * COLUMNS;
    let context = shared_metal_context();
    let gemm = GemmKernel::new(DataType::BF16, DataType::BF16, DataType::BF16);
    let plan = GemmPlan {
        engine: GemmEngine::Simdgroup,
        tiling: GemmTiling::Tile8x32x64_Simdgroups1x2x4,
        split_k: 1,
    };
    let rht = ActivationTransform::<Metal>::input_rht(&context, DataType::BF16, 128, false).unwrap();
    let pair_rows =
        ActivationTransform::<Metal>::quantize(&context, DataType::BF16, 128, ActivationFormat::PairedRows).unwrap();
    let signs: Vec<i32> = (0..K).map(|i| 1 - 2 * i32::from(i % 3 == 0)).collect();
    let signs = create_sign_buffer::<Metal>(&context, &signs);
    let scales = create_buffer_with_data::<Metal, _>(&context, &[f16::ONE; COLUMNS as usize]);
    let encoding = TailBitingEncoding::new(2.5, 1.0 / 32.0).unwrap();
    let codes = [0x9E37_79B9u32, 0x85EB_CA77].map(|seed| {
        let words: Vec<u32> = (1..=encoding.layout.code_words(COLUMNS, K)).map(|i| i.wrapping_mul(seed)).collect();
        create_buffer_with_data::<Metal, _>(&context, &words)
    });
    for m in [2, 5, 8, 67] {
        let input: Vec<bf16> = (0..m * K).map(|i| bf16::from_f32((i as f32 * 0.37).sin())).collect();
        let input = create_buffer_with_data::<Metal, _>(&context, &input);
        let run = |paired: bool| {
            let mut output = create_buffer_with_data::<Metal, _>(&context, &vec![bf16::ZERO; (m * STRIDE) as usize]);
            let mut cb = context.create_command_buffer(None, None).unwrap();
            let a = if paired {
                pair_rows.prepare_quantized(&input, Some(&signs), m, K, &mut cb).unwrap()
            } else {
                let mut rotated = cb.allocate_scratch((m * K) as usize * size_of::<bf16>()).unwrap();
                rht.encode_fp(&input, &mut rotated, Some(&signs), m, K, &mut cb);
                MatmulA::full_precision(rotated)
            };
            for (part, codes) in codes.iter().enumerate() {
                let first = part * COLUMNS as usize;
                let end = ((m - 1) * STRIDE + COLUMNS) as usize + first;
                let arguments = MatmulArguments {
                    a: a.as_ref(),
                    b: MatmulB::Trellis {
                        codes,
                        row_scales: &scales,
                        encoding: TrellisEncoding::TailBiting(encoding),
                    },
                    b_leading_dimension: None,
                    b_transpose: true,
                    output: MatmulOutput {
                        values: (&mut output).subrange_mut(first * size_of::<bf16>()..end * size_of::<bf16>()),
                        row_stride: Some(STRIDE),
                        ops: MatmulDOps::none(),
                    },
                    gather: None::<MatmulGather<&<Metal as Backend>::GlobalGpuBuffer>>,
                    m,
                    n: COLUMNS,
                    k: K,
                };
                gemm.encode_plan(arguments, plan, &mut cb).unwrap();
            }
            drop(a);
            submit_command_buffer(cb);
            buffer_to_vec::<Metal, bf16>(&context, &output)
        };
        let paired = run(true);
        assert!(paired.iter().any(|&value| value != bf16::ZERO));
        assert_eq!(paired, run(false), "M={m}");
    }
}

struct StackPart {
    first: u32,
    rows: u32,
    values: <Metal as Backend>::GlobalGpuBuffer,
    encoding: Option<TailBitingEncoding>,
}

/// Parts of one projection: three trellis matrices and one BF16 matrix, each in its own columns of the output.
struct Stack {
    k: u32,
    stride: u32,
    scales: <Metal as Backend>::GlobalGpuBuffer,
    parts: Vec<StackPart>,
}

impl Stack {
    fn new(
        context: &MetalContext,
        k: u32,
        trellis: &[(u32, f32)],
        dense_rows: u32,
    ) -> Self {
        let mut first = 0;
        let mut parts = Vec::new();
        for &(rows, bits) in trellis {
            let encoding = TailBitingEncoding::new(bits, 1.0 / 32.0).unwrap();
            let words: Vec<u32> =
                (1..=encoding.layout.code_words(rows, k)).map(|i| (i + first).wrapping_mul(0x9E37_79B9)).collect();
            parts.push(StackPart {
                first,
                rows,
                values: create_buffer_with_data::<Metal, _>(context, &words),
                encoding: Some(encoding),
            });
            first += rows;
        }
        if dense_rows > 0 {
            let weights: Vec<bf16> = (0..dense_rows * k).map(|i| bf16::from_f32((i as f32 * 0.71).sin())).collect();
            parts.push(StackPart {
                first,
                rows: dense_rows,
                values: create_buffer_with_data::<Metal, _>(context, &weights),
                encoding: None,
            });
            first += dense_rows;
        }
        Self {
            k,
            stride: first,
            scales: create_buffer_with_data::<Metal, _>(context, &vec![f16::ONE; first as usize]),
            parts,
        }
    }

    /// Without `together`, every part has its own command buffer.
    fn run(
        &self,
        context: &MetalContext,
        m: u32,
        together: bool,
    ) -> Vec<bf16> {
        let kernel = MatmulMetalKernel::new(context, DataType::BF16, DataType::BF16, DataType::BF16).unwrap();
        let input: Vec<bf16> = (0..m * self.k).map(|i| bf16::from_f32((i as f32 * 0.37).sin())).collect();
        let input = create_buffer_with_data::<Metal, _>(context, &input);
        let mut output = create_buffer_with_data::<Metal, _>(context, &vec![bf16::ZERO; (m * self.stride) as usize]);
        let mut cb = context.create_command_buffer(None, None).unwrap();
        for part in &self.parts {
            let range = part.first as usize..((m - 1) * self.stride + part.first + part.rows) as usize;
            let b = match part.encoding {
                Some(encoding) => MatmulB::Trellis {
                    codes: &part.values,
                    row_scales: &self.scales,
                    encoding: TrellisEncoding::TailBiting(encoding),
                },
                None => MatmulB::full_precision(&part.values),
            };
            let arguments = MatmulArguments {
                a: MatmulA::full_precision(&input),
                b,
                b_leading_dimension: None,
                b_transpose: true,
                output: MatmulOutput {
                    values: (&mut output).subrange_mut(range.start * size_of::<bf16>()..range.end * size_of::<bf16>()),
                    row_stride: Some(self.stride),
                    ops: MatmulDOps::none(),
                },
                gather: None::<MatmulGather<&<Metal as Backend>::GlobalGpuBuffer>>,
                m,
                n: part.rows,
                k: self.k,
            };
            kernel.encode(arguments, &mut cb).unwrap();
            if !together {
                submit_command_buffer(cb);
                cb = context.create_command_buffer(None, None).unwrap();
            }
        }
        submit_command_buffer(cb);
        buffer_to_vec::<Metal, bf16>(context, &output)
    }
}

#[uzu_test]
fn stacked_parts_run_together_like_apart() {
    let context = shared_metal_context();
    // The second stack has parts whose widths are not whole tiles.
    for (k, trellis, dense_rows) in
        [(1536, &[(256, 2.5), (512, 4.0), (256, 3.0)][..], 64), (1024, &[(45, 2.0), (37, 5.0)][..], 41)]
    {
        let stack = Stack::new(&context, k, trellis, dense_rows);
        for m in [1, 2, 7, 16, 17, 64, 67] {
            let apart = stack.run(&context, m, false);
            assert!(apart.chunks_exact(stack.stride as usize).all(|row| {
                stack
                    .parts
                    .iter()
                    .all(|part| row[part.first as usize..][..part.rows as usize].iter().any(|&x| x != bf16::ZERO))
            }));
            for _ in 0..4 {
                assert_eq!(stack.run(&context, m, true), apart, "M={m} K={k}");
            }
        }
    }
}
