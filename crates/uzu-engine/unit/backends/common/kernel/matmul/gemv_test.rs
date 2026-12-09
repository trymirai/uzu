use std::fmt::{Debug, Display};

use futures::executor::block_on;
use half::bf16;
use num_traits::Float;
use rstest::rstest;
use uzu_engine_macros::uzu_test;

#[cfg(backend = "metal")]
use crate::backends::metal::Metal;
use crate::{
    backends::{
        common::{
            Backend, BufferRef, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context,
            gpu_types::quantization_method::QuantizationMethod,
            kernel::{
                Kernels,
                matmul::{
                    ActivationFormat, MatmulA, MatmulArguments, MatmulB, MatmulDOps, MatmulGather, MatmulKernel,
                    MatmulOutput,
                },
            },
        },
        cpu::Cpu,
    },
    config::weight_matrix::{
        AnyWeightMatrixSpec, Layout,
        full_precision_spec::FullPrecisionSpec,
        output_stack::{OutputStackPart, OutputStackSpec},
    },
    data_type::DataTypeRepr,
    encodable_block::linear::{InputAccess, InputPreparationMode, OutputBasis, OutputRows, OutputStack},
    safetensors::ParameterLoader,
    tests::{
        assert::{assert_eq_float, assert_parity},
        helpers::{
            buffer_readback, buffer_to_vec, create_buffer_with_data, for_each_backend, for_each_non_cpu_backend,
        },
        matmul::{QuantBuffers, QuantInput, quant_tolerance, run_quant_cpu},
    },
};

struct Input<T: DataTypeRepr + Float> {
    a: Box<[T]>,
    b: Box<[T]>,
    m: usize,
    k: usize,
    n: usize,
    ids: Option<Box<[u32]>>,
    gather_first_row: u32,
    soft_cap: Option<f32>,
}

const UNWRITTEN: f32 = 7.0;

fn get_test_data<T: DataTypeRepr + Float>(
    m: usize,
    k: usize,
    n: usize,
) -> Input<T> {
    let a: Vec<T> = (0..m * k).map(|i| T::from(((i % 13) as f32) * 0.1 - 0.6).unwrap()).collect();
    let b: Vec<T> = (0..n * k).map(|i| T::from(((i % 17) as f32) * 0.1 - 0.8).unwrap()).collect();

    Input {
        a: a.into_boxed_slice(),
        b: b.into_boxed_slice(),
        m,
        k,
        n,
        ids: None,
        gather_first_row: 0,
        soft_cap: None,
    }
}

// Encode one GEMV (dense, or a per-row B-row gather when `gather` is set) and copy out.
fn run_gemv<B: Backend, T: DataTypeRepr + Float>(
    context: &B::Context,
    a: impl BufferRef<Backend = B>,
    b: MatmulB<impl BufferRef<Backend = B>>,
    gather: Option<MatmulGather<impl BufferRef<Backend = B>>>,
    m: usize,
    n_out: usize,
    k: usize,
    soft_cap: Option<f32>,
) -> Vec<T> {
    let mut d = create_buffer_with_data::<B, T>(context, &vec![T::from(UNWRITTEN).unwrap(); m * n_out]);
    let mut kernel =
        <B::Kernels as Kernels>::MatmulKernel::new(context, T::data_type(), T::data_type(), T::data_type())
            .expect("MatmulKernel");
    let mut command_buffer = context.create_command_buffer(None, None).expect("command buffer");
    kernel
        .encode(
            MatmulArguments {
                a: MatmulA::FullPrecision {
                    values: a,
                    offset: 0,
                },
                b,
                b_leading_dimension: None,
                b_transpose: true,
                output: MatmulOutput::new(
                    &mut d,
                    MatmulDOps {
                        soft_cap,
                        ..MatmulDOps::none()
                    },
                ),
                gather,
                m: m as u32,
                n: n_out as u32,
                k: k as u32,
            },
            &mut command_buffer,
        )
        .expect("encode failed");
    block_on(command_buffer.end_encoding().submit().wait_until_completed()).unwrap();
    buffer_to_vec::<B, T>(context, &d)
}

fn get_output<T: DataTypeRepr + Float, B: Backend>(input: &Input<T>) -> Vec<T> {
    let context = block_on(B::Context::new()).expect("Failed to create Context");
    let a = create_buffer_with_data::<B, T>(&context, &input.a);
    let weights = create_buffer_with_data::<B, T>(&context, &input.b);
    let ids = input.ids.as_ref().map(|ids| create_buffer_with_data::<B, u32>(&context, ids));
    run_gemv::<B, T>(
        &context,
        &a,
        MatmulB::full_precision(&weights),
        ids.as_ref().map(|indices| MatmulGather {
            indices,
            first_row: input.gather_first_row,
            row_count: (input.b.len() / input.k) as u32 - input.gather_first_row,
        }),
        input.m,
        input.n,
        input.k,
        input.soft_cap,
    )
}

fn test<T: DataTypeRepr + Float + Debug + Display>(
    m: usize,
    k: usize,
    n: usize,
    eps: f32,
) {
    let input = get_test_data::<T>(m, k, n);
    let expected = get_output::<T, Cpu>(&input);
    for_each_non_cpu_backend!(|B| {
        let output = get_output::<T, B>(&input);
        assert_eq_float(&expected, &output, eps, &format!("backend {}", std::any::type_name::<B>()));
    });
}

#[rstest]
#[test_attr(uzu_test)]
#[case::m1(1, 128, 64)]
#[case::batched(4, 128, 64)]
#[case::max_batch(8, 128, 64)]
#[case::batched_by_three(6, 128, 64)]
#[case::batched_unaligned_n(2, 128, 11)]
#[case::batched_split_k(8, 2048, 256)]
#[case::unaligned_k(1, 33, 64)]
#[case::max_batch_unaligned_k(8, 33, 64)]
#[case::max_batch_unaligned_n(8, 128, 11)]
#[case::unaligned_n(1, 128, 11)]
#[case::large(1, 4096, 2048)]
#[case::small_n(1, 128, 3)]
fn gemv_bf16(
    #[case] m: usize,
    #[case] k: usize,
    #[case] n: usize,
) {
    test::<bf16>(m, k, n, 0.1);
}

#[cfg(backend = "metal")]
#[rstest]
#[test_attr(uzu_test)]
#[case::w4_zero_point(4, QuantizationMethod::ScaleZeroPoint)]
#[case::w8_symmetric(8, QuantizationMethod::ScaleSymmetric)]
fn group_major_gemv_bf16(
    #[case] bits: u32,
    #[case] method: QuantizationMethod,
) {
    let context = block_on(<Metal as Backend>::Context::new()).expect("Metal context");
    let input = QuantInput::<bf16>::new(1, 256, 72, 32, bits, method, 0).with_group_output();
    let reference = run_quant_cpu::<bf16>(&input);

    let buffers = QuantBuffers::<Metal, bf16>::allocate(&context, &input);
    let actual = run_gemv::<Metal, bf16>(
        &context,
        &buffers.x,
        buffers.matmul_b(&input),
        None::<MatmulGather<&<Metal as Backend>::GlobalGpuBuffer>>,
        1,
        input.n as usize,
        input.k as usize,
        None,
    );

    assert_eq_float(&reference, &actual, 0.05, &format!("GroupOutput GEMV W{bits} {method:?}"));
}

#[rstest]
#[test_attr(uzu_test)]
#[case::m1(1, 128, 64)]
#[case::batched(4, 128, 64)]
#[case::max_batch(8, 128, 64)]
#[case::batched_by_three(6, 128, 64)]
#[case::batched_unaligned_n(2, 128, 11)]
#[case::batched_split_k(8, 2048, 256)]
#[case::unaligned_k(1, 33, 64)]
#[case::unaligned_n(1, 128, 11)]
#[case::large(1, 4096, 2048)]
fn gemv_f32(
    #[case] m: usize,
    #[case] k: usize,
    #[case] n: usize,
) {
    test::<f32>(m, k, n, 0.01);
}

fn assert_gather<T: DataTypeRepr + Float + Debug + Display>(
    dense: &[T],
    gather: &[T],
    ids: &[u32],
    m: usize,
    vocab: usize,
    ids_per_row: usize,
    first_row: usize,
    (rel_tol, abs_tol): (f64, f64),
    name: &str,
) {
    let mut expected = vec![T::from(UNWRITTEN).unwrap(); m * ids_per_row];
    for r in 0..m {
        for c in 0..ids_per_row {
            let row = (ids[r * ids_per_row + c] as usize).wrapping_sub(first_row);
            if row < vocab - first_row {
                expected[r * ids_per_row + c] = dense[r * vocab + row];
            }
        }
    }
    assert_parity(&format!("gather vs dense ({name})"), &expected, gather, rel_tol, abs_tol);
}

fn fp_gather_case<T: DataTypeRepr + Float + Debug + Display>(
    soft_cap: Option<f32>,
    first_row: usize,
    eps: f32,
) {
    let (m, k, vocab, ids_per_row) = (4usize, 128usize, 256usize, 8usize);
    let ids: Vec<u32> = (0..m * ids_per_row).map(|i| ((i * 37 + 11) % vocab) as u32).collect();
    let mut input = get_test_data::<T>(m, k, vocab);
    input.soft_cap = soft_cap;
    let dense = get_output::<T, Cpu>(&input);
    input.n = ids_per_row;
    input.ids = Some(ids.clone().into_boxed_slice());
    input.gather_first_row = first_row as u32;
    for_each_backend!(|B| {
        let gather = get_output::<T, B>(&input);
        let tolerance = (0.0, f64::from(eps));
        assert_gather(&dense, &gather, &ids, m, vocab, ids_per_row, first_row, tolerance, std::any::type_name::<B>());
        if soft_cap.is_none() && first_row == 0 {
            let bytes = bytemuck::cast_slice(input.b.as_ref());
            let header = serde_json::to_vec(&serde_json::json!({
                "parts.0.weights": {"dtype": T::data_type(), "shape": [vocab / 2, k], "data_offsets": [0, bytes.len() / 2]},
                "parts.1.weights": {"dtype": T::data_type(), "shape": [vocab / 2, k], "data_offsets": [bytes.len() / 2, bytes.len()]}
            })).unwrap();
            let path = std::env::temp_dir().join(format!("uzu-readout-{}.safetensors", std::process::id()));
            std::fs::write(&path, [(header.len() as u64).to_le_bytes().as_slice(), &header, bytes].concat()).unwrap();
            let context = block_on(<B as Backend>::Context::new()).unwrap();
            let loader = block_on(ParameterLoader::<B>::new(&path, &context)).unwrap();
            let part = OutputStackPart {
                rows: (vocab / 2) as u32,
                spec: AnyWeightMatrixSpec::FullPrecisionSpec(FullPrecisionSpec {
                    ty: Default::default(),
                    layout: Layout::OutputInput,
                }),
            };
            let spec = AnyWeightMatrixSpec::OutputStackSpec(OutputStackSpec {
                ty: Default::default(),
                parts: Box::new([part.clone(), part]),
                has_row_positions: false,
            });
            let (stack, _) = block_on(OutputStack::load(
                k as u32,
                vocab as u32,
                T::data_type(),
                T::data_type(),
                T::data_type(),
                spec,
                &loader.tree(),
                None,
                InputPreparationMode::InLinear,
                InputAccess::Preserve,
                OutputBasis::Original,
                &context,
            ))
            .unwrap();
            std::fs::remove_file(path).unwrap();
            let source = create_buffer_with_data::<B, T>(&context, &input.a);
            let indices = create_buffer_with_data::<B, u32>(&context, &ids);
            for count in [ids_per_row, vocab * 3 / 4, vocab] {
                let rows = if count == ids_per_row {
                    OutputRows::Gather {
                        indices: &indices,
                        count: count as u32,
                    }
                } else {
                    OutputRows::Prefix(count as u32)
                };
                let mut command = context.create_command_buffer(None, None).unwrap();
                let output =
                    stack.encode_input(MatmulA::full_precision(&source), m as u32, rows, &mut command).unwrap();
                block_on(command.end_encoding().submit().wait_until_completed()).unwrap();
                let actual = buffer_to_vec::<B, T>(&context, &buffer_readback::<B>(&context, &output));
                let selected = if count == ids_per_row {
                    ids.clone()
                } else {
                    (0..m).flat_map(|_| 0..count as u32).collect()
                };
                assert_gather(&dense, &actual, &selected, m, vocab, count, 0, (0.0, f64::from(eps)), "stacked readout");
                assert_eq!(buffer_to_vec::<B, T>(&context, &source).as_slice(), input.a.as_ref());
            }
        }
    });
}

fn quant_gather_case(
    input: QuantInput<bf16>,
    first_row: usize,
    eps: f32,
) {
    let (m, k, vocab, ids_per_row) = (input.m as usize, input.k as usize, input.n as usize, 8);
    let ids: Vec<u32> = (0..m * ids_per_row).map(|i| ((i * 37 + 11) % vocab) as u32).collect();
    let dense = run_quant_cpu(&input);
    for_each_backend!(|B| {
        // Vulkan quantizes activations to int8, so it gets the dense quantized matmul tests' tolerance.
        let tolerance = if <B as Backend>::NAME == "vulkan" {
            quant_tolerance(ActivationFormat::Bf16, &dense)
        } else {
            (0.0, f64::from(eps))
        };
        let context = block_on(<B as Backend>::Context::new()).expect("context");
        let buffers = QuantBuffers::<B, bf16>::allocate(&context, &input);
        let ids_alloc = create_buffer_with_data::<B, u32>(&context, &ids);
        let gather = run_gemv::<B, bf16>(
            &context,
            &buffers.x,
            buffers.matmul_b(&input),
            Some(MatmulGather {
                indices: &ids_alloc,
                first_row: first_row as u32,
                row_count: (vocab - first_row) as u32,
            }),
            m,
            ids_per_row,
            k,
            None,
        );
        assert_gather(&dense, &gather, &ids, m, vocab, ids_per_row, first_row, tolerance, std::any::type_name::<B>());
    });
}

#[uzu_test]
fn gemv_gather() {
    // Full-precision GEMV.
    for (soft_cap, first_row) in [(None, 0), (Some(15.0), 0), (None, 61)] {
        fp_gather_case::<bf16>(soft_cap, first_row, 0.1);
        fp_gather_case::<f32>(soft_cap, first_row, 0.01);
    }
    // Quantized (bf16, per bits/method) — inline, since it isn't type-generic.
    for (bits, method, signed_codes, first_row) in [
        (4, QuantizationMethod::ScaleBias, false, 0),
        (4, QuantizationMethod::ScaleZeroPoint, false, 13),
        (4, QuantizationMethod::ScaleZeroPoint, true, 13),
        (8, QuantizationMethod::ScaleSymmetric, false, 13),
    ] {
        let mut input = QuantInput::new(8, 128, 64, 32, bits, method, 0x5EED);
        if signed_codes {
            input = input.with_signed_weight_codes();
        }
        quant_gather_case(input, first_row, 0.05);
    }
    quant_gather_case(
        QuantInput::new(8, 96, 66, 32, 4, QuantizationMethod::ScaleZeroPoint, 0x5EED).with_group_output(),
        21,
        0.5,
    );
}
