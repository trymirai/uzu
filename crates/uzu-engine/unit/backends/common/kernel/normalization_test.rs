use std::fmt::{Debug, Display};

use futures::executor::block_on;
use half::bf16;
use num_traits::Float;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::{
        common::{
            Backend, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context, Kernels,
            gpu_types::hadamard_order::HADAMARD_TRANSFORM_BLOCK_SIZE,
            kernel::{
                ActivationFormat, ActivationQuantization, ActivationTransform, NormalizationKernel,
                matmul::Int8CodeLayout,
            },
        },
        cpu::Cpu,
    },
    data_type::{DataType, DataTypeRepr},
    tests::{
        assert::assert_eq_float,
        helpers::{buffer_to_vec, create_buffer, create_buffer_with_data, for_each_backend, for_each_non_cpu_backend},
    },
};

fn get_output<
    B: Backend,
    InputT: DataTypeRepr + Float,
    AffineT: DataTypeRepr + Float,
    OutputT: DataTypeRepr + Float,
>(
    input: &[InputT],
    scales: Option<&[AffineT]>,
    mixture_size: u32,
    batch_size: u32,
    element_count: u32,
    epsilon: f32,
    full_layer: bool,
    rht: Option<(&[i32], u32)>,
) -> Vec<OutputT> {
    let context = block_on(B::Context::new()).expect("Failed to create Context");
    let kernel = <<B as Backend>::Kernels as Kernels>::NormalizationKernel::new(
        &context,
        InputT::data_type(),
        AffineT::data_type(),
        OutputT::data_type(),
        DataType::F32,
        false,
        false,
        full_layer,
        false,
        false,
        false,
        false,
        false,
        rht.is_some(),
        rht.map_or(HADAMARD_TRANSFORM_BLOCK_SIZE, |(_, hadamard_size)| hadamard_size),
        false,
        scales.is_some(),
        false,
        false,
        0,
    )
    .expect("Failed to create NormalizationKernel");

    let input_buffer = create_buffer_with_data::<B, InputT>(&context, input);
    let scales_buffer = scales.map(|scales| create_buffer_with_data::<B, AffineT>(&context, scales));
    let hadamard_factors_buffer = rht.map(|(factors, _)| create_buffer_with_data::<B, i32>(&context, factors));
    let mut output_buffer = create_buffer_with_data::<B, OutputT>(&context, &vec![OutputT::zero(); input.len()]);

    let mut command_buffer = context.create_command_buffer(None, None).expect("Failed to create command buffer");
    kernel.encode(
        Some(&input_buffer),
        scales_buffer.as_ref(),
        None::<&B::GlobalGpuBuffer>,
        &mut output_buffer,
        None::<&mut B::GlobalGpuBuffer>,
        None::<&B::GlobalGpuBuffer>,
        None::<&B::GlobalGpuBuffer>,
        None::<&B::GlobalGpuBuffer>,
        None::<&mut B::GlobalGpuBuffer>,
        None::<&mut B::GlobalGpuBuffer>,
        None::<&mut B::GlobalGpuBuffer>,
        None::<&mut B::GlobalGpuBuffer>,
        hadamard_factors_buffer.as_ref(),
        batch_size,
        element_count,
        epsilon,
        0.0,
        mixture_size,
        &mut command_buffer,
    );
    block_on(command_buffer.end_encoding().submit().wait_until_completed()).expect("Failed to wait command buffer");

    buffer_to_vec::<B, OutputT>(&context, &output_buffer)
}

fn test_internal<
    InputT: DataTypeRepr + Float,
    AffineT: DataTypeRepr + Float,
    OutputT: DataTypeRepr + Float + Debug + Display,
>(
    has_scales: bool,
    full_layer: bool,
) {
    let batch_size = 2u32;
    let element_count = 64u32;
    let epsilon = 1e-6f32;

    let input: Vec<InputT> =
        (0..(batch_size * element_count)).map(|index| InputT::from(0.5f32 + (index as f32) * 0.01).unwrap()).collect();
    let scales: Vec<AffineT> =
        (0..element_count).map(|index| AffineT::from(1.0f32 + (index as f32) * 0.001).unwrap()).collect();
    let scales = has_scales.then_some(scales);

    let expected = get_output::<Cpu, InputT, AffineT, OutputT>(
        &input,
        scales.as_deref(),
        1,
        batch_size,
        element_count,
        epsilon,
        full_layer,
        None,
    );

    let eps = if matches!(InputT::data_type(), DataType::F16 | DataType::BF16)
        || matches!(AffineT::data_type(), DataType::F16 | DataType::BF16)
        || matches!(OutputT::data_type(), DataType::F16 | DataType::BF16)
    {
        1e-2
    } else {
        1e-5
    };

    for_each_non_cpu_backend!(|B| {
        let actual = get_output::<B, InputT, AffineT, OutputT>(
            &input,
            scales.as_deref(),
            1,
            batch_size,
            element_count,
            epsilon,
            full_layer,
            None,
        );
        let message = format!(
            "Normalization kernel test failed with backend={}, has_scales={}, full_layer={}",
            std::any::type_name::<B>(),
            has_scales,
            full_layer,
        );
        assert_eq_float::<OutputT>(&expected, &actual, eps, &message);
    });
}

fn test_normalization<
    InputT: DataTypeRepr + Float,
    AffineT: DataTypeRepr + Float,
    OutputT: DataTypeRepr + Float + Debug + Display,
>() {
    for has_scales in [true, false] {
        for full_layer in [true, false] {
            test_internal::<InputT, AffineT, OutputT>(has_scales, full_layer);
        }
    }
}

// The fused transform has to match plain normalization followed by the standalone input RHT
fn test_hadamard_block<T: DataTypeRepr + Float + Debug + Display>(
    element_count: u32,
    hadamard_size: u32,
) {
    let batch_size = 2u32;
    let epsilon = 1e-6f32;

    let input: Vec<T> =
        (0..(batch_size * element_count)).map(|index| T::from(0.5f32 + (index as f32) * 0.01).unwrap()).collect();
    let scales: Vec<T> = (0..element_count).map(|index| T::from(1.0f32 + (index as f32) * 0.001).unwrap()).collect();
    let hadamard_factors: Vec<i32> = (0..element_count)
        .map(|index| {
            if index % 3 == 0 {
                -1
            } else {
                1
            }
        })
        .collect();

    let plain = get_output::<Cpu, T, T, T>(&input, Some(&scales), 1, batch_size, element_count, epsilon, true, None);

    let context = block_on(<Cpu as Backend>::Context::new()).expect("Failed to create Context");
    let input_rht = ActivationTransform::<Cpu>::input_rht(context.as_ref(), T::data_type(), hadamard_size, false)
        .expect("Failed to create ActivationTransform");
    let plain_buffer = create_buffer_with_data::<Cpu, T>(&context, &plain);
    let hadamard_factors_buffer = create_buffer_with_data::<Cpu, i32>(&context, &hadamard_factors);
    let mut expected_buffer = create_buffer::<Cpu, T>(&context, plain.len());
    let mut command_buffer = context.create_command_buffer(None, None).expect("Failed to create command buffer");
    input_rht.encode_fp(
        &plain_buffer,
        &mut expected_buffer,
        Some(&hadamard_factors_buffer),
        batch_size,
        element_count,
        &mut command_buffer,
    );
    block_on(command_buffer.end_encoding().submit().wait_until_completed()).expect("Failed to wait command buffer");
    let expected = buffer_to_vec::<Cpu, T>(&context, &expected_buffer);

    let eps = if matches!(T::data_type(), DataType::F16 | DataType::BF16) {
        1e-2
    } else {
        1e-5
    };
    let eps = eps * expected.iter().map(|value| value.to_f32().unwrap().abs()).fold(1.0, f32::max);

    for_each_backend!(|B| {
        let actual = get_output::<B, T, T, T>(
            &input,
            Some(&scales),
            1,
            batch_size,
            element_count,
            epsilon,
            true,
            Some((&hadamard_factors, hadamard_size)),
        );
        let message = format!("Normalization hadamard kernel test failed with backend={}", std::any::type_name::<B>());
        assert_eq_float::<T>(&expected, &actual, eps, &message);
    });
}

fn test_hadamard<T: DataTypeRepr + Float + Debug + Display>() {
    for (element_count, hadamard_size) in [(128, HADAMARD_TRANSFORM_BLOCK_SIZE), (4480, 128)] {
        test_hadamard_block::<T>(element_count, hadamard_size);
    }
}

// Row `i` has to use the scales of mixture member `i % mixture_size`
fn test_mixture<T: DataTypeRepr + Float + Debug + Display>() {
    let mixture_size = 3u32;
    let batch_size = 2 * mixture_size;
    let element_count = 64u32;
    let epsilon = 1e-6f32;

    let input: Vec<T> = (0..(batch_size * element_count))
        .map(|index| T::from(((index * 37) % 101) as f32 * 0.02 - 1.0).unwrap())
        .collect();
    let scales: Vec<T> = (0..(mixture_size * element_count))
        .map(|index| T::from(0.5f32 + ((index * 13) % 29) as f32 * 0.05).unwrap())
        .collect();

    let element_count_usize = element_count as usize;
    let expected: Vec<T> = (0..batch_size as usize)
        .flat_map(|row| {
            let member = row % mixture_size as usize;
            let row_input = &input[row * element_count_usize..(row + 1) * element_count_usize];
            let row_scales = &scales[member * element_count_usize..(member + 1) * element_count_usize];
            get_output::<Cpu, T, T, T>(row_input, Some(row_scales), 1, 1, element_count, epsilon, true, None)
        })
        .collect();

    let eps = if matches!(T::data_type(), DataType::F16 | DataType::BF16) {
        1e-2
    } else {
        1e-5
    };

    for_each_backend!(|B| {
        let actual = get_output::<B, T, T, T>(
            &input,
            Some(&scales),
            mixture_size,
            batch_size,
            element_count,
            epsilon,
            true,
            None,
        );
        let message = format!("Normalization mixture kernel test failed with backend={}", std::any::type_name::<B>());
        assert_eq_float::<T>(&expected, &actual, eps, &message);
    });
}

#[uzu_test]
fn test_normalization_mixture_f32() {
    test_mixture::<f32>();
}

#[uzu_test]
fn test_normalization_mixture_bf16() {
    test_mixture::<bf16>();
}

#[uzu_test]
fn test_normalization_hadamard_f32() {
    test_hadamard::<f32>();
}

#[uzu_test]
fn test_normalization_hadamard_bf16() {
    test_hadamard::<bf16>();
}

#[uzu_test]
fn test_normalization_f32_f32_f32() {
    test_normalization::<f32, f32, f32>();
}

#[uzu_test]
fn test_normalization_bf16_bf16_bf16() {
    test_normalization::<bf16, bf16, bf16>();
}

// A pending gated update added into the streams in place, then normalized. With `injection_weights` the update is
// gated by the previous norm's partial injection dots (`logits`), and the kernel also writes the next partial dots.
// With `signs`, it also writes the down projection's prepared input, returned beside the ActivationTransform
// quantization of the same output.
fn gated_add_outputs<B: Backend>(
    streams: &[bf16],
    update: &[bf16],
    logits: &[f32],
    scales: &[bf16],
    injection_weights: Option<&[bf16]>,
    signs: Option<&[i32]>,
) -> (Vec<bf16>, Vec<bf16>, Vec<f32>, Option<[(Vec<i8>, Vec<f32>, Vec<i32>); 2]>) {
    let context = block_on(B::Context::new()).expect("Failed to create Context");
    let stream_count = 4;
    let model_dim = (scales.len() / stream_count) as u32;
    let row_count = (streams.len() as u32) / model_dim;
    let dots = injection_weights.is_some();
    let prepare = signs.is_some();
    let kernel = <<B as Backend>::Kernels as Kernels>::NormalizationKernel::new(
        &context,
        DataType::BF16,
        DataType::BF16,
        DataType::BF16,
        DataType::F32,
        false,
        false,
        true,
        true,
        true,
        true,
        dots,
        dots,
        prepare,
        HADAMARD_TRANSFORM_BLOCK_SIZE,
        false,
        true,
        prepare,
        false,
        64,
    )
    .expect("Failed to create NormalizationKernel");

    let mut streams_buffer = create_buffer_with_data::<B, bf16>(&context, streams);
    let update_buffer = create_buffer_with_data::<B, bf16>(&context, update);
    let logits_buffer = match dots {
        true => create_buffer_with_data::<B, f32>(&context, logits),
        false => create_buffer_with_data::<B, bf16>(
            &context,
            &logits.iter().copied().map(bf16::from_f32).collect::<Vec<_>>(),
        ),
    };
    let scales_buffer = create_buffer_with_data::<B, bf16>(&context, scales);
    let weights_buffer = injection_weights.map(|weights| create_buffer_with_data::<B, bf16>(&context, weights));
    let mut output_buffer = create_buffer::<B, bf16>(&context, streams.len());
    let mut dots_buffer = create_buffer_with_data::<B, f32>(&context, &vec![0.0; logits.len()]);
    let signs_buffer = signs.map(|signs| create_buffer_with_data::<B, i32>(&context, signs));
    let int8_buffers = || {
        (
            create_buffer::<B, i8>(&context, streams.len()),
            create_buffer::<B, f32>(&context, streams.len() / 128),
            create_buffer::<B, i32>(&context, streams.len() / 64),
        )
    };
    let mut prepared = signs.map(|_| int8_buffers());
    let (codes, prepared_scales, group_sums) = match prepared.as_mut() {
        Some((codes, scales, sums)) => (Some(codes), Some(scales), Some(sums)),
        None => (None, None, None),
    };

    let mut command_buffer = context.create_command_buffer(None, None).expect("Failed to create command buffer");
    kernel.encode(
        Some(&update_buffer),
        Some(&scales_buffer),
        None::<&B::GlobalGpuBuffer>,
        &mut output_buffer,
        Some(&mut streams_buffer),
        (!dots).then_some(&logits_buffer),
        dots.then_some(&logits_buffer),
        weights_buffer.as_ref(),
        dots.then_some(&mut dots_buffer),
        codes,
        prepared_scales,
        group_sums,
        signs_buffer.as_ref(),
        row_count,
        model_dim,
        1e-6,
        1.0,
        stream_count as u32,
        &mut command_buffer,
    );
    let reference = signs_buffer.as_ref().map(|signs_buffer| {
        let int8 = ActivationFormat::Int8(
            ActivationQuantization::new(128, 64, true, Int8CodeLayout::Sequential).expect("activation quantization"),
        );
        let (mut codes, mut scales, mut sums) = int8_buffers();
        ActivationTransform::<B>::quantize(&context, DataType::BF16, HADAMARD_TRANSFORM_BLOCK_SIZE, int8)
            .expect("Failed to create ActivationTransform")
            .encode_quantize(
                &output_buffer,
                &mut codes,
                &mut scales,
                Some(&mut sums),
                Some(signs_buffer),
                row_count / stream_count as u32,
                model_dim * stream_count as u32,
                &mut command_buffer,
            );
        (codes, scales, sums)
    });
    block_on(command_buffer.end_encoding().submit().wait_until_completed()).expect("Failed to wait command buffer");

    let read = |(codes, scales, sums): &(B::GlobalGpuBuffer, B::GlobalGpuBuffer, B::GlobalGpuBuffer)| {
        (
            buffer_to_vec::<B, i8>(&context, codes),
            buffer_to_vec::<B, f32>(&context, scales),
            buffer_to_vec::<B, i32>(&context, sums),
        )
    };
    (
        buffer_to_vec::<B, bf16>(&context, &output_buffer),
        buffer_to_vec::<B, bf16>(&context, &streams_buffer),
        buffer_to_vec::<B, f32>(&context, &dots_buffer),
        prepared.as_ref().zip(reference.as_ref()).map(|(prepared, reference)| [read(prepared), read(reference)]),
    )
}

#[uzu_test]
fn test_normalization_gated_add_bf16() {
    let (stream_count, model_dim, rows) = (4, 2048, 3);
    let streams: Vec<bf16> =
        (0..rows * stream_count * model_dim).map(|i| bf16::from_f32(((i * 37) % 101) as f32 * 0.03 - 1.5)).collect();
    let update: Vec<bf16> =
        (0..rows * model_dim).map(|i| bf16::from_f32(((i * 53) % 97) as f32 * 0.02 - 1.0)).collect();
    let logits: Vec<f32> = (0..rows * stream_count).map(|i| i as f32 * 0.7 - 4.0).collect();
    // Per row: each stream's float4 of partial dots for each of its 16 simdgroups.
    let partial_dots: Vec<f32> =
        (0..rows * stream_count * 16 * 4).map(|i| ((i * 29) % 61) as f32 * 0.01 - 0.3).collect();
    let scales: Vec<bf16> =
        (0..stream_count * model_dim).map(|i| bf16::from_f32(((i * 13) % 29) as f32 * 0.05 - 0.5)).collect();
    let injection_weights: Vec<bf16> = (0..stream_count * stream_count * model_dim)
        .map(|i| bf16::from_f32(((i * 7) % 31) as f32 * 0.002 - 0.03))
        .collect();
    // The down projection's input signs over the 4 * model_dim prepared row.
    let signs: Vec<i32> = (0..stream_count * model_dim).map(|i| 1 - 2 * ((i * 7) % 5 / 3) as i32).collect();

    for (logits, weights) in [(&logits, None), (&partial_dots, Some(&injection_weights[..]))] {
        let expected = gated_add_outputs::<Cpu>(&streams, &update, logits, &scales, weights, None);
        for_each_non_cpu_backend!(|B| {
            let actual =
                gated_add_outputs::<B>(&streams, &update, logits, &scales, weights, weights.map(|_| &signs[..]));
            let backend = std::any::type_name::<B>();
            assert_eq_float::<bf16>(&expected.1, &actual.1, 5e-2, &format!("gated add streams vs CPU on {backend}"));
            assert_eq_float::<bf16>(&expected.0, &actual.0, 5e-2, &format!("gated add output vs CPU on {backend}"));
            assert_eq_float::<f32>(&expected.2, &actual.2, 1e-3, &format!("injection dots vs CPU on {backend}"));
            if let Some([prepared, reference]) = actual.3 {
                assert_eq!(prepared, reference, "prepared input vs ActivationTransform on {backend}");
            }
        });
    }
}
