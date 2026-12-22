use std::{array::from_fn, fmt::Debug};

use futures::executor::block_on;
use half::bf16;
use num_traits::Float;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::{
        common::{
            Backend, BufferMut, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context,
            gpu_types::hadamard_order::HADAMARD_TRANSFORM_BLOCK_SIZE as BLOCK_SIZE,
            kernel::{ActivationTransform, activation_transform::LARGE_HADAMARD_BLOCK_SIZES},
        },
        cpu::Cpu,
    },
    data_type::DataTypeRepr,
    tests::helpers::{
        buffer_to_vec, create_buffer, create_buffer_with_data, create_context, create_sign_buffer, for_each_backend,
        submit_command_buffer,
    },
};

#[derive(Clone, Copy, Debug)]
enum TransformOrder {
    Input(u32),
    Output(u32),
}

fn run<T: DataTypeRepr + Float + Debug, B: Backend>(
    data: &[T],
    factors: &[i32],
    channel_count: usize,
    order: TransformOrder,
    in_place: bool,
) -> Vec<T> {
    let context = block_on(B::Context::new()).expect("context");
    let kernel = match order {
        TransformOrder::Input(hadamard_size) => {
            ActivationTransform::<B>::input_rht(context.as_ref(), T::data_type(), hadamard_size, in_place)
        },
        TransformOrder::Output(hadamard_size) => {
            ActivationTransform::<B>::output_rht(context.as_ref(), T::data_type(), None, hadamard_size, in_place)
        },
    }
    .expect("activation transform");

    let mut input = create_buffer_with_data::<B, T>(context.as_ref(), data);
    let mut output = create_buffer::<B, T>(context.as_ref(), data.len());
    let hadamard_size = match order {
        TransformOrder::Input(size) | TransformOrder::Output(size) => size,
    };
    let factors = (hadamard_size != 0).then(|| create_sign_buffer::<B>(context.as_ref(), factors));
    let batch_count = (data.len() / channel_count) as u32;
    let mut command_buffer = context.create_command_buffer(None, None).expect("command buffer");
    if in_place {
        kernel.encode_fp_in_place(
            &mut input,
            factors.as_ref(),
            None,
            batch_count,
            channel_count as u32,
            &mut command_buffer,
        );
    } else {
        kernel.encode_fp(&input, &mut output, factors.as_ref(), batch_count, channel_count as u32, &mut command_buffer);
    }
    block_on(command_buffer.end_encoding().submit().wait_until_completed()).unwrap();
    if !in_place {
        assert_eq!(buffer_to_vec::<B, T>(&context, &input), data);
    }
    buffer_to_vec(
        &*context,
        if in_place {
            &input
        } else {
            &output
        },
    )
}

fn check<T: DataTypeRepr + Float + Debug>(tolerance: f64) {
    for (order, in_place) in [
        (TransformOrder::Input(0), false),
        (TransformOrder::Input(0), true),
        (TransformOrder::Output(0), false),
        (TransformOrder::Output(0), true),
        (TransformOrder::Input(BLOCK_SIZE), false),
        (TransformOrder::Input(BLOCK_SIZE), true),
        (TransformOrder::Input(64), true),
        (TransformOrder::Input(128), true),
        (TransformOrder::Output(BLOCK_SIZE), false),
        (TransformOrder::Output(BLOCK_SIZE), true),
        (TransformOrder::Output(64), true),
        (TransformOrder::Output(128), true),
    ] {
        for (batch_count, channel_count) in [(1, 128), (4, 256), (2, 2048)] {
            let data_f64: Vec<f64> =
                (0..batch_count * channel_count).map(|index| ((index as f64) * 0.1).sin() * 2.0).collect();
            let factors: Vec<i32> = (0..channel_count)
                .map(|index| {
                    if index % 3 == 0 {
                        -1
                    } else {
                        1
                    }
                })
                .collect();
            let data: Vec<T> = data_f64.iter().map(|&value| T::from(value).unwrap()).collect();
            let expected = match order {
                TransformOrder::Input(0) | TransformOrder::Output(0) => data.clone(),
                _ => run::<T, Cpu>(&data, &factors, channel_count, order, in_place),
            };

            for_each_backend!(|B| {
                let actual = run::<T, B>(&data, &factors, channel_count, order, in_place);
                if matches!(order, TransformOrder::Input(0) | TransformOrder::Output(0)) {
                    assert_eq!(actual, expected, "identity transform must preserve input");
                }
                for (index, (actual_value, expected_value)) in actual.iter().zip(&expected).enumerate() {
                    let actual_value = actual_value.to_f64().unwrap();
                    let expected_value = expected_value.to_f64().unwrap();
                    let error = (actual_value - expected_value).abs();
                    assert!(
                        error <= (expected_value.abs() * tolerance).max(tolerance),
                        "{order:?} (in_place={in_place}) mismatch at {index} for batch={batch_count}, \
                         channels={channel_count}: actual={actual_value}, expected={expected_value}, error={error}"
                    );
                }
            });
        }
    }
}

#[uzu_test]
fn large_input_rht_matches_a_direct_transform() {
    for block in LARGE_HADAMARD_BLOCK_SIZES {
        let (rows, channels) = (2, 3 * block as usize);
        let data: Vec<bf16> =
            (0..rows * channels).map(|index| bf16::from_f32((index as f32 * 0.7).sin() * 2.0)).collect();
        let factors: Vec<i32> = (0..channels).map(|index| [1, 1, -1][index % 3]).collect();
        let expected: Vec<f32> = data
            .chunks_exact(block as usize)
            .enumerate()
            .flat_map(|(index, row)| {
                let first = index * block as usize % channels;
                let mut row: Vec<f32> =
                    row.iter().enumerate().map(|(i, value)| value.to_f32() * factors[first + i] as f32).collect();
                let mut stride = 1;
                while stride < row.len() {
                    for start in (0..row.len()).filter(|start| start & stride == 0) {
                        let (a, b) = (row[start], row[start + stride]);
                        (row[start], row[start + stride]) = (a + b, a - b);
                    }
                    stride *= 2;
                }
                row.into_iter().map(move |value| value / (block as f32).sqrt())
            })
            .collect();
        for_each_backend!(|B| {
            for in_place in [false, true] {
                let actual = run::<bf16, B>(&data, &factors, channels, TransformOrder::Input(block), in_place);
                for (index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
                    let error = (actual.to_f32() - expected).abs();
                    assert!(
                        error <= 0.02 + expected.abs() * 0.005,
                        "block {block}, in_place {in_place}, {index}: {actual} is not {expected}"
                    );
                }
            }
        });
    }
}

#[uzu_test]
fn input_and_output_rht_f32() {
    check::<f32>(1e-4);
}

#[uzu_test]
fn input_and_output_rht_bf16() {
    check::<bf16>(0.1);
}

#[uzu_test]
fn output_rht_rotates_only_the_selected_columns() {
    let mut data = [[bf16::ZERO; 320]; 3];
    let mut expected = data;
    let signs: [i32; 128] = from_fn(|i| {
        if i % 3 == 0 {
            -1
        } else {
            1
        }
    });
    for (token, (row, target)) in data.iter_mut().zip(&mut expected).enumerate() {
        let x = (1 << token) as f32;
        row[0] = bf16::from_f32(x);
        row[192] = row[0];
        row[128..192].fill(bf16::ONE);
        target[128..192].fill(bf16::ONE);
        for i in 0..128 {
            target[i] = bf16::from_f32(x * signs[i] as f32 / 128f32.sqrt());
            target[192 + i] = -target[i];
        }
    }
    for_each_backend!(|B| {
        let context = create_context::<B>();
        let kernel = ActivationTransform::<B>::output_rht(&context, bf16::data_type(), None, 128, true).unwrap();
        let mut output = create_buffer_with_data::<B, _>(&context, data.as_flattened());
        let words = [0x49249249u32, 0x92492492, 0x24924924, 0x49249249];
        let factors = [words, words.map(|w| !w)].map(|w| create_buffer_with_data::<B, _>(&context, &w));
        let mut cb = context.create_command_buffer(None, None).unwrap();
        for (start, factor) in [0, 192].into_iter().zip(&factors) {
            kernel.encode_fp_strided(
                (&mut output).subrange_mut(start * size_of::<bf16>()..),
                Some(factor),
                None,
                3,
                128,
                320,
                &mut cb,
            );
        }
        submit_command_buffer(cb);
        let actual = buffer_to_vec::<B, bf16>(&context, &output);
        for (i, (value, target)) in actual.iter().zip(expected.as_flattened()).enumerate() {
            assert_eq!(value, target, "token {}, column {}", i / 320, i % 320);
        }
    });
}

#[uzu_test]
fn output_rht_fused_bias_matches_separate_mixed_dtype() {
    for_each_backend!(|B| {
        let context = block_on(<B as Backend>::Context::new()).expect("context");
        let channels = 2 * BLOCK_SIZE as usize;
        let data: Vec<bf16> = (0..2 * channels).map(|i| bf16::from_f32((i as f32 * 0.17).sin() * 2.0)).collect();
        let bias_data: Vec<f32> = (0..channels).map(|i| (i as f32 * 0.31).cos() * 0.03).collect();
        let factors_data: Vec<i32> = (0..channels)
            .map(|i| {
                if i % 3 == 0 {
                    -1
                } else {
                    1
                }
            })
            .collect();
        let expected: Vec<_> = run::<bf16, B>(&data, &factors_data, channels, TransformOrder::Output(BLOCK_SIZE), true)
            .into_iter()
            .enumerate()
            .map(|(i, value)| bf16::from_f32(value.to_f32() + bias_data[i % channels]))
            .collect();
        let mut fused = create_buffer_with_data::<B, bf16>(context.as_ref(), &data);
        let bias = create_buffer_with_data::<B, f32>(context.as_ref(), &bias_data);
        let factors = create_sign_buffer::<B>(context.as_ref(), &factors_data);

        let mut command_buffer = context.create_command_buffer(None, None).expect("command buffer");
        ActivationTransform::<B>::output_rht(
            context.as_ref(),
            bf16::data_type(),
            Some(f32::data_type()),
            BLOCK_SIZE,
            true,
        )
        .expect("fused transform")
        .encode_fp_in_place(&mut fused, Some(&factors), Some(&bias), 2, channels as u32, &mut command_buffer);
        block_on(command_buffer.end_encoding().submit().wait_until_completed()).unwrap();
        assert_eq!(buffer_to_vec::<B, bf16>(&context, &fused), expected);
    });
}

mod quantize {

    use futures::executor::block_on;
    use rand::{RngExt, SeedableRng, rngs::SmallRng};
    use uzu_engine_macros::uzu_test;

    use crate::{
        backends::{
            common::{
                Backend, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context,
                gpu_types::hadamard_order::HADAMARD_TRANSFORM_BLOCK_SIZE as BLOCK_SIZE,
                kernel::{
                    ActivationFormat, ActivationQuantization, ActivationTransform,
                    matmul::{Int8CodeLayout, MatmulA},
                },
            },
            cpu::Cpu,
        },
        data_type::DataType,
        tests::helpers::{buffer_to_vec, create_buffer, create_buffer_with_data, create_sign_buffer, for_each_backend},
    };

    fn run<B: Backend>(
        hadamard_size: u32,
        input_data: &[f32],
        factors_data: &[i32],
        rows: u32,
        columns: u32,
        scale_group_size: u32,
        emit_group_sums: bool,
        sum_group_size: Option<u32>,
        code_layout: Int8CodeLayout,
    ) -> (Vec<i8>, Vec<f32>, Option<Vec<i32>>) {
        let context = block_on(B::Context::new()).expect("context");
        let input = create_buffer_with_data::<B, f32>(context.as_ref(), input_data);
        let factors = (hadamard_size != 0).then(|| create_sign_buffer::<B>(context.as_ref(), factors_data));
        let kernel = ActivationTransform::<B>::quantize(
            context.as_ref(),
            DataType::F32,
            hadamard_size,
            ActivationFormat::Int8(
                ActivationQuantization::new(
                    scale_group_size,
                    sum_group_size.unwrap_or(scale_group_size),
                    emit_group_sums,
                    code_layout,
                )
                .expect("supported activation quantization"),
            ),
        )
        .expect("quantize transform");
        let mut command_buffer = context.as_ref().create_command_buffer(None, None).expect("command buffer");
        let prepared = kernel
            .prepare_quantized(&input, factors.as_ref(), rows, columns, &mut command_buffer)
            .expect("prepare quantized activations");
        let MatmulA::Int8Symmetric {
            values: prepared_values,
            scales: prepared_scales,
            group_sums: prepared_sums,
            ..
        } = prepared
        else {
            panic!("expected Int8 activations")
        };
        let mut values = create_buffer::<B, i8>(&context, (rows * columns) as usize);
        let mut scales = create_buffer::<B, f32>(&context, (rows * columns / scale_group_size) as usize);
        let mut group_sums = sum_group_size
            .filter(|_| emit_group_sums)
            .map(|size| create_buffer::<B, i32>(&context, (rows * columns / size) as usize));
        command_buffer.encode_copy(&prepared_values, &mut values);
        command_buffer.encode_copy(&prepared_scales, &mut scales);
        if let (Some(source), Some(target)) = (prepared_sums.as_ref(), group_sums.as_mut()) {
            command_buffer.encode_copy(source, target);
        }
        block_on(command_buffer.end_encoding().submit().wait_until_completed()).unwrap();

        (
            buffer_to_vec(&*context, &values),
            buffer_to_vec(&*context, &scales),
            group_sums.as_ref().map(|buffer| buffer_to_vec(&*context, buffer)),
        )
    }

    fn check_quantize(
        scale_group_size: u32,
        emit_group_sums: bool,
        sum_group_size: Option<u32>,
        code_layout: Int8CodeLayout,
    ) {
        for hadamard_size in [0, BLOCK_SIZE, 128] {
            check_block(hadamard_size, scale_group_size, emit_group_sums, sum_group_size, code_layout);
        }
    }

    fn check_block(
        hadamard_size: u32,
        scale_group_size: u32,
        emit_group_sums: bool,
        sum_group_size: Option<u32>,
        code_layout: Int8CodeLayout,
    ) {
        let rows = 3;
        let columns = 256;
        let mut rng = SmallRng::seed_from_u64(0x5EED_0001);
        let mut input_data: Vec<f32> = (0..rows * columns).map(|_| rng.random_range(-1.0f32..1.0f32)).collect();
        input_data[columns as usize..2 * columns as usize].fill(0.0);
        let factors_data: Vec<i32> = (0..columns)
            .map(|i| {
                if i % 3 == 0 {
                    -1
                } else {
                    1
                }
            })
            .collect();
        let (expected_values, expected_scales, expected_group_sums) = if hadamard_size == 0 {
            let scales: Vec<f32> = input_data
                .chunks_exact(scale_group_size as usize)
                .map(|group| {
                    let maximum = group.iter().map(|value| value.abs()).fold(0.0f32, f32::max);
                    if maximum == 0.0 {
                        1.0
                    } else {
                        maximum / 127.0
                    }
                })
                .collect();
            let codes: Vec<i8> = input_data
                .iter()
                .enumerate()
                .map(|(index, value)| {
                    (value / scales[index / scale_group_size as usize]).round().clamp(-127.0, 127.0) as i8
                })
                .collect();
            let sums = emit_group_sums.then(|| {
                codes
                    .chunks_exact(sum_group_size.expect("sum group") as usize)
                    .map(|group| group.iter().copied().map(i32::from).sum())
                    .collect::<Vec<i32>>()
            });
            let mut values = codes.clone();
            if code_layout == Int8CodeLayout::GroupedByNibble {
                for (index, &code) in codes.iter().enumerate() {
                    values[index / 8 * 8 + [0, 4, 1, 5, 2, 6, 3, 7][index % 8]] = code;
                }
            }
            (values, scales, sums)
        } else {
            run::<Cpu>(
                hadamard_size,
                &input_data,
                &factors_data,
                rows,
                columns,
                scale_group_size,
                emit_group_sums,
                sum_group_size,
                code_layout,
            )
        };

        for_each_backend!(|B| {
            let (actual_values, actual_scales, actual_group_sums) = run::<B>(
                hadamard_size,
                &input_data,
                &factors_data,
                rows,
                columns,
                scale_group_size,
                emit_group_sums,
                sum_group_size,
                code_layout,
            );

            for (index, (&actual, &expected)) in actual_scales.iter().zip(&expected_scales).enumerate() {
                let relative_error = (actual - expected).abs() / expected.abs().max(1e-6);
                assert!(relative_error < 1e-3, "scale {index}: {actual} != {expected}");
            }
            for (index, (&actual, &expected)) in actual_values.iter().zip(&expected_values).enumerate() {
                assert!((i32::from(actual) - i32::from(expected)).abs() <= 1, "code {index}: {actual} != {expected}");
            }

            match actual_group_sums {
                Some(actual_group_sums) => {
                    for (group_index, (&actual, &expected)) in
                        actual_group_sums.iter().zip(expected_group_sums.as_ref().expect("CPU group sums")).enumerate()
                    {
                        let sum_group_size = sum_group_size.expect("correction group");
                        let start = group_index * sum_group_size as usize;
                        let sum_from_actual_codes: i32 =
                            actual_values[start..start + sum_group_size as usize].iter().copied().map(i32::from).sum();
                        assert_eq!(actual, sum_from_actual_codes, "group sum {group_index}");
                        assert!(
                            (actual - expected).abs() <= sum_group_size as i32,
                            "group sum {group_index}: {actual} != {expected}"
                        );
                    }
                },
                None => assert!(!emit_group_sums),
            }
        });
    }

    #[uzu_test]
    fn quantize_with_group_sums_matches_cpu() {
        for group_size in [BLOCK_SIZE, 128] {
            check_quantize(128, true, Some(group_size), Int8CodeLayout::Sequential);
        }
    }

    #[uzu_test]
    fn quantize_without_group_sums_matches_cpu() {
        check_quantize(128, false, None, Int8CodeLayout::Sequential);
    }

    #[uzu_test]
    fn quantize_compact_scale_g128_sum_g64_matches_cpu() {
        check_quantize(128, true, Some(64), Int8CodeLayout::Sequential);
    }

    #[uzu_test]
    fn quantize_nibble_grouped_matches_cpu() {
        for group_size in [None, Some(BLOCK_SIZE), Some(64), Some(128)] {
            check_quantize(128, group_size.is_some(), group_size, Int8CodeLayout::GroupedByNibble);
        }
    }
}
