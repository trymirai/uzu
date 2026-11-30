use half::bf16;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::common::{
        Backend, BufferMut, BufferRef, Context, Kernels,
        kernel::{
            AttentionKeyValueConvAdvanceKernel, AttentionKeyValueConvKernel, AttentionQueryLogScalingKernel,
            AttentionRelativeLogitsKernel,
        },
    },
    data_type::DataType,
    tests::{
        assert::assert_parity,
        helpers::{
            buffer_to_vec, create_buffer, create_buffer_with_data, create_context, for_each_backend,
            submit_command_buffer,
        },
    },
};

/// Deterministic values that are exact in bf16.
fn values(
    count: usize,
    seed: usize,
) -> Vec<f32> {
    (0..count).map(|i| ((i * 37 + seed * 11) % 29) as f32 / 8.0 - 1.75).collect()
}

fn to_bf16(values: &[f32]) -> Vec<bf16> {
    values.iter().copied().map(bf16::from_f32).collect()
}

fn log_scale(
    position: u32,
    alpha: f32,
    position_floor: u32,
) -> f64 {
    1.0 + f64::from(alpha) * ((f64::from(position) + 1.0) / f64::from(position_floor)).max(1.0).ln()
}

const CHANNELS: usize = 8;
const KERNEL_SIZE: usize = 4;
const GROUP_SIZE: usize = 4;
const HISTORY: usize = KERNEL_SIZE - 1;

struct ConvCase {
    suffix: usize,
    has_taps: bool,
    has_state: bool,
}

fn conv_expected(
    case: &ConvCase,
    input: &[f32],
    input_row_stride: usize,
    taps: &[f32],
    taps_row_stride: usize,
    weights: &[f32],
    biases: &[f32],
    tail: &[f32],
) -> Vec<f32> {
    let context: Vec<f32> = (0..HISTORY + case.suffix)
        .flat_map(|row| {
            (0..CHANNELS).map(move |channel| match row.checked_sub(HISTORY) {
                Some(token) => input[token * input_row_stride + channel],
                None if case.has_state => tail[row * CHANNELS + channel],
                None => 0.0,
            })
        })
        .collect();
    let mut output = Vec::new();
    for token in 0..case.suffix {
        for channel in 0..CHANNELS {
            let mut sum = f64::from(biases[channel]);
            for tap in 0..KERNEL_SIZE {
                let mut weight = f64::from(weights[channel * KERNEL_SIZE + tap]);
                if case.has_taps {
                    weight += f64::from(taps[token * taps_row_stride + channel / GROUP_SIZE * KERNEL_SIZE + tap]);
                }
                sum += f64::from(context[(token + tap) * CHANNELS + channel]) * weight;
            }
            output.push(sum as f32);
        }
    }
    output
}

fn run_conv<B: Backend>(case: &ConvCase) {
    let context = create_context::<B>();
    let input_row_stride = CHANNELS + 5;
    let taps_row_stride = CHANNELS / GROUP_SIZE * KERNEL_SIZE + 3;
    let output_row_stride = 2 * CHANNELS;
    let input = to_bf16(&values(case.suffix * input_row_stride, 1));
    let input_f32: Vec<f32> = input.iter().map(|value| value.to_f32()).collect();
    let taps = to_bf16(&values(case.suffix * taps_row_stride, 2));
    let taps_f32: Vec<f32> = taps.iter().map(|value| value.to_f32()).collect();
    let weights = values(CHANNELS * KERNEL_SIZE, 3);
    let biases = values(CHANNELS, 4);
    let tail = values(HISTORY * CHANNELS, 5);

    let kernel = <B::Kernels as Kernels<B>>::AttentionKeyValueConvKernel::new(
        &context,
        DataType::BF16,
        CHANNELS as u32,
        KERNEL_SIZE as u32,
        GROUP_SIZE as u32,
        case.has_taps,
        true,
        case.has_state,
    )
    .unwrap();
    let input_buffer = create_buffer_with_data::<B, bf16>(&context, &input);
    let taps_buffer = create_buffer_with_data::<B, bf16>(&context, &taps);
    let weights_buffer = create_buffer_with_data::<B, f32>(&context, &weights);
    let biases_buffer = create_buffer_with_data::<B, f32>(&context, &biases);
    let tail_buffer = create_buffer_with_data::<B, f32>(&context, &tail);
    let mut output = create_buffer_with_data::<B, bf16>(&context, &vec![bf16::ZERO; case.suffix * output_row_stride]);
    let mut command = context.create_command_buffer(None, None).unwrap();
    kernel.encode(
        &input_buffer,
        case.has_taps.then_some(&taps_buffer),
        &weights_buffer,
        Some(&biases_buffer),
        case.has_state.then_some(&tail_buffer),
        &mut output,
        case.suffix as u32,
        input_row_stride as u32,
        case.has_taps.then_some(taps_row_stride as u32),
        output_row_stride as u32,
        &mut command,
    );
    submit_command_buffer(command);

    let expected =
        conv_expected(case, &input_f32, input_row_stride, &taps_f32, taps_row_stride, &weights, &biases, &tail);
    let output: Vec<f32> = buffer_to_vec::<B, bf16>(&context, &output).iter().map(|value| value.to_f32()).collect();
    let written: Vec<f32> = output.chunks(output_row_stride).flat_map(|row| row[..CHANNELS].iter().copied()).collect();
    let label = format!(
        "{} conv suffix={} taps={} state={}",
        std::any::type_name::<B>(),
        case.suffix,
        case.has_taps,
        case.has_state
    );
    assert_parity(&label, &expected, &written, 1e-2, 1e-2);
    assert!(
        output.chunks(output_row_stride).all(|row| row[CHANNELS..].iter().all(|&value| value == 0.0)),
        "{label}: wrote past its channels"
    );
}

#[uzu_test]
fn key_value_conv_matches_reference() {
    for suffix in [2, 6] {
        for has_taps in [false, true] {
            for has_state in [false, true] {
                let case = ConvCase {
                    suffix,
                    has_taps,
                    has_state,
                };
                for_each_backend!(|B| run_conv::<B>(&case));
            }
        }
    }
}

fn run_conv_advance<B: Backend>(suffix: usize) {
    let context = create_context::<B>();
    let input_row_stride = CHANNELS + 3;
    let tail = values(HISTORY * CHANNELS, 6);
    let input = to_bf16(&values(suffix * input_row_stride, 7));
    let kernel = <B::Kernels as Kernels<B>>::AttentionKeyValueConvAdvanceKernel::new(
        &context,
        DataType::BF16,
        CHANNELS as u32,
        KERNEL_SIZE as u32,
    )
    .unwrap();
    let mut tail_buffer = create_buffer_with_data::<B, f32>(&context, &tail);
    let input_buffer = create_buffer_with_data::<B, bf16>(&context, &input);
    let mut command = context.create_command_buffer(None, None).unwrap();
    kernel.encode(&mut tail_buffer, &input_buffer, suffix as u32, input_row_stride as u32, &mut command);
    submit_command_buffer(command);

    let history: Vec<f32> = tail
        .iter()
        .copied()
        .chain(input.chunks(input_row_stride).flat_map(|row| row[..CHANNELS].iter().map(|value| value.to_f32())))
        .collect();
    let expected = history[history.len() - HISTORY * CHANNELS..].to_vec();
    assert_eq!(
        buffer_to_vec::<B, f32>(&context, &tail_buffer),
        expected,
        "{} conv advance by {suffix}",
        std::any::type_name::<B>()
    );
}

#[uzu_test]
fn key_value_conv_advance_shifts_tail() {
    for suffix in [1, 2, 3, 5] {
        for_each_backend!(|B| run_conv_advance::<B>(suffix));
    }
}

/// Convolves `TOKENS` tokens as chunks of the given lengths, advancing one tail between them.
fn run_conv_chunks<B: Backend>(chunks: &[usize]) -> Vec<f32> {
    const TOKENS: usize = 7;
    assert_eq!(chunks.iter().sum::<usize>(), TOKENS);
    let context = create_context::<B>();
    let taps_row_stride = CHANNELS / GROUP_SIZE * KERNEL_SIZE;
    let input = to_bf16(&values(TOKENS * CHANNELS, 11));
    let taps = to_bf16(&values(TOKENS * taps_row_stride, 12));
    let new_kernel = |has_state| {
        <B::Kernels as Kernels<B>>::AttentionKeyValueConvKernel::new(
            &context,
            DataType::BF16,
            CHANNELS as u32,
            KERNEL_SIZE as u32,
            GROUP_SIZE as u32,
            true,
            false,
            has_state,
        )
        .unwrap()
    };
    let conv = new_kernel(true);
    let advance = <B::Kernels as Kernels<B>>::AttentionKeyValueConvAdvanceKernel::new(
        &context,
        DataType::BF16,
        CHANNELS as u32,
        KERNEL_SIZE as u32,
    )
    .unwrap();
    let input_buffer = create_buffer_with_data::<B, bf16>(&context, &input);
    let taps_buffer = create_buffer_with_data::<B, bf16>(&context, &taps);
    let weights = create_buffer_with_data::<B, f32>(&context, &values(CHANNELS * KERNEL_SIZE, 13));
    let mut tail = create_buffer_with_data::<B, f32>(&context, &vec![0.0; HISTORY * CHANNELS]);
    let mut output = create_buffer::<B, bf16>(&context, TOKENS * CHANNELS);
    let mut command = context.create_command_buffer(None, None).unwrap();
    let mut start = 0;
    for &length in chunks {
        let input = input_buffer.subrange(start * CHANNELS * 2..);
        conv.encode(
            input,
            Some(taps_buffer.subrange(start * taps_row_stride * 2..)),
            &weights,
            None::<&B::GlobalGpuBuffer>,
            Some(&tail),
            (&mut output).subrange_mut(start * CHANNELS * 2..),
            length as u32,
            CHANNELS as u32,
            Some(taps_row_stride as u32),
            CHANNELS as u32,
            &mut command,
        );
        advance.encode(&mut tail, input, length as u32, CHANNELS as u32, &mut command);
        start += length;
    }
    submit_command_buffer(command);
    buffer_to_vec::<B, bf16>(&context, &output).iter().map(|value| value.to_f32()).collect()
}

#[uzu_test]
fn key_value_conv_chunks_match_whole() {
    for_each_backend!(|B| {
        let whole = run_conv_chunks::<B>(&[7]);
        for chunks in [&[2, 5][..], &[1, 1, 1, 4], &[3, 1, 3]] {
            let label = format!("{} conv in chunks {chunks:?}", std::any::type_name::<B>());
            assert_eq!(whole, run_conv_chunks::<B>(chunks), "{label}");
        }
    });
}

fn run_relative_logits<B: Backend>(log_scaling: Option<(u32, f32, u32)>) {
    const SUFFIX: usize = 3;
    const HEADS: usize = 3;
    const RELATIVE_CHANNELS: usize = 4;
    const EXTENT: usize = 7;
    const CLIP_THRESHOLD: f32 = 1.5;
    const CLIP_EPSILON: f32 = 1e-6;
    let context = create_context::<B>();
    let input_row_stride = HEADS * RELATIVE_CHANNELS + 5;
    let input = to_bf16(&values(SUFFIX * input_row_stride, 8));
    let profiles = values(RELATIVE_CHANNELS * EXTENT, 9);
    let kernel = <B::Kernels as Kernels<B>>::AttentionRelativeLogitsKernel::new(
        &context,
        DataType::BF16,
        HEADS as u32,
        RELATIVE_CHANNELS as u32,
        log_scaling.is_some(),
    )
    .unwrap();
    let input_buffer = create_buffer_with_data::<B, bf16>(&context, &input);
    let profiles_buffer = create_buffer_with_data::<B, f32>(&context, &profiles);
    let mut output = create_buffer::<B, bf16>(&context, SUFFIX * HEADS * EXTENT);
    let mut command = context.create_command_buffer(None, None).unwrap();
    kernel.encode(
        &input_buffer,
        &profiles_buffer,
        &mut output,
        SUFFIX as u32,
        input_row_stride as u32,
        EXTENT as u32,
        CLIP_THRESHOLD,
        CLIP_EPSILON,
        log_scaling.map(|(position_offset, ..)| position_offset),
        log_scaling.map(|(_, alpha, _)| alpha),
        log_scaling.map(|(.., position_floor)| position_floor),
        &mut command,
    );
    submit_command_buffer(command);

    let mut expected = Vec::new();
    for token in 0..SUFFIX {
        for head in 0..HEADS {
            let states: Vec<f64> = (0..RELATIVE_CHANNELS)
                .map(|channel| f64::from(input[token * input_row_stride + head * RELATIVE_CHANNELS + channel].to_f32()))
                .collect();
            let norm = states.iter().map(|state| state * state).sum::<f64>().sqrt();
            let mut factor = (f64::from(CLIP_THRESHOLD) / (norm + f64::from(CLIP_EPSILON))).min(1.0);
            if let Some((position_offset, alpha, position_floor)) = log_scaling {
                factor *= log_scale(position_offset + token as u32, alpha, position_floor);
            }
            for distance in 0..EXTENT {
                let logit: f64 = states
                    .iter()
                    .enumerate()
                    .map(|(channel, state)| state * factor * f64::from(profiles[channel * EXTENT + distance]))
                    .sum();
                expected.push(logit as f32);
            }
        }
    }
    let actual: Vec<f32> = buffer_to_vec::<B, bf16>(&context, &output).iter().map(|value| value.to_f32()).collect();
    assert_parity(
        &format!("{} relative logits log_scaling={log_scaling:?}", std::any::type_name::<B>()),
        &expected,
        &actual,
        1e-2,
        1e-2,
    );
}

#[uzu_test]
fn relative_logits_match_reference() {
    for log_scaling in [None, Some((9000, 0.1, 8192)), Some((3, 0.1, 8192))] {
        for_each_backend!(|B| run_relative_logits::<B>(log_scaling));
    }
}

fn run_query_log_scaling<B: Backend>() {
    const SUFFIX: u32 = 3;
    const HEADS: u32 = 2;
    const POSITION_OFFSET: u32 = 10_000;
    const ALPHA: f32 = 0.1;
    const POSITION_FLOOR: u32 = 8192;
    let context = create_context::<B>();
    let scales = to_bf16(&values((SUFFIX * HEADS) as usize, 10));
    let kernel = <B::Kernels as Kernels<B>>::AttentionQueryLogScalingKernel::new(&context).unwrap();
    let mut buffer = create_buffer_with_data::<B, bf16>(&context, &scales);
    let mut command = context.create_command_buffer(None, None).unwrap();
    kernel.encode(&mut buffer, SUFFIX, HEADS, POSITION_OFFSET, ALPHA, POSITION_FLOOR, &mut command);
    submit_command_buffer(command);

    let expected: Vec<f32> = scales
        .iter()
        .enumerate()
        .map(|(row, scale)| {
            let token = row as u32 % SUFFIX;
            (f64::from(scale.to_f32()) * log_scale(POSITION_OFFSET + token, ALPHA, POSITION_FLOOR)) as f32
        })
        .collect();
    let actual: Vec<f32> = buffer_to_vec::<B, bf16>(&context, &buffer).iter().map(|value| value.to_f32()).collect();
    assert_parity(&format!("{} query log scaling", std::any::type_name::<B>()), &expected, &actual, 1e-2, 1e-3);
}

#[uzu_test]
fn query_log_scaling_matches_reference() {
    for_each_backend!(|B| run_query_log_scaling::<B>());
}
