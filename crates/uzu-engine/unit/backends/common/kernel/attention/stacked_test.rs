use half::bf16;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::common::{
        Backend, Context, Kernels,
        kernel::{AttentionQueryLogScalingKernel, AttentionRelativeLogitsKernel},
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
