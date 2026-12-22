use half::bf16;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::common::{
        Backend, Context, Kernels,
        gpu_types::{qkv_norm::QKVNormParams, rope::RoPEKind},
        kernel::AttentionPrepareKernel,
    },
    data_type::DataType,
    tests::{
        assert::assert_parity,
        attention::kv_layout,
        helpers::{
            buffer_to_vec, create_buffer, create_buffer_with_data, create_context, for_each_backend,
            submit_command_buffer,
        },
    },
};

const SUFFIX: usize = 3;
const HEADS: usize = 3;
const HEAD_DIM: usize = 64;
const RELATIVE_CHANNELS: usize = 4;
const EXTENT: usize = 7;
const CLIP_THRESHOLD: f32 = 1.5;
const CLIP_EPSILON: f32 = 1e-6;
const LOG_SCALING_ALPHA: f32 = 0.1;
const LOG_SCALING_POSITION_FLOOR: u32 = 8192;
const QUERY_DIM: usize = HEADS * HEAD_DIM;
const ROW_STRIDE: usize = QUERY_DIM + HEADS * RELATIVE_CHANNELS + 5;

fn values(
    count: usize,
    seed: usize,
) -> Vec<f32> {
    (0..count).map(|i| ((i * 37 + seed * 11) % 29) as f32 / 8.0 - 1.75).collect()
}

fn log_scale(
    token: usize,
    log_position_offset: Option<u32>,
) -> f64 {
    log_position_offset.map_or(1.0, |position_offset| {
        let position = f64::from(position_offset) + token as f64 + 1.0;
        1.0 + f64::from(LOG_SCALING_ALPHA) * (position / f64::from(LOG_SCALING_POSITION_FLOOR)).max(1.0).ln()
    })
}

fn run_prepare<B: Backend>(
    input: &[bf16],
    profiles: &[f32],
    log_position_offset: Option<u32>,
) -> (Vec<f32>, Vec<f32>) {
    let context = create_context::<B>();
    let kernel = <B::Kernels as Kernels<B>>::AttentionPrepareKernel::new(
        &context,
        DataType::BF16,
        HEAD_DIM as u32,
        RoPEKind::None,
        0,
        1,
        kv_layout::<B>(&context, HEAD_DIM as u32, 1).backend_opaque_layout,
        false,
        true,
        false,
        false,
        false,
        false,
        0,
        false,
        true,
        Some(RELATIVE_CHANNELS as u32),
        Some(EXTENT as u32),
        Some(QUERY_DIM as u32),
        Some(CLIP_THRESHOLD),
        Some(CLIP_EPSILON),
        log_position_offset.is_some(),
        log_position_offset.map(|_| LOG_SCALING_ALPHA),
        log_position_offset.map(|_| LOG_SCALING_POSITION_FLOOR),
    )
    .unwrap();
    let input_buffer = create_buffer_with_data::<B, bf16>(&context, input);
    let profiles_buffer = create_buffer_with_data::<B, f32>(&context, profiles);
    let mut q_codes = create_buffer::<B, i8>(&context, SUFFIX * QUERY_DIM);
    let mut q_scales = create_buffer::<B, bf16>(&context, SUFFIX * HEADS);
    let mut relative_logits = create_buffer::<B, bf16>(&context, SUFFIX * HEADS * EXTENT);
    let mut command_buffer = context.create_command_buffer(None, None).unwrap();
    kernel.encode(
        &input_buffer,
        Some(&mut q_codes),
        Some(&mut q_scales),
        None::<&mut B::GlobalGpuBuffer>,
        None::<&mut B::GlobalGpuBuffer>,
        None::<&mut B::GlobalGpuBuffer>,
        None::<&mut B::GlobalGpuBuffer>,
        None::<&B::GlobalGpuBuffer>,
        None::<&B::GlobalGpuBuffer>,
        None::<&B::GlobalGpuBuffer>,
        None::<&B::GlobalGpuBuffer>,
        None::<&B::GlobalGpuBuffer>,
        None::<&mut B::GlobalGpuBuffer>,
        QKVNormParams::default(),
        HEADS as u32,
        None,
        None,
        None,
        None,
        0,
        ROW_STRIDE as u32,
        SUFFIX as u32,
        None,
        log_position_offset,
        None::<&B::GlobalGpuBuffer>,
        None::<&mut B::GlobalGpuBuffer>,
        Some(&profiles_buffer),
        Some(&mut relative_logits),
        &mut command_buffer,
    );
    submit_command_buffer(command_buffer);
    let to_f32 = |values: Vec<bf16>| values.iter().map(|value| value.to_f32()).collect();
    (
        to_f32(buffer_to_vec::<B, bf16>(&context, &q_scales)),
        to_f32(buffer_to_vec::<B, bf16>(&context, &relative_logits)),
    )
}

fn check_prepare<B: Backend>(log_position_offset: Option<u32>) {
    let input: Vec<bf16> = values(SUFFIX * ROW_STRIDE, 8).into_iter().map(bf16::from_f32).collect();
    let profiles = values(RELATIVE_CHANNELS * EXTENT, 9);
    let (base_scales, _) = run_prepare::<B>(&input, &profiles, None);
    let (scales, logits) = run_prepare::<B>(&input, &profiles, log_position_offset);
    let label = format!("{} log_position_offset={log_position_offset:?}", std::any::type_name::<B>());

    let expected_scales: Vec<f32> = base_scales
        .iter()
        .enumerate()
        .map(|(row, &scale)| (f64::from(scale) * log_scale(row % SUFFIX, log_position_offset)) as f32)
        .collect();
    assert_parity(&format!("{label} query scales"), &expected_scales, &scales, 1e-2, 1e-3);

    let mut expected_logits = Vec::new();
    for token in 0..SUFFIX {
        for head in 0..HEADS {
            let states: Vec<f64> = (0..RELATIVE_CHANNELS)
                .map(|channel| {
                    f64::from(input[token * ROW_STRIDE + QUERY_DIM + head * RELATIVE_CHANNELS + channel].to_f32())
                })
                .collect();
            let norm = states.iter().map(|state| state * state).sum::<f64>().sqrt();
            let factor = (f64::from(CLIP_THRESHOLD) / (norm + f64::from(CLIP_EPSILON))).min(1.0)
                * log_scale(token, log_position_offset);
            for distance in 0..EXTENT {
                let logit: f64 = states
                    .iter()
                    .enumerate()
                    .map(|(channel, state)| state * factor * f64::from(profiles[channel * EXTENT + distance]))
                    .sum();
                expected_logits.push(logit as f32);
            }
        }
    }
    assert_parity(&format!("{label} relative logits"), &expected_logits, &logits, 1e-2, 1e-2);
}

#[uzu_test]
fn prepare_relative_logits_and_log_scaling_match_reference() {
    for log_position_offset in [None, Some(9000), Some(3)] {
        for_each_backend!(|B| check_prepare::<B>(log_position_offset));
    }
}
