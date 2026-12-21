use futures::executor::block_on;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::{
        common::{
            Backend, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context, Kernels,
            gpu_types::confidence_head::ConfidenceHeadParams,
            kernel::{ConfidenceHeadPoolsKernel, ConfidenceHeadPoolsWideKernel},
        },
        cpu::Cpu,
    },
    tests::helpers::{buffer_to_vec, create_buffer_with_data, create_context, for_each_non_cpu_backend},
};

const DEPTHS: usize = 8;
const SLOTS: u32 = 29;
const CHILDREN: u32 = 4;
const NONE: u32 = u32::MAX;

fn values(
    count: usize,
    salt: f32,
    scale: f32,
) -> Vec<f32> {
    (0..count).map(|index| ((index as f32 * 0.731 + salt).sin() * 43758.547).fract() * scale).collect()
}

fn params(candidates: u32) -> ConfidenceHeadParams {
    ConfidenceHeadParams {
        candidates,
        children: CHILDREN,
        tree_slot_count: SLOTS,
        vocab_size: 65_536,
        logit_cap: 50.0,
        epsilon: 1e-5,
    }
}

/// Logits with repeated values (so that ranks have ties), ids and seeds of DEPTHS pools of `candidates`.
fn inputs(candidates: usize) -> (Vec<f32>, Vec<u32>, Vec<u64>) {
    let logits = values(DEPTHS * candidates, 0.3, 6.0).iter().map(|value| (value * 8.0).round() / 8.0).collect();
    let ids = (0..DEPTHS * candidates).map(|index| (1000 + index as u32 * 37) % 65_536).collect();
    (logits, ids, vec![0x9E3779B97F4A7C15, 0xD1B54A32D192ED03, 7, 9, 11, 13, 17, 19])
}

/// (pool features, slot rows, row slots, arrivals) of the wide kernel; the step buffers start from garbage.
fn run_wide<B: Backend>(candidates: usize) -> (Vec<f32>, Vec<u32>, Vec<u32>, Vec<u32>) {
    let context = create_context::<B>();
    let (logits, ids, seeds) = inputs(candidates);
    let candidate_logits = create_buffer_with_data::<B, f32>(&context, &logits);
    let candidate_ids = create_buffer_with_data::<B, u32>(&context, &ids);
    let depth_seeds = create_buffer_with_data::<B, u64>(&context, &seeds);
    let mut pool_features = create_buffer_with_data::<B, f32>(&context, &vec![0.0; DEPTHS * 3 * candidates]);
    let mut slot_rows = create_buffer_with_data::<B, u32>(&context, &vec![5; SLOTS as usize]);
    let mut row_slots = create_buffer_with_data::<B, u32>(&context, &vec![5; 1 + (SLOTS * CHILDREN) as usize]);
    let mut arrivals = create_buffer_with_data::<B, u32>(&context, &[3, 0, 0, 0]);
    let kernel = <B::Kernels as Kernels>::ConfidenceHeadPoolsWideKernel::new(&context).unwrap();
    let mut command_buffer = context.create_command_buffer(None, None).unwrap();
    kernel.encode(
        &candidate_logits,
        &candidate_ids,
        &depth_seeds,
        &mut pool_features,
        &mut slot_rows,
        &mut row_slots,
        &mut arrivals,
        params(candidates as u32),
        DEPTHS as u32,
        0.8,
        &mut command_buffer,
    );
    block_on(command_buffer.end_encoding().submit().wait_until_completed()).unwrap();
    (
        buffer_to_vec::<B, f32>(&context, &pool_features),
        buffer_to_vec::<B, u32>(&context, &slot_rows),
        buffer_to_vec::<B, u32>(&context, &row_slots),
        buffer_to_vec::<B, u32>(&context, &arrivals),
    )
}

fn run_pools<B: Backend>(candidates: usize) -> Vec<f32> {
    let context = create_context::<B>();
    let (logits, ids, seeds) = inputs(candidates);
    let candidate_logits = create_buffer_with_data::<B, f32>(&context, &logits);
    let candidate_ids = create_buffer_with_data::<B, u32>(&context, &ids);
    let depth_seeds = create_buffer_with_data::<B, u64>(&context, &seeds);
    let mut pool_features = create_buffer_with_data::<B, f32>(&context, &vec![0.0; DEPTHS * 3 * candidates]);
    let kernel = <B::Kernels as Kernels>::ConfidenceHeadPoolsKernel::new(&context).unwrap();
    let mut command_buffer = context.create_command_buffer(None, None).unwrap();
    kernel.encode(
        &candidate_logits,
        &candidate_ids,
        &depth_seeds,
        &mut pool_features,
        params(candidates as u32),
        DEPTHS as u32,
        0.8,
        &mut command_buffer,
    );
    block_on(command_buffer.end_encoding().submit().wait_until_completed()).unwrap();
    buffer_to_vec::<B, f32>(&context, &pool_features)
}

fn assert_resets(
    name: &str,
    slot_rows: &[u32],
    row_slots: &[u32],
    arrivals: &[u32],
) {
    assert!(slot_rows.iter().all(|row| *row == NONE), "{name}: slot rows");
    assert!(row_slots.iter().all(|slot| *slot == NONE), "{name}: row slots");
    assert_eq!(arrivals[0], 0, "{name}: arrivals");
}

#[uzu_test]
fn pools_wide_matches_pools_bit_for_bit() {
    // Differential, same backend: the same log-sum-exp reduction and an integer rank, so the features agree to the
    // bit with ConfidenceHeadPools; the step buffers are reset.
    for candidates in [512, 300] {
        let (features, slot_rows, row_slots, arrivals) = run_wide::<Cpu>(candidates);
        assert_eq!(features, run_pools::<Cpu>(candidates), "cpu candidates {candidates}");
        assert_resets("cpu", &slot_rows, &row_slots, &arrivals);
        for_each_non_cpu_backend!(|B| {
            let (features, slot_rows, row_slots, arrivals) = run_wide::<B>(candidates);
            let bits = |values: &[f32]| values.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&features), bits(&run_pools::<B>(candidates)), "candidates {candidates}");
            assert_resets("gpu", &slot_rows, &row_slots, &arrivals);
        });
    }
}

#[uzu_test]
fn pools_wide_matches_cpu() {
    // Differential against the CPU twin, with the tolerance of the ConfidenceHeadPools test: log-sum-exps over 512
    // candidates in f32 (a few hundred ulps of 2^-23) and the noise's two logarithms.
    for candidates in [512, 300] {
        let (expected, ..) = run_wide::<Cpu>(candidates);
        for_each_non_cpu_backend!(|B| {
            let (actual, ..) = run_wide::<B>(candidates);
            for (index, (a, e)) in actual.iter().zip(&expected).enumerate() {
                assert!((a - e).abs() <= 1e-4 * (1.0 + e.abs()), "candidates {candidates}[{index}]: {a} != {e}");
            }
        });
    }
}
