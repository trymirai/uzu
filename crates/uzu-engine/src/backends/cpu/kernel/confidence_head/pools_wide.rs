use uzu_engine_macros::kernel;

use super::{head::NONE, pools::confidence_head_pools};
use crate::backends::common::gpu_types::confidence_head::ConfidenceHeadParams;

/// ConfidenceHeadPools, plus the reset of the head step's slot rows and row slots (to none) and of the round arrival
/// counter (to zero).
#[kernel(ConfidenceHeadPoolsWide)]
pub fn confidence_head_pools_wide(
    candidate_logits: *const f32,
    candidate_ids: *const u32,
    depth_seeds: *const u64,
    pool_features: *mut f32,
    slot_rows: *mut u32,
    row_slots: *mut u32,
    arrivals: *mut u32,
    params: ConfidenceHeadParams,
    depths: u32,
    noise_scale: f32,
) {
    let slots = params.tree_slot_count as usize;
    unsafe {
        std::slice::from_raw_parts_mut(slot_rows, slots).fill(NONE);
        std::slice::from_raw_parts_mut(row_slots, 1 + slots * params.children as usize).fill(NONE);
        *arrivals = 0;
    }
    confidence_head_pools(candidate_logits, candidate_ids, depth_seeds, pool_features, params, depths, noise_scale);
}
