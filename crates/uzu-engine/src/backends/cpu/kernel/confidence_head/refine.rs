use half::bf16;
use uzu_engine_macros::kernel;

use super::edges::confidence_head_edges;
use crate::backends::common::gpu_types::confidence_head::{ConfidenceHeadParams, ConfidenceHeadRoundWeight};

/// ConfidenceHeadEdges' refining pass with the head's parameters packed as for ConfidenceHeadRound (it reads but does
/// not write slot rows, child numbers and child pools).
#[kernel(ConfidenceHeadRefine)]
pub fn confidence_head_refine(
    slot_rows: *const u32,
    nodes: *const bf16,
    node_shifts: *const bf16,
    child_shifts: *const bf16,
    token_features: *const bf16,
    child_numbers: *const f32,
    child_pools: *const u32,
    scores: *const f32,
    frontier: *mut u32,
    packed_tree: *mut u32,
    weights: *const bf16,
    params: ConfidenceHeadParams,
    groups: u32,
    #[specialize] model_dim: u32,
    #[specialize] pool_hidden: u32,
    #[specialize] edge_hidden: u32,
) {
    let segment = |part: ConfidenceHeadRoundWeight| unsafe {
        weights.add(part.offset(model_dim, pool_hidden, edge_hidden) as usize)
    };
    confidence_head_edges(
        None,
        None,
        None,
        None,
        None,
        slot_rows as *mut u32,
        None,
        nodes,
        Some(node_shifts),
        Some(child_shifts),
        token_features,
        child_numbers as *mut f32,
        child_pools as *mut u32,
        scores,
        frontier,
        packed_tree,
        None,
        segment(ConfidenceHeadRoundWeight::InputNorm),
        segment(ConfidenceHeadRoundWeight::EntryWeights),
        segment(ConfidenceHeadRoundWeight::EntryBiases),
        segment(ConfidenceHeadRoundWeight::BlockNorm),
        segment(ConfidenceHeadRoundWeight::UpWeights),
        segment(ConfidenceHeadRoundWeight::UpBiases),
        segment(ConfidenceHeadRoundWeight::DownWeights),
        segment(ConfidenceHeadRoundWeight::DownBiases),
        segment(ConfidenceHeadRoundWeight::FinalNorm),
        segment(ConfidenceHeadRoundWeight::ReadoutWeights),
        segment(ConfidenceHeadRoundWeight::ReadoutBiases),
        params,
        groups,
        model_dim,
        edge_hidden,
        true,
    );
}
