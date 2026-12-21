use half::bf16;
use uzu_engine_macros::kernel;

use super::{edges::confidence_head_edges, nodes::confidence_head_nodes};
use crate::backends::{
    common::gpu_types::{
        confidence_head::{ConfidenceHeadParams, ConfidenceHeadRoundParams, ConfidenceHeadRoundWeight},
        weaver::{MetadataIdx, WeaverSelectionMode},
    },
    cpu::kernel::weaver::weaver_selection::weaver_select,
};

/// One weaver round of the head: the WeaverSelect children pass over the round's rows, ConfidenceHeadNodes,
/// ConfidenceHeadEdges (steering pass) and, when a round follows, the WeaverSelect frontier pass for it, run one after
/// the other. `weights` holds the head's per-round parameters packed in the order of ConfidenceHeadRoundWeight. The
/// candidate logits of a node, which the frontier pass copies from the pool at the node's depth, are taken from the
/// pool here, so node_candidate_logits is a local buffer.
#[kernel(ConfidenceHeadRound)]
pub fn confidence_head_round(
    residual_logits: *const bf16,
    candidate_logits: *const f32,
    candidate_ids: *const u32,
    depth_seeds: *const u64,
    pool_features: *const f32,
    draft: *const bf16,
    token_features: *const bf16,
    weights: *const bf16,
    node_metadata: *mut u32,
    node_valid: *mut u32,
    node_token_ids: *mut u32,
    node_ancestor_indices: *mut u32,
    node_candidate_ids: *mut u32,
    frontier: *mut u32,
    packed_tree: *mut u32,
    slot_ancestors: *mut u32,
    scores: *mut f32,
    nodes: *mut bf16,
    node_inputs: *mut bf16,
    slot_rows: *mut u32,
    row_slots: *mut u32,
    child_numbers: *mut f32,
    child_pools: *mut u32,
    child_inputs: *mut bf16,
    arrivals: *mut u32,
    params: ConfidenceHeadRoundParams,
    rows: u32,
    #[specialize] model_dim: u32,
    #[specialize] pool_hidden: u32,
    #[specialize] edge_hidden: u32,
) {
    let segment = |part: ConfidenceHeadRoundWeight| unsafe {
        weights.add(part.offset(model_dim, pool_hidden, edge_hidden) as usize)
    };
    let capacity = params.tree_slot_count * params.children;
    let candidates = params.candidates as usize;
    let rows_count = rows as usize;
    let mut node_candidate_logits = vec![0.0f32; rows_count.max(params.next_rows as usize) * candidates];
    for row in 0..rows_count {
        let depth = unsafe { *node_metadata.add(MetadataIdx::Depth as usize * rows_count + row) } as usize;
        if depth < params.candidate_depth_count as usize {
            let pool = unsafe { std::slice::from_raw_parts(candidate_logits.add(depth * candidates), candidates) };
            node_candidate_logits[row * candidates..(row + 1) * candidates].copy_from_slice(pool);
        }
    }
    let node_candidate_logits = node_candidate_logits.as_mut_ptr();
    weaver_select::<256>(
        Some(residual_logits),
        Some(depth_seeds),
        frontier,
        packed_tree,
        None,
        None,
        node_metadata,
        None,
        node_valid,
        candidate_ids,
        candidate_logits,
        node_candidate_ids,
        node_candidate_logits,
        rows,
        params.children_from_pool,
        params.candidates,
        params.children,
        params.vocab_size,
        capacity,
        params.tree_slot_count,
        0,
        0,
        params.ancestor_stride,
        params.lookahead_count,
        params.candidate_depth_count,
        params.noise_scale,
        None,
        WeaverSelectionMode::Children,
        false,
    );
    let head_params = ConfidenceHeadParams {
        candidates: params.candidates,
        children: params.children,
        tree_slot_count: params.tree_slot_count,
        vocab_size: params.vocab_size,
        logit_cap: params.logit_cap,
        epsilon: params.epsilon,
    };
    confidence_head_nodes(
        residual_logits,
        candidate_logits,
        pool_features,
        node_metadata,
        node_valid,
        draft,
        segment(ConfidenceHeadRoundWeight::PoolEntryWeights),
        segment(ConfidenceHeadRoundWeight::PoolEntryBiases),
        segment(ConfidenceHeadRoundWeight::PoolHiddenWeights),
        segment(ConfidenceHeadRoundWeight::PoolHiddenBiases),
        segment(ConfidenceHeadRoundWeight::PoolOutWeights),
        segment(ConfidenceHeadRoundWeight::PoolOutBiases),
        scores,
        nodes,
        node_inputs,
        head_params,
        rows,
        model_dim,
        pool_hidden,
    );
    confidence_head_edges(
        Some(node_metadata),
        Some(node_valid),
        Some(candidate_ids),
        Some(pool_features),
        Some(segment(ConfidenceHeadRoundWeight::SlotStats)),
        slot_rows,
        Some(row_slots),
        nodes,
        None,
        None,
        token_features,
        child_numbers,
        child_pools,
        scores,
        frontier,
        packed_tree,
        Some(child_inputs),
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
        head_params,
        rows,
        model_dim,
        edge_hidden,
        false,
    );
    if params.next_rows != 0 {
        weaver_select::<256>(
            None,
            None,
            frontier,
            packed_tree,
            Some(slot_ancestors),
            Some(node_token_ids),
            node_metadata,
            Some(node_ancestor_indices),
            node_valid,
            candidate_ids,
            candidate_logits,
            node_candidate_ids,
            node_candidate_logits,
            0,
            0,
            params.candidates,
            params.children,
            params.vocab_size,
            capacity,
            params.tree_slot_count,
            params.next_rows,
            params.next_start_slot,
            params.ancestor_stride,
            params.lookahead_count,
            params.candidate_depth_count,
            params.noise_scale,
            None,
            WeaverSelectionMode::Frontier,
            false,
        );
    }
    // the arrival counter of the GPU kernel is left at zero after every round
    unsafe { *arrivals = 0 };
}
