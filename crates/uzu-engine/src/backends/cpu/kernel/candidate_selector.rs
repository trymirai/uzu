use half::bf16;
use uzu_engine_macros::kernel;

use crate::{
    backends::common::gpu_types::weaver::{FRONTIER_NO_WINNER, MetadataIdx, TreeIdx},
    encodable_block::sampling::{gumbel_float, revidx},
};

#[kernel(SelectCandidateTree)]
pub fn select_candidate_tree(
    hidden: *const bf16,
    predecessor_codebook: *const bf16,
    successor_codebook: *const bf16,
    candidate_ids: *const u32,
    candidate_logits: *const f32,
    root_token: *const u32,
    depth_seeds: *const u64,
    packed_tree: *mut u32,
    tree_slot_count: u32,
    depth_count: u32,
    candidates: u32,
    rank: u32,
    vocab_size: u32,
    noise_scale: f32,
) {
    struct Node {
        token: u32,
        parent: u32,
        depth: usize,
        path: f32,
    }
    let (tree_slot_count, candidates, rank) = (tree_slot_count as usize, candidates as usize, rank as usize);
    let mut nodes = vec![Node {
        token: unsafe { *root_token },
        parent: FRONTIER_NO_WINNER,
        depth: 0,
        path: 0.0,
    }];
    let mut frontier: Vec<Node> = Vec::new();
    while let Some(node) = nodes.last()
        && nodes.len() < tree_slot_count
    {
        if node.depth < depth_count as usize {
            let (depth, path) = (node.depth, node.path);
            let scores = (0..candidates).map(|candidate| unsafe {
                let index = depth * candidates + candidate;
                let token = *candidate_ids.add(index);
                let correction = (0..rank)
                    .map(|component| {
                        (*predecessor_codebook.add(node.token as usize * rank + component)).to_f32()
                            * (*hidden.add(depth * rank + component)).to_f32()
                            * (*successor_codebook.add(token as usize * rank + component)).to_f32()
                    })
                    .sum::<f32>();
                let noise = noise_scale * gumbel_float(*depth_seeds.add(depth), revidx(token, vocab_size));
                (token, *candidate_logits.add(index) + correction + noise)
            });
            let scores = scores.collect::<Vec<_>>();
            let maximum = scores.iter().fold(f32::NEG_INFINITY, |maximum, &(_, score)| maximum.max(score));
            let log_total = scores.iter().map(|&(_, score)| (score - maximum).exp()).sum::<f32>().ln();
            frontier.extend(scores.into_iter().map(|(token, score)| Node {
                token,
                parent: nodes.len() as u32 - 1,
                depth: depth + 1,
                path: path + score - maximum - log_total,
            }));
        }
        let Some(best) = (0..frontier.len()).reduce(|best, index| {
            if frontier[index].path > frontier[best].path {
                index
            } else {
                best
            }
        }) else {
            break;
        };
        nodes.push(frontier.remove(best));
    }
    for slot in 0..tree_slot_count {
        let write = |field: TreeIdx, value: u32| unsafe {
            *packed_tree.add(field as usize * tree_slot_count + slot) = value;
        };
        let node = nodes.get(slot);
        write(TreeIdx::Valid, u32::from(node.is_some()));
        if let Some(node) = node {
            let parent_path = nodes.get(node.parent as usize).map_or(0.0, |parent| parent.path);
            write(TreeIdx::TokenId, node.token);
            write(TreeIdx::ParentSlot, node.parent);
            write(TreeIdx::Depth, node.depth as u32);
            write(TreeIdx::PathLogprobBits, node.path.to_bits());
            write(TreeIdx::EdgeLogprobBits, (node.path - parent_path).to_bits());
        }
    }
}

/// The selector's corrections of every node's candidates: the node's token, the draft row of its depth and the
/// candidate, multiplied and summed over the rank.
#[kernel(CandidateSelectorResiduals)]
pub fn candidate_selector_residuals(
    hidden: *const bf16,
    predecessor_codebook: *const bf16,
    successor_codebook: *const bf16,
    node_token_ids: *const u32,
    node_metadata: *const u32,
    candidate_ids: *const u32,
    residual_logits: *mut bf16,
    rows: u32,
    candidates: u32,
    rank: u32,
) {
    let (rows, candidates, rank) = (rows as usize, candidates as usize, rank as usize);
    for row in 0..rows {
        let (token, depth) = unsafe {
            (
                *node_token_ids.add(row) as usize,
                *node_metadata.add(MetadataIdx::Depth as usize * rows + row) as usize,
            )
        };
        for index in row * candidates..(row + 1) * candidates {
            let residual = (0..rank)
                .map(|component| unsafe {
                    let successor = *candidate_ids.add(index) as usize * rank + component;
                    (*predecessor_codebook.add(token * rank + component)).to_f32()
                        * (*hidden.add(depth * rank + component)).to_f32()
                        * (*successor_codebook.add(successor)).to_f32()
                })
                .sum::<f32>();
            unsafe { *residual_logits.add(index) = bf16::from_f32(residual) };
        }
    }
}
