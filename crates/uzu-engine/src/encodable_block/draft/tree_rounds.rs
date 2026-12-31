use derive_more::Debug;
use thiserror::Error;

use crate::{
    backends::common::{
        Backend, Buffer, BufferMut, BufferRef, CommandBufferEncoding, Context, GpuBuffer, Kernels,
        gpu_types::weaver::{
            FRONTIER_MAX_SLOTS, FRONTIER_MAX_WIDTH, FrontierIdx, MetadataIdx, TreeIdx,
            WeaverSelectionMode::{Children, Frontier, Fused},
        },
        kernel::WeaverSelectKernel,
    },
    data_type::DataType,
    encodable_block::{
        confidence_head::{ConfidenceHead, ConfidenceHeadError, ConfidenceHeadStep},
        draft::candidates::DraftCandidates,
    },
    utils::size_for_shape::size_for_shape,
};

pub struct TreeRoundsShape {
    pub tree_budget: u32,
    pub max_depth: u32,
    pub dflash_depth: u32,
    pub rounds: u32,
    pub expand_per_round: u32,
    pub expand_width: u32,
    pub noise_scale: f32,
    pub prune_noise_scale: Option<f32>,
    /// The vocabulary the target draws its noise over.
    pub vocab_size: u32,
}

impl TreeRoundsShape {
    pub fn slot_count(&self) -> u32 {
        1 + self.rounds.saturating_sub(1) * self.expand_per_round
    }
}

pub struct EncodedTree<B: Backend> {
    pub packed_tree: B::GlobalGpuBuffer,
    pub frontier: B::GlobalGpuBuffer,
}

#[derive(Debug, Error)]
pub enum TreeRoundsError<B: Backend> {
    #[error("backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("confidence head error: {0}")]
    ConfidenceHead(#[from] ConfidenceHeadError<B>),
    #[error("invalid tree input")]
    InvalidTreeInput,
}

/// The nodes one round expands.
pub struct RoundNodes<'a, B: Backend> {
    pub count: u32,
    pub token_ids: &'a B::ScratchBuffer,
    pub metadata: &'a B::ScratchBuffer,
    pub ancestor_indices: &'a B::ScratchBuffer,
    /// The candidate pool of each node's depth.
    pub candidate_ids: &'a dyn GpuBuffer<B>,
}

/// Grows a draft tree in rounds: each round takes the best nodes of the frontier, corrects their candidates' logits
/// and puts their best children on the frontier.
pub struct TreeRounds<B: Backend> {
    top_children: <B::Kernels as Kernels<B>>::WeaverSelectKernel,
    top_children_with_prune_noise: <B::Kernels as Kernels<B>>::WeaverSelectKernel,
    frontier_select: <B::Kernels as Kernels<B>>::WeaverSelectKernel,
    expand_select: <B::Kernels as Kernels<B>>::WeaverSelectKernel,
    /// The deepest node's edges to the root.
    max_depth: u32,
    candidate_pool_size: u32,
}

struct RoundsState<B: Backend> {
    packed_tree: B::ScratchBuffer,
    frontier: B::ScratchBuffer,
    slot_ancestors: B::ScratchBuffer,
    node_token_ids: B::ScratchBuffer,
    node_metadata: B::ScratchBuffer,
    node_ancestor_indices: B::ScratchBuffer,
    node_valid: B::ScratchBuffer,
    node_candidate_ids: B::ScratchBuffer,
    node_candidate_logits: B::ScratchBuffer,
}

impl<B: Backend> TreeRounds<B> {
    pub fn new(
        max_depth: u32,
        candidate_pool_size: u32,
        context: &B::Context,
    ) -> Result<Self, B::Error> {
        Ok(Self {
            top_children: <B::Kernels as Kernels<B>>::WeaverSelectKernel::new(context, 256, Children, false)?,
            top_children_with_prune_noise: <B::Kernels as Kernels<B>>::WeaverSelectKernel::new(
                context, 256, Children, true,
            )?,
            frontier_select: <B::Kernels as Kernels<B>>::WeaverSelectKernel::new(context, 256, Frontier, false)?,
            expand_select: <B::Kernels as Kernels<B>>::WeaverSelectKernel::new(context, 1024, Fused, false)?,
            max_depth,
            candidate_pool_size,
        })
    }

    pub fn max_depth(&self) -> u32 {
        self.max_depth
    }

    pub fn candidate_pool_size(&self) -> u32 {
        self.candidate_pool_size
    }

    pub fn validate(
        &self,
        shape: &TreeRoundsShape,
        depth_seeds: &[u64],
    ) -> Result<(), TreeRoundsError<B>> {
        if shape.tree_budget == 0
            || shape.rounds == 0
            || shape.max_depth < 2
            || shape.max_depth > self.max_depth + 1
            || shape.dflash_depth < shape.max_depth
            || shape.dflash_depth > self.max_depth + 1
            || shape.expand_per_round == 0
            || shape.expand_per_round > FRONTIER_MAX_WIDTH
            || shape.expand_width == 0
            || shape.expand_width > self.candidate_pool_size
            || shape.slot_count() > FRONTIER_MAX_SLOTS / shape.expand_width
            || depth_seeds.len() as u32 != self.max_depth
            || !(shape.noise_scale > 0.0 && shape.noise_scale.is_finite())
            || shape.prune_noise_scale.is_some_and(|scale| !(scale > 0.0 && scale.is_finite()))
        {
            return Err(TreeRoundsError::InvalidTreeInput);
        }
        Ok(())
    }

    /// `residuals` encodes the corrections of a round's candidates, `[nodes, candidate_pool_size]`.
    pub fn encode<Error: From<TreeRoundsError<B>>>(
        &self,
        draft_hidden: impl BufferRef<B>,
        candidates: &DraftCandidates<B>,
        depth_seeds: &[u64],
        root_token: impl BufferRef<B>,
        shape: &TreeRoundsShape,
        confidence_head: Option<&ConfidenceHead<B>>,
        mut residuals: impl FnMut(RoundNodes<'_, B>, &mut B::Encoder) -> Result<B::ScratchBuffer, Error>,
        command_buffer: &mut B::Encoder,
    ) -> Result<EncodedTree<B>, Error> {
        self.validate(shape, depth_seeds)?;
        let mut state = self.encode_root(root_token, shape, command_buffer).map_err(TreeRoundsError::Backend)?;
        let depth_seeds =
            command_buffer.allocate_constant_from_slice(depth_seeds).map_err(TreeRoundsError::Backend)?;
        let mut head = confidence_head
            .map(|head| {
                let step = head.encode_step(
                    draft_hidden,
                    &candidates.logits,
                    &candidates.ids,
                    &depth_seeds,
                    shape.dflash_depth - 1,
                    self.candidate_pool_size,
                    shape.expand_width,
                    shape.slot_count(),
                    shape.vocab_size,
                    shape.expand_per_round,
                    shape.noise_scale,
                    command_buffer,
                )?;
                Ok::<_, ConfidenceHeadError<B>>((head, step))
            })
            .transpose()
            .map_err(TreeRoundsError::ConfidenceHead)?;

        let mut first_slot = 0;
        for round in 0..shape.rounds {
            let count = if round == 0 {
                1
            } else {
                shape.expand_per_round
            };
            let command_buffer = &mut *command_buffer.debug_group("tree round");
            self.encode_round(
                &mut state,
                candidates,
                &depth_seeds,
                shape,
                first_slot,
                count,
                head.as_mut(),
                &mut residuals,
                command_buffer,
            )?;
            first_slot += count;
        }

        let RoundsState {
            mut packed_tree,
            mut frontier,
            slot_ancestors,
            ..
        } = state;
        if let Some((head, step)) = head {
            head.encode_prune(
                step,
                &mut packed_tree,
                &mut frontier,
                &slot_ancestors,
                self.max_depth,
                command_buffer,
            )
            .map_err(TreeRoundsError::ConfidenceHead)?;
        }

        let mut readback = |source: &B::ScratchBuffer| -> Result<B::GlobalGpuBuffer, TreeRoundsError<B>> {
            let mut target =
                command_buffer.context().create_buffer_gpu(source.size()).map_err(TreeRoundsError::Backend)?;
            command_buffer.encode_copy(source, &mut target);
            Ok(target)
        };
        Ok(EncodedTree {
            packed_tree: readback(&packed_tree)?,
            frontier: readback(&frontier)?,
        })
    }

    fn encode_root(
        &self,
        root_token: impl BufferRef<B>,
        shape: &TreeRoundsShape,
        command_buffer: &mut B::Encoder,
    ) -> Result<RoundsState<B>, B::Error> {
        let slots = shape.slot_count();
        let nodes = shape.expand_per_round;
        let word_bytes = DataType::U32.size_in_bytes();
        assert_eq!(root_token.size(), word_bytes, "root token must be a single u32");
        let mut root = command_buffer.allocate_constant_from_slice(&[0u32, 1u32])?;
        command_buffer.encode_copy(root_token, root.subrange_mut(..word_bytes));

        let mut words = |shape: &[u32]| command_buffer.allocate_scratch_for_shape(shape, DataType::U32);
        let mut state: RoundsState<B> = RoundsState {
            packed_tree: words(&[TreeIdx::COUNT as u32, slots])?,
            frontier: words(&[FrontierIdx::COUNT as u32, slots * shape.expand_width])?,
            slot_ancestors: words(&[slots, self.max_depth])?,
            node_token_ids: words(&[nodes])?,
            node_metadata: words(&[MetadataIdx::COUNT as u32, nodes])?,
            node_ancestor_indices: words(&[nodes, self.max_depth])?,
            node_valid: words(&[nodes])?,
            node_candidate_ids: words(&[nodes, self.candidate_pool_size])?,
            node_candidate_logits: command_buffer
                .allocate_scratch_for_shape(&[nodes, self.candidate_pool_size], DataType::F32)?,
        };
        for buffer in [
            &mut state.packed_tree,
            &mut state.frontier,
            &mut state.node_token_ids,
            &mut state.node_metadata,
            &mut state.node_ancestor_indices,
            &mut state.node_valid,
        ] {
            command_buffer.encode_fill(buffer, 0);
        }

        let field_bytes = size_for_shape(&[slots], DataType::U32);
        let parents = TreeIdx::ParentSlot as usize * field_bytes;
        // FRONTIER_NO_WINNER
        command_buffer.encode_fill(state.packed_tree.subrange_mut(parents..parents + field_bytes), 0xff);
        let valid = TreeIdx::Valid as usize * field_bytes;
        let token = root.subrange(..word_bytes);
        let one = root.subrange(word_bytes..);
        command_buffer.encode_copy(token, state.packed_tree.subrange_mut(..word_bytes));
        command_buffer.encode_copy(one, state.packed_tree.subrange_mut(valid..valid + word_bytes));
        command_buffer.encode_copy(token, state.node_token_ids.subrange_mut(..word_bytes));
        command_buffer.encode_copy(one, state.node_valid.subrange_mut(..word_bytes));
        Ok(state)
    }

    fn encode_round<Error: From<TreeRoundsError<B>>>(
        &self,
        state: &mut RoundsState<B>,
        candidates: &DraftCandidates<B>,
        depth_seeds: impl BufferRef<B>,
        shape: &TreeRoundsShape,
        first_slot: u32,
        count: u32,
        mut head: Option<&mut (&ConfidenceHead<B>, ConfidenceHeadStep<B>)>,
        residuals: &mut impl FnMut(RoundNodes<'_, B>, &mut B::Encoder) -> Result<B::ScratchBuffer, Error>,
        command_buffer: &mut B::Encoder,
    ) -> Result<(), Error> {
        let slots = shape.slot_count();
        let frontier_capacity = slots * shape.expand_width;
        let fuse_select = shape.expand_per_round <= 4 && shape.prune_noise_scale.is_none() && head.is_none();
        if first_slot > 0 && !fuse_select {
            self.frontier_select.encode(
                None::<&B::ScratchBuffer>,
                None::<&B::ScratchBuffer>,
                &mut state.frontier,
                &mut state.packed_tree,
                Some(&mut state.slot_ancestors),
                Some(&mut state.node_token_ids),
                &mut state.node_metadata,
                Some(&mut state.node_ancestor_indices),
                &mut state.node_valid,
                &candidates.ids,
                &candidates.logits,
                &mut state.node_candidate_ids,
                &mut state.node_candidate_logits,
                0,
                0,
                self.candidate_pool_size,
                shape.expand_width,
                shape.vocab_size,
                frontier_capacity,
                slots,
                count,
                first_slot,
                self.max_depth,
                shape.max_depth - 1,
                shape.dflash_depth - 1,
                shape.noise_scale,
                None,
                command_buffer,
            );
        }
        if let Some((head, step)) = head.as_deref_mut() {
            head.encode_rows(step, &state.node_metadata, &state.node_valid, command_buffer);
        }

        let residual_logits = residuals(
            RoundNodes {
                count,
                token_ids: &state.node_token_ids,
                metadata: &state.node_metadata,
                ancestor_indices: &state.node_ancestor_indices,
                candidate_ids: if first_slot == 0 {
                    &candidates.ids
                } else {
                    &state.node_candidate_ids
                },
            },
            command_buffer,
        )?;

        let next_slot = first_slot + count;
        let fuse_next = fuse_select && next_slot < slots;
        let select = if fuse_next {
            &self.expand_select
        } else if shape.prune_noise_scale.is_some() {
            &self.top_children_with_prune_noise
        } else {
            &self.top_children
        };
        select.encode(
            Some(&residual_logits),
            Some(depth_seeds),
            &mut state.frontier,
            &mut state.packed_tree,
            fuse_next.then_some(&mut state.slot_ancestors),
            fuse_next.then_some(&mut state.node_token_ids),
            &mut state.node_metadata,
            fuse_next.then_some(&mut state.node_ancestor_indices),
            &mut state.node_valid,
            &candidates.ids,
            &candidates.logits,
            &mut state.node_candidate_ids,
            &mut state.node_candidate_logits,
            count,
            u32::from(first_slot == 0),
            self.candidate_pool_size,
            shape.expand_width,
            shape.vocab_size,
            frontier_capacity,
            slots,
            if fuse_next {
                shape.expand_per_round
            } else {
                0
            },
            next_slot,
            self.max_depth,
            shape.max_depth - 1,
            shape.dflash_depth - 1,
            shape.noise_scale,
            shape.prune_noise_scale,
            command_buffer,
        );
        if let Some((head, step)) = head {
            head.encode_round(
                step,
                &residual_logits,
                &candidates.logits,
                &candidates.ids,
                &mut state.packed_tree,
                &mut state.frontier,
                count,
                next_slot >= slots,
                command_buffer,
            );
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "../../../unit/encodable_block/draft/tree_rounds_test.rs"]
mod tests;
