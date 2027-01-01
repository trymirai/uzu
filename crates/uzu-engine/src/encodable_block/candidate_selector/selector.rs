use std::sync::Arc;

use crate::{
    backends::common::{
        Backend, Buffer, BufferRef, CommandBufferEncoding, Context, Kernels,
        gpu_types::weaver::{FRONTIER_MAX_SLOTS, TreeIdx},
        kernel::{CandidateSelectorResidualsKernel, SelectCandidateTreeKernel},
    },
    config::candidate_selector::CandidateSelectorConfig,
    data_type::DataType,
    encodable_block::{
        candidate_selector::{CandidateSelectorEncodeError, CandidateSelectorNewError},
        confidence_head::ConfidenceHead,
        draft::{
            candidates::DraftCandidates,
            common::DATA_TYPE,
            hidden_unrotation::HiddenUnrotation,
            tree_rounds::{EncodedTree, RoundNodes, TreeRounds, TreeRoundsShape},
        },
        linear::Linear,
    },
    safetensors::ParameterTree,
    utils::size_for_shape::size_for_shape,
};

pub struct CandidateSelector<B: Backend> {
    hidden_projection: Box<dyn Linear<B>>,
    predecessor_codebook: B::GlobalGpuBuffer,
    successor_codebook: B::GlobalGpuBuffer,
    hidden_unrotation: Option<HiddenUnrotation<B>>,
    select_tree: <B::Kernels as Kernels<B>>::SelectCandidateTreeKernel,
    residuals: <B::Kernels as Kernels<B>>::CandidateSelectorResidualsKernel,
    rounds: TreeRounds<B>,
    config: CandidateSelectorConfig,
}

impl<B: Backend> CandidateSelector<B> {
    pub async fn new(
        target_model_dim: u32,
        target_vocab_size: u32,
        max_depth: u32,
        config: &CandidateSelectorConfig,
        readout_input_hadamard_factors: Option<Arc<B::GlobalGpuBuffer>>,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, CandidateSelectorNewError<B>> {
        let CandidateSelectorConfig {
            model_dim,
            vocab_size,
            rank,
            ..
        } = *config;
        if (model_dim, vocab_size) != (target_model_dim, target_vocab_size) {
            return Err(CandidateSelectorNewError::TargetMismatch {
                model_dim,
                vocab_size,
                target_model_dim,
                target_vocab_size,
            });
        }
        let codebook_shape = [vocab_size, rank];
        Ok(Self {
            hidden_projection: <dyn Linear<B>>::new(
                model_dim,
                rank,
                DATA_TYPE,
                false,
                &parameter_tree.subtree("hidden_projection"),
                context,
            )
            .await?,
            predecessor_codebook: parameter_tree
                .read_buffer("predecessor_codebook", &codebook_shape, DATA_TYPE)
                .await?,
            successor_codebook: parameter_tree.read_buffer("successor_codebook", &codebook_shape, DATA_TYPE).await?,
            hidden_unrotation: readout_input_hadamard_factors
                .map(|factors| HiddenUnrotation::new(factors, context))
                .transpose()
                .map_err(CandidateSelectorNewError::Backend)?,
            select_tree: <B::Kernels as Kernels<B>>::SelectCandidateTreeKernel::new(context)
                .map_err(CandidateSelectorNewError::Backend)?,
            residuals: <B::Kernels as Kernels<B>>::CandidateSelectorResidualsKernel::new(context)
                .map_err(CandidateSelectorNewError::Backend)?,
            rounds: TreeRounds::new(max_depth, config.candidate_pool_size, context)
                .map_err(CandidateSelectorNewError::Backend)?,
            config: config.clone(),
        })
    }

    pub fn candidate_pool_size(&self) -> u32 {
        self.config.candidate_pool_size
    }

    /// The deepest node's edges to the root.
    pub fn max_depth(&self) -> u32 {
        self.rounds.max_depth()
    }

    pub fn max_tree_slots(&self) -> u32 {
        FRONTIER_MAX_SLOTS / self.config.candidate_pool_size
    }

    pub fn encode_tree(
        &self,
        draft_hidden: impl BufferRef<B>,
        candidates: &DraftCandidates<B>,
        root_token: impl BufferRef<B>,
        depth_seeds: &[u64],
        tree_slot_count: u32,
        noise_scale: f32,
        command_buffer: &mut B::Encoder,
    ) -> Result<B::GlobalGpuBuffer, CandidateSelectorEncodeError<B>> {
        let command_buffer = &mut *command_buffer.debug_group("candidate selector");
        let depth_count = depth_seeds.len() as u32;
        assert!(tree_slot_count <= self.max_tree_slots(), "selector tree is too large");
        let hidden = self.encode_unrotated(draft_hidden, depth_count + 1, command_buffer)?;
        let projected = self.encode_projection(&hidden, depth_count, command_buffer)?;

        let depth_seeds =
            command_buffer.allocate_constant_from_slice(depth_seeds).map_err(CandidateSelectorEncodeError::Backend)?;
        let mut packed_tree = command_buffer
            .context()
            .create_buffer_gpu(size_for_shape(&[TreeIdx::COUNT as u32, tree_slot_count], DataType::U32))
            .map_err(CandidateSelectorEncodeError::Backend)?;
        self.select_tree.encode(
            &projected,
            &self.predecessor_codebook,
            &self.successor_codebook,
            &candidates.ids,
            &candidates.logits,
            root_token,
            &depth_seeds,
            &mut packed_tree,
            tree_slot_count,
            depth_count,
            self.config.candidate_pool_size,
            self.config.rank,
            self.config.vocab_size,
            noise_scale,
            command_buffer,
        );
        Ok(packed_tree)
    }

    /// The best tree of a fixed number of rounds, its edges weighed by `confidence_head` if there is one.
    pub fn encode_rounds(
        &self,
        draft_hidden: impl BufferRef<B>,
        candidates: &DraftCandidates<B>,
        root_token: impl BufferRef<B>,
        depth_seeds: &[u64],
        shape: &TreeRoundsShape,
        confidence_head: Option<&ConfidenceHead<B>>,
        command_buffer: &mut B::Encoder,
    ) -> Result<EncodedTree<B>, CandidateSelectorEncodeError<B>> {
        let command_buffer = &mut *command_buffer.debug_group("candidate selector rounds");
        self.rounds.validate(shape, depth_seeds)?;
        let hidden = self.encode_unrotated(draft_hidden, shape.dflash_depth, command_buffer)?;
        let projected = self.encode_projection(&hidden, shape.dflash_depth - 1, command_buffer)?;
        self.rounds.encode(
            &hidden,
            candidates,
            depth_seeds,
            root_token,
            shape,
            confidence_head,
            |nodes, command_buffer| self.encode_residuals(nodes, &projected, command_buffer),
            command_buffer,
        )
    }

    fn encode_residuals(
        &self,
        nodes: RoundNodes<'_, B>,
        projected_hidden: impl BufferRef<B>,
        command_buffer: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, CandidateSelectorEncodeError<B>> {
        let candidates = self.config.candidate_pool_size;
        let mut residual_logits = command_buffer
            .allocate_scratch_for_shape(&[nodes.count, candidates], DATA_TYPE)
            .map_err(CandidateSelectorEncodeError::Backend)?;
        self.residuals.encode(
            projected_hidden,
            &self.predecessor_codebook,
            &self.successor_codebook,
            nodes.token_ids,
            nodes.metadata,
            nodes.candidate_ids,
            &mut residual_logits,
            nodes.count,
            candidates,
            self.config.rank,
            command_buffer,
        );
        Ok(residual_logits)
    }

    /// The first `rows` draft rows in the target's own basis.
    fn encode_unrotated(
        &self,
        draft_hidden: impl BufferRef<B>,
        rows: u32,
        command_buffer: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, CandidateSelectorEncodeError<B>> {
        let model_dim = self.config.model_dim;
        let mut hidden = command_buffer
            .allocate_scratch_for_shape(&[rows, model_dim], DATA_TYPE)
            .map_err(CandidateSelectorEncodeError::Backend)?;
        command_buffer.encode_copy(draft_hidden.subrange(..hidden.size()), &mut hidden);
        if let Some(unrotation) = &self.hidden_unrotation {
            unrotation.encode(&mut hidden, rows, model_dim, command_buffer);
        }
        Ok(hidden)
    }

    /// The selector's projection of the lookahead rows, which follow the root's.
    fn encode_projection(
        &self,
        hidden: &B::ScratchBuffer,
        depth_count: u32,
        command_buffer: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, CandidateSelectorEncodeError<B>> {
        let row_bytes = size_for_shape(&[self.config.model_dim], DATA_TYPE);
        let mut lookahead = command_buffer
            .allocate_scratch_for_shape(&[depth_count, self.config.model_dim], DATA_TYPE)
            .map_err(CandidateSelectorEncodeError::Backend)?;
        command_buffer.encode_copy(hidden.subrange(row_bytes..), &mut lookahead);
        Ok(self.hidden_projection.encode(lookahead, depth_count, command_buffer)?)
    }
}
