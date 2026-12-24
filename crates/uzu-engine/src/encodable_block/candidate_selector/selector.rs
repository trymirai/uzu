use std::sync::Arc;

use crate::{
    backends::common::{
        Backend, BufferRef, CommandBufferEncoding, Context, Kernels,
        gpu_types::weaver::{CANDIDATES_MAX, FRONTIER_MAX_SLOTS, TreeIdx},
        kernel::{SelectCandidateTreeKernel, radix_top_k_small::RadixTopKSmall},
    },
    config::candidate_selector::CandidateSelectorConfig,
    data_type::DataType,
    encodable_block::{
        candidate_selector::{CandidateSelectorEncodeError, CandidateSelectorNewError},
        draft::{candidates::DraftCandidates, common::DATA_TYPE, hidden_unrotation::HiddenUnrotation},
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
    top_k: <B::Kernels as Kernels<B>>::RadixTopKSmall,
    select_tree: <B::Kernels as Kernels<B>>::SelectCandidateTreeKernel,
    config: CandidateSelectorConfig,
}

impl<B: Backend> CandidateSelector<B> {
    pub async fn new(
        draft_model_dim: u32,
        draft_vocab_size: u32,
        config: &CandidateSelectorConfig,
        readout_input_hadamard_factors: Option<Arc<B::GlobalGpuBuffer>>,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, CandidateSelectorNewError<B>> {
        let CandidateSelectorConfig {
            model_dim,
            vocab_size,
            rank,
            candidate_pool_size,
            ..
        } = *config;
        if (model_dim, vocab_size) != (draft_model_dim, draft_vocab_size) {
            return Err(CandidateSelectorNewError::DraftMismatch {
                model_dim,
                vocab_size,
                draft_model_dim,
                draft_vocab_size,
            });
        }
        if !(1..=CANDIDATES_MAX.min(vocab_size)).contains(&candidate_pool_size) {
            return Err(CandidateSelectorNewError::InvalidCandidatePoolSize(candidate_pool_size));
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
            top_k: <B::Kernels as Kernels<B>>::RadixTopKSmall::new(context)
                .map_err(CandidateSelectorNewError::Backend)?,
            select_tree: <B::Kernels as Kernels<B>>::SelectCandidateTreeKernel::new(context)
                .map_err(CandidateSelectorNewError::Backend)?,
            config: config.clone(),
        })
    }

    pub fn max_tree_slots(&self) -> u32 {
        FRONTIER_MAX_SLOTS / self.config.candidate_pool_size
    }

    pub fn encode_candidates(
        &self,
        logits: impl BufferRef<B>,
        rows: u32,
        command_buffer: &mut B::Encoder,
    ) -> Result<DraftCandidates<B>, B::Error> {
        DraftCandidates::encode(
            &self.top_k,
            logits,
            rows,
            self.config.vocab_size,
            self.config.candidate_pool_size,
            command_buffer,
        )
    }

    pub fn encode_tree(
        &self,
        draft_hidden: impl BufferRef<B>,
        candidates: &DraftCandidates<B>,
        root_token: impl BufferRef<B>,
        depth_seeds: &[u64],
        tree_slot_count: u32,
        noise_scale: f32,
        noise_vocab_size: u32,
        command_buffer: &mut B::Encoder,
    ) -> Result<B::GlobalGpuBuffer, CandidateSelectorEncodeError<B>> {
        let command_buffer = &mut *command_buffer.debug_group("candidate selector");
        let depth_count = depth_seeds.len() as u32;
        assert!(tree_slot_count <= self.max_tree_slots(), "selector tree is too large");
        let model_dim = self.config.model_dim;

        let row_bytes = size_for_shape(&[model_dim], DATA_TYPE);
        let mut hidden = command_buffer
            .allocate_scratch_for_shape(&[depth_count, model_dim], DATA_TYPE)
            .map_err(CandidateSelectorEncodeError::Backend)?;
        command_buffer.encode_copy(draft_hidden.subrange(row_bytes..(depth_seeds.len() + 1) * row_bytes), &mut hidden);
        if let Some(unrotation) = &self.hidden_unrotation {
            unrotation.encode(&mut hidden, depth_count, model_dim, command_buffer);
        }
        let projected = self.hidden_projection.encode(hidden, depth_count, command_buffer)?;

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
            noise_vocab_size,
            noise_scale,
            command_buffer,
        );
        Ok(packed_tree)
    }
}
