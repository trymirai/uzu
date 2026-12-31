mod tree_builder;

use std::{
    collections::HashMap,
    io,
    mem::size_of,
    path::{Path, PathBuf},
    sync::Arc,
};

use derive_more::Debug;
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use crate::encodable_block::draft::common::DraftState;
use crate::{
    backends::common::{
        Backend, CommandBufferEncoding, Context, Kernels, Subbuffer,
        gpu_types::{trie::TrieNode as GpuTrieNode, weaver::CANDIDATES_MAX},
        kernel::{LinearizeChainKernel, LinearizeTreeKernel, radix_top_k_small::RadixTopKSmall},
    },
    config::{dflash::DFlashTargetFeatureSource, speculator::AnySpeculatorConfig},
    data_type::DataType,
    encodable_block::{
        batch_topology::BatchTopology,
        candidate_selector::{CandidateSelectorEncodeError, CandidateSelectorNewError},
        confidence_head::ConfidenceHeadError,
        draft::{
            candidates::DraftCandidates,
            common::{DraftEncodeError, DraftModel, DraftNewError, DraftOutput},
            dflare::DFlare,
            dflash::DFlash,
        },
        embedding::Embedding,
        sampling::{PRng, SamplingMethod},
        transformer::HiddenCapture,
        weaver::{WeaverEncodeError, WeaverNewError},
    },
    safetensors::{ParameterLoader, ParameterLoaderError},
    speculators::dflash_tfm::tree_builder::{ProposalInputs, ProposalSource, TreeBuilder},
    utils::file,
};

#[derive(Debug, Error)]
pub enum DFlashTreeError<B: Backend> {
    #[error("backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("DFlash draft error: {0}")]
    DFlash(#[from] DraftEncodeError<B>),
    #[error("Weaver error: {0}")]
    Weaver(#[from] WeaverEncodeError<B>),
    #[error("candidate selector error: {0}")]
    CandidateSelector(#[from] CandidateSelectorEncodeError<B>),
    #[error("invalid tree shape: {0}")]
    InvalidTreeShape(String),
    #[error("tree construction method {0:?} needs an adapter the speculator doesn't have")]
    MissingAdapter(DFlashTfmTreeConstructionMethod),
}

#[derive(Debug, Error)]
pub enum DFlashSpeculatorLoadError<B: Backend> {
    #[error("backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("I/O error: {0}")]
    IO(#[from] io::Error),
    #[error("Serde error: {0}")]
    Serde(#[from] serde_json::Error),
    #[error("Invalide shape override: {0}")]
    InvalidShapeOverride(#[source] serde_json::Error),
    #[error("ParameterLoader error: {0}")]
    ParameterLoader(#[from] ParameterLoaderError<B>),
    #[error("DFlash error: {0}")]
    DFlash(#[from] DraftNewError<B>),
    #[error("Weaver error: {0}")]
    Weaver(#[from] WeaverNewError<B>),
    #[error("candidate selector error: {0}")]
    CandidateSelector(#[from] CandidateSelectorNewError<B>),
    #[error("confidence head error: {0}")]
    ConfidenceHead(#[from] ConfidenceHeadError<B>),
    #[error("a confidence head needs a Weaver adapter")]
    ConfidenceHeadWithoutWeaver,
    #[error("candidate_pool_size must fit the vocabulary and be in 1..={max}, got {0}", max = CANDIDATES_MAX)]
    InvalidCandidatePoolSize(u32),
    #[error("tree shape error: {0}")]
    TreeShape(#[from] DFlashTreeError<B>),
    #[error(
        "draft model dim {draft_model_dim} and vocabulary {draft_vocab_size} don't fit the target's {target_model_dim} and {target_vocab_size}"
    )]
    TargetMismatch {
        draft_model_dim: u32,
        draft_vocab_size: u32,
        target_model_dim: u32,
        target_vocab_size: u32,
    },
    #[error("DFlare target layers {target_layer_ids:?} must end with the final output {}", num_target_layers - 1)]
    DFlareTapsMissOutput {
        target_layer_ids: Box<[u32]>,
        num_target_layers: u32,
    },
}

#[derive(Serialize, Deserialize, PartialEq, Debug, Clone)]
#[serde(tag = "type")]
pub enum DFlashTfmTreeConstructionMethod {
    Argmax,
    Selector {
        noise_sigma: f32,
    },
    Weaver {
        rounds: u32,
        expand_per_round: u32,
        expand_width: u32,
        #[serde(default = "default_prune_sigma")]
        prune_sigma: Option<f32>,
    },
}

fn default_prune_sigma() -> Option<f32> {
    Some(1.5)
}

#[derive(Serialize, Deserialize, PartialEq, Debug, Clone)]
pub struct DFlashTfmTreeShape {
    pub tree_budget: u32,
    pub max_tree_depth: u32,
    pub dflash_depth_override: Option<u32>,
    pub construction_method: DFlashTfmTreeConstructionMethod,
}

pub struct TreeProposal<B: Backend> {
    pub topology: BatchTopology<B>,
    pub token_ids: B::GlobalGpuBuffer,
    /// Present iff sampling is stochastic.
    pub seeds: Option<B::GlobalGpuBuffer>,
}

/// A draft whose tree is still to be proposed.
pub struct TreeDraft<B: Backend> {
    dflash_output: DraftOutput<B>,
    root_position: u32,
    candidates: Option<DraftCandidates<B>>,
}

impl<B: Backend> TreeDraft<B> {
    pub async fn guess(
        &self,
        context: &B::Context,
        root: u32,
        budget: usize,
    ) -> Result<Option<(Vec<u32>, Vec<i32>)>, B::Error> {
        let Some(candidates) = &self.candidates else {
            return Ok(None);
        };
        candidates.guess(context, root, budget).await.map(Some)
    }
}

pub struct DFlashTfmSpeculator<B: Backend> {
    context: Arc<B::Context>,
    draft: DraftModel<B>,
    builder: Box<dyn TreeBuilder<B>>,
    top_k: <B::Kernels as Kernels<B>>::RadixTopKSmall,
    dflash_depth: u32,
    tree_budget: u32,
    linearize_chain: [<B::Kernels as Kernels<B>>::LinearizeChainKernel; 2],
    linearize_tree: [<B::Kernels as Kernels<B>>::LinearizeTreeKernel; 2],
}

pub struct ResolvedDFlashTfmSpeculator {
    model_path: PathBuf,
    config: AnySpeculatorConfig,
    shape: DFlashTfmTreeShape,
}

impl ResolvedDFlashTfmSpeculator {
    pub fn hidden_capture(&self) -> HiddenCapture<'_> {
        match &self.config {
            AnySpeculatorConfig::DFlashSpeculatorConfig(config) => {
                let draft = &config.draft_config;
                match draft.target_feature_source {
                    DFlashTargetFeatureSource::LayerOutput => HiddenCapture::LayerOutput(&draft.target_layer_ids),
                    DFlashTargetFeatureSource::GrRead => HiddenCapture::MixerInput(&draft.target_layer_ids),
                }
            },
            AnySpeculatorConfig::DFlareSpeculatorConfig(config) => {
                HiddenCapture::LayerOutput(&config.draft_config.target_layer_ids)
            },
        }
    }

    pub fn tree_budget(&self) -> u32 {
        self.shape.tree_budget
    }
}

impl<B: Backend> DFlashTfmSpeculator<B> {
    /// Resolves the speculator before loading its weights. `UZU_TFM_SHAPE` can supply the shape as JSON
    /// or disable speculation with `null`. When unset, the device entry in `shapes.json` takes priority over `default`.
    pub async fn resolve(
        model_path: &Path,
        context: &B::Context,
    ) -> Result<Option<ResolvedDFlashTfmSpeculator>, DFlashSpeculatorLoadError<B>> {
        let shape = if let Some(value) = std::env::var_os("UZU_TFM_SHAPE") {
            serde_json::from_slice(value.as_encoded_bytes()).map_err(DFlashSpeculatorLoadError::InvalidShapeOverride)?
        } else {
            let mut shapes: HashMap<String, DFlashTfmTreeShape> =
                serde_json::from_slice(&file::read(model_path.join("shapes.json")).await?)?;
            context.device_name().and_then(|device| shapes.remove(device)).or_else(|| shapes.remove("default"))
        };
        let Some(shape) = shape else {
            return Ok(None);
        };

        let config = serde_json::from_slice(&file::read(model_path.join("config.json")).await?)?;
        if let AnySpeculatorConfig::DFlareSpeculatorConfig(config) = &config {
            let draft_config = &config.draft_config;
            if draft_config.target_layer_ids.last() != Some(&(draft_config.num_target_layers - 1)) {
                return Err(DFlashSpeculatorLoadError::DFlareTapsMissOutput {
                    target_layer_ids: draft_config.target_layer_ids.clone(),
                    num_target_layers: draft_config.num_target_layers,
                });
            }
        }

        Ok(Some(ResolvedDFlashTfmSpeculator {
            model_path: model_path.to_path_buf(),
            config,
            shape,
        }))
    }

    pub async fn load(
        resolved: ResolvedDFlashTfmSpeculator,
        target_embedding: &Embedding<B>,
        context: Arc<B::Context>,
    ) -> Result<Self, DFlashSpeculatorLoadError<B>> {
        let ResolvedDFlashTfmSpeculator {
            model_path,
            config,
            shape,
        } = resolved;

        let data_type = DataType::BF16;

        let weight_loader = ParameterLoader::new(model_path.join("model.safetensors"), &*context).await?;
        let speculator_tree = weight_loader.tree();
        let draft_tree = speculator_tree.subtree("draft_model");
        let readout_input_hadamard_factors = target_embedding.readout_input_hadamard_factors();

        let draft = match &config {
            AnySpeculatorConfig::DFlashSpeculatorConfig(config) => {
                let variant = Box::new(DFlash::new(data_type, &config.draft_config, &draft_tree, &*context).await?);
                DraftModel::new(
                    variant,
                    &config.draft_config,
                    data_type,
                    readout_input_hadamard_factors,
                    &draft_tree,
                    &*context,
                )
                .await?
            },
            AnySpeculatorConfig::DFlareSpeculatorConfig(config) => {
                let variant = Box::new(DFlare::new(data_type, &config.draft_config, &draft_tree, &*context).await?);
                DraftModel::new(
                    variant,
                    &config.draft_config,
                    data_type,
                    readout_input_hadamard_factors,
                    &draft_tree,
                    &*context,
                )
                .await?
            },
        };
        let draft_vocab_size = draft.vocab_size();
        if draft.model_dim() != target_embedding.model_dim() || draft_vocab_size > target_embedding.vocab_size() {
            return Err(DFlashSpeculatorLoadError::TargetMismatch {
                draft_model_dim: draft.model_dim(),
                draft_vocab_size,
                target_model_dim: target_embedding.model_dim(),
                target_vocab_size: target_embedding.vocab_size(),
            });
        }
        let tree_budget = shape.tree_budget;
        let dflash_depth = shape.draft_depth(draft.block_size())?;
        let builder = <dyn TreeBuilder<B>>::load(
            &config,
            shape,
            &draft,
            dflash_depth,
            target_embedding,
            &speculator_tree,
            &context,
        )
        .await?;
        weight_loader.assert_all_tensors_read()?;

        let top_k =
            <B::Kernels as Kernels<B>>::RadixTopKSmall::new(&*context).map_err(DFlashSpeculatorLoadError::Backend)?;
        let linearize_chain = [
            <B::Kernels as Kernels<B>>::LinearizeChainKernel::new(&*context, false)
                .map_err(DFlashSpeculatorLoadError::Backend)?,
            <B::Kernels as Kernels<B>>::LinearizeChainKernel::new(&*context, true)
                .map_err(DFlashSpeculatorLoadError::Backend)?,
        ];
        let slots_per_thread = builder.tree_and_frontier_slots().div_ceil(256).max(1);
        let linearize_tree = [
            <B::Kernels as Kernels<B>>::LinearizeTreeKernel::new(&*context, false, slots_per_thread)
                .map_err(DFlashSpeculatorLoadError::Backend)?,
            <B::Kernels as Kernels<B>>::LinearizeTreeKernel::new(&*context, true, slots_per_thread)
                .map_err(DFlashSpeculatorLoadError::Backend)?,
        ];

        Ok(Self {
            context,
            draft,
            builder,
            top_k,
            dflash_depth,
            tree_budget,
            linearize_chain,
            linearize_tree,
        })
    }

    pub fn max_context_length(&self) -> u32 {
        self.draft.max_context_length()
    }

    pub fn empty_state(
        &self,
        context_capacity: u32,
    ) -> Result<DraftState<B>, B::Error> {
        self.draft.empty_state(context_capacity, &self.context)
    }

    pub fn encode_accept(
        &self,
        state: &mut DraftState<B>,
        target_features: &[B::ScratchBuffer],
        accepted_indices: &[u32],
        prefill_end: Option<u32>,
        command_buffer: &mut B::Encoder,
    ) -> Result<(), DFlashTreeError<B>> {
        self.draft
            .encode_accept(target_features, accepted_indices, prefill_end, state, command_buffer)
            .map_err(DFlashTreeError::DFlash)
    }

    // Ranked trees never exceed the draft depth. Only Weaver rounds can still need clipping.
    pub fn can_draft(
        &self,
        remaining_context: Option<u32>,
    ) -> bool {
        remaining_context.is_none_or(|remaining| remaining >= self.dflash_depth)
    }

    pub fn encode_draft(
        &self,
        state: &mut DraftState<B>,
        target_output_token: Subbuffer<'_, B::GlobalGpuBuffer, false>,
        target_embedding: &Embedding<B>,
        command_buffer: &mut B::Encoder,
    ) -> Result<TreeDraft<B>, DFlashTreeError<B>> {
        let dflash_depth = self.dflash_depth;
        let root_position = state.context_length();
        let dflash_output =
            self.draft.encode_draft(target_embedding, target_output_token, dflash_depth, state, command_buffer)?;
        let candidates = self
            .builder
            .candidate_pool_size()
            .map(|pool_size| {
                DraftCandidates::encode(
                    &self.top_k,
                    &dflash_output.logits,
                    dflash_depth - 1,
                    self.draft.vocab_size(),
                    pool_size,
                    command_buffer,
                )
            })
            .transpose()
            .map_err(DFlashTreeError::Backend)?;

        Ok(TreeDraft {
            dflash_output,
            root_position,
            candidates,
        })
    }

    pub fn propose_tree(
        &self,
        draft: &TreeDraft<B>,
        target_output_norm: Subbuffer<'_, B::ScratchBuffer, false>,
        target_output_token: Subbuffer<'_, B::GlobalGpuBuffer, false>,
        target_embedding: &Embedding<B>,
        remaining_context: Option<u32>,
        sampling_method: &SamplingMethod,
        prng: &PRng,
        command_buffer: &mut B::Encoder,
    ) -> Result<TreeProposal<B>, DFlashTreeError<B>> {
        let source = self.builder.encode_proposal(
            ProposalInputs {
                draft,
                target_output_norm,
                target_output_token,
                target_embedding,
                remaining_context,
                sampling_method,
                prng,
            },
            command_buffer,
        )?;
        let root_position = draft.root_position;

        let budget = self.tree_budget;
        let context = &*self.context;
        let word_bytes = size_of::<u32>();
        let mut nodes =
            context.create_buffer_gpu(budget as usize * size_of::<GpuTrieNode>()).map_err(DFlashTreeError::Backend)?;
        let mut token_ids =
            context.create_buffer_gpu(budget as usize * word_bytes).map_err(DFlashTreeError::Backend)?;
        let with_seeds = matches!(sampling_method, SamplingMethod::Stochastic { .. });
        let mut seeds = if with_seeds {
            Some(context.create_buffer_gpu(budget as usize * size_of::<u64>()).map_err(DFlashTreeError::Backend)?)
        } else {
            None
        };

        let prng_seed = prng.seed();
        match &source {
            ProposalSource::Argmax {
                sampled,
                chain_length,
            } => {
                self.linearize_chain[usize::from(with_seeds)].encode(
                    sampled,
                    target_output_token,
                    &mut nodes,
                    &mut token_ids,
                    seeds.as_mut(),
                    *chain_length,
                    budget,
                    prng_seed,
                    root_position,
                    command_buffer,
                );
            },
            ProposalSource::Tree {
                packed_tree,
                frontier,
                tree_slot_count,
                frontier_capacity,
                max_depth,
            } => {
                // The linearize kernel's scratch: one selection-state word per
                // tree slot, then the DFS emission stack.
                let total_slots = (*tree_slot_count + *frontier_capacity) as usize;
                let mut stack = command_buffer
                    .allocate_scratch((total_slots + 3 * (*max_depth as usize + 2)) * word_bytes)
                    .map_err(DFlashTreeError::Backend)?;
                self.linearize_tree[usize::from(with_seeds)].encode(
                    packed_tree,
                    frontier.as_ref().unwrap_or(packed_tree),
                    &mut nodes,
                    &mut token_ids,
                    seeds.as_mut(),
                    &mut stack,
                    *tree_slot_count,
                    *frontier_capacity,
                    budget,
                    prng_seed,
                    root_position,
                    command_buffer,
                );
            },
        }

        let is_flat = matches!(source, ProposalSource::Argmax { .. });

        Ok(TreeProposal {
            topology: BatchTopology::trie(nodes, budget, is_flat),
            token_ids,
            seeds,
        })
    }
}

#[cfg(test)]
#[path = "../../unit/speculators/dflash_tfm_test.rs"]
mod tests;
