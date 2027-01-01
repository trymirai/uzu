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
        Backend, BufferRef, CommandBufferEncoding, Context, Kernels,
        gpu_types::{trie::TrieNode as GpuTrieNode, weaver::CANDIDATES_MAX},
        kernel::{LinearizeChainKernel, LinearizeTreeKernel, radix_top_k_small::RadixTopKSmall},
    },
    config::{AnyDraftAdapterConfig, dflash::DFlashTargetFeatureSource, speculator::AnySpeculatorConfig},
    data_type::DataType,
    encodable_block::{
        batch_topology::BatchTopology,
        candidate_selector::{CandidateSelector, CandidateSelectorEncodeError, CandidateSelectorNewError},
        confidence_head::{ConfidenceHead, ConfidenceHeadError},
        draft::{
            candidates::DraftCandidates,
            common::{DraftEncodeError, DraftModel, DraftNewError, DraftOutput, DraftVariant},
            dflare::DFlare,
            dflash::DFlash,
            tree_rounds::{EncodedTree, TreeRoundsShape},
        },
        embedding::Embedding,
        sampling::{PRng, Sampling, SamplingMethod},
        transformer::HiddenCapture,
        weaver::{Weaver, WeaverEncodeError, WeaverNewError},
    },
    safetensors::{ParameterLoader, ParameterLoaderError},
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
    #[error("a confidence head needs a Weaver or a candidate selector")]
    ConfidenceHeadWithoutAdapter,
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
    dflash_depth: u32,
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

enum ProposalSource<B: Backend> {
    Argmax {
        sampled: B::GlobalGpuBuffer,
        chain_length: u32,
    },
    Tree {
        packed_tree: B::GlobalGpuBuffer,
        frontier: Option<B::GlobalGpuBuffer>,
        tree_slot_count: u32,
        frontier_capacity: u32,
    },
}

enum TreeAdapter<B: Backend> {
    Weaver(Weaver<B>),
    Selector(CandidateSelector<B>),
}

impl<B: Backend> TreeAdapter<B> {
    fn candidate_pool_size(&self) -> u32 {
        match self {
            Self::Weaver(weaver) => weaver.candidate_pool_size(),
            Self::Selector(selector) => selector.candidate_pool_size(),
        }
    }

    /// The deepest node's edges to the root.
    fn max_depth(&self) -> u32 {
        match self {
            Self::Weaver(weaver) => weaver.max_depth(),
            Self::Selector(selector) => selector.max_depth(),
        }
    }
}

pub struct DFlashTfmSpeculator<B: Backend> {
    context: Arc<B::Context>,
    draft: DraftModel<B>,
    adapter: Option<TreeAdapter<B>>,
    top_k: <B::Kernels as Kernels<B>>::RadixTopKSmall,
    confidence_head: Option<ConfidenceHead<B>>,
    sampling: Sampling<B>,
    linearize_chain: [<B::Kernels as Kernels<B>>::LinearizeChainKernel; 2],
    linearize_tree: [<B::Kernels as Kernels<B>>::LinearizeTreeKernel; 2],
    shape: DFlashTfmTreeShape,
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
                let variant =
                    DraftVariant::DFlash(DFlash::new(data_type, &config.draft_config, &draft_tree, &*context).await?);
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
                let variant =
                    DraftVariant::DFlare(DFlare::new(data_type, &config.draft_config, &draft_tree, &*context).await?);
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
        let adapter = match config.adapter_config() {
            Some(AnyDraftAdapterConfig::WeaverConfig(weaver_config)) => {
                let weaver = Weaver::new(
                    weaver_config,
                    target_embedding.readout_input_hadamard_factors(),
                    &speculator_tree.subtree("adapter"),
                    &*context,
                )
                .await?;
                Some(TreeAdapter::Weaver(weaver))
            },
            Some(AnyDraftAdapterConfig::CandidateSelectorConfig(selector_config)) => {
                let selector = CandidateSelector::new(
                    target_embedding.model_dim(),
                    target_embedding.vocab_size(),
                    draft.block_size() - 1,
                    selector_config,
                    target_embedding.readout_input_hadamard_factors(),
                    &speculator_tree.subtree("adapter"),
                    &*context,
                )
                .await?;
                Some(TreeAdapter::Selector(selector))
            },
            Some(AnyDraftAdapterConfig::DSparkConfig(_)) => todo!("DSpark adapter"),
            None => None,
        };
        if let Some(pool_size) = adapter.as_ref().map(TreeAdapter::candidate_pool_size)
            && !(1..=CANDIDATES_MAX.min(draft_vocab_size)).contains(&pool_size)
        {
            return Err(DFlashSpeculatorLoadError::InvalidCandidatePoolSize(pool_size));
        }
        let top_k =
            <B::Kernels as Kernels<B>>::RadixTopKSmall::new(&*context).map_err(DFlashSpeculatorLoadError::Backend)?;
        let confidence_head_config = match &config {
            AnySpeculatorConfig::DFlashSpeculatorConfig(config) => config.confidence_head_config.as_ref(),
            AnySpeculatorConfig::DFlareSpeculatorConfig(_) => None,
        };
        let confidence_head = match (confidence_head_config, &adapter) {
            (Some(head_config), Some(adapter)) => Some(
                ConfidenceHead::new(
                    head_config,
                    &speculator_tree.subtree("confidence_head"),
                    target_embedding,
                    adapter.max_depth(),
                    &*context,
                )
                .await?,
            ),
            (Some(_), None) => return Err(DFlashSpeculatorLoadError::ConfidenceHeadWithoutAdapter),
            (None, _) => None,
        };

        weight_loader.assert_all_tensors_read()?;

        let sampling = Sampling::new(draft_vocab_size, data_type);

        let linearize_chain = [
            <B::Kernels as Kernels<B>>::LinearizeChainKernel::new(&*context, false)
                .map_err(DFlashSpeculatorLoadError::Backend)?,
            <B::Kernels as Kernels<B>>::LinearizeChainKernel::new(&*context, true)
                .map_err(DFlashSpeculatorLoadError::Backend)?,
        ];
        let tree_and_frontier_slots = match &shape.construction_method {
            DFlashTfmTreeConstructionMethod::Weaver {
                rounds,
                expand_per_round,
                expand_width,
                ..
            } => (1 + rounds.saturating_sub(1) * expand_per_round) * (1 + expand_width),
            DFlashTfmTreeConstructionMethod::Selector {
                ..
            } => shape.tree_budget,
            DFlashTfmTreeConstructionMethod::Argmax => 0,
        };
        let slots_per_thread = tree_and_frontier_slots.div_ceil(256).max(1);
        let linearize_tree = [
            <B::Kernels as Kernels<B>>::LinearizeTreeKernel::new(&*context, false, slots_per_thread)
                .map_err(DFlashSpeculatorLoadError::Backend)?,
            <B::Kernels as Kernels<B>>::LinearizeTreeKernel::new(&*context, true, slots_per_thread)
                .map_err(DFlashSpeculatorLoadError::Backend)?,
        ];

        let speculator = Self {
            context,
            draft,
            adapter,
            top_k,
            confidence_head,
            sampling,
            linearize_chain,
            linearize_tree,
            shape,
        };
        speculator.dflash_depth(&speculator.shape)?;
        Ok(speculator)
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

    pub fn make_shape(
        &self,
        remaining_context: Option<u32>,
    ) -> Option<DFlashTfmTreeShape> {
        let draft_depth = self.shape.dflash_depth_override.unwrap_or(self.draft.block_size());
        if remaining_context.is_some_and(|remaining| remaining < draft_depth.max(2)) {
            return None;
        }

        let mut shape = self.shape.clone();
        if let Some(remaining) = remaining_context {
            shape.max_tree_depth = shape.max_tree_depth.min(remaining);
            if let DFlashTfmTreeConstructionMethod::Weaver {
                rounds,
                ..
            } = &mut shape.construction_method
            {
                *rounds = (*rounds).min(remaining);
            }
        }
        Some(shape)
    }

    /// The number of draft rows a tree of `shape` is built from, or why it can't be built.
    fn dflash_depth(
        &self,
        shape: &DFlashTfmTreeShape,
    ) -> Result<u32, DFlashTreeError<B>> {
        assert!(shape.tree_budget >= 2, "tree budget needs at least a root and one draft token");

        let block_size = self.draft.block_size();
        let dflash_depth = shape.dflash_depth_override.unwrap_or(block_size);
        if !(2..=block_size).contains(&dflash_depth) {
            return Err(DFlashTreeError::InvalidTreeShape(format!(
                "dflash depth {dflash_depth} is outside 2..={block_size}"
            )));
        }

        let depth_limit = match (&shape.construction_method, &self.adapter) {
            (DFlashTfmTreeConstructionMethod::Argmax, _) => {
                if shape.tree_budget > dflash_depth {
                    return Err(DFlashTreeError::InvalidTreeShape(format!(
                        "argmax chain of {} nodes needs {} draft rows, dflash depth is {}",
                        shape.tree_budget,
                        shape.tree_budget - 1,
                        dflash_depth
                    )));
                }
                return Ok(dflash_depth);
            },
            (
                DFlashTfmTreeConstructionMethod::Selector {
                    noise_sigma,
                },
                Some(TreeAdapter::Selector(selector)),
            ) => {
                if shape.tree_budget > selector.max_tree_slots() {
                    return Err(DFlashTreeError::InvalidTreeShape(format!(
                        "tree budget {} exceeds the selector's {} slots",
                        shape.tree_budget,
                        selector.max_tree_slots()
                    )));
                }
                if !(*noise_sigma > 0.0 && noise_sigma.is_finite()) {
                    return Err(DFlashTreeError::InvalidTreeShape(format!(
                        "selector noise_sigma {noise_sigma} must be positive and finite"
                    )));
                }
                block_size
            },
            // `max_depth` counts the root; the adapter's `max_depth` counts edges.
            (
                DFlashTfmTreeConstructionMethod::Weaver {
                    ..
                },
                Some(adapter),
            ) => adapter.max_depth() + 1,
            (method, _) => return Err(DFlashTreeError::MissingAdapter(method.clone())),
        };
        if !(2..=depth_limit).contains(&shape.max_tree_depth) {
            return Err(DFlashTreeError::InvalidTreeShape(format!(
                "tree max_depth {} is outside 2..={depth_limit}",
                shape.max_tree_depth,
            )));
        }
        if shape.max_tree_depth > dflash_depth {
            return Err(DFlashTreeError::InvalidTreeShape(format!(
                "tree of max_depth {} needs {} draft rows, dflash depth is {}",
                shape.max_tree_depth,
                shape.max_tree_depth - 1,
                dflash_depth
            )));
        }

        Ok(dflash_depth)
    }

    /// Encodes the draft that [`Self::propose_tree`] builds a tree of `shape` from.
    pub fn encode_draft(
        &self,
        state: &mut DraftState<B>,
        target_output_token: impl BufferRef<B>,
        target_embedding: &Embedding<B>,
        shape: &DFlashTfmTreeShape,
        command_buffer: &mut B::Encoder,
    ) -> Result<TreeDraft<B>, DFlashTreeError<B>> {
        let dflash_depth = self.dflash_depth(shape)?;
        let root_position = state.context_length();
        let dflash_output =
            self.draft.encode_draft(target_embedding, target_output_token, dflash_depth, state, command_buffer)?;
        let candidates = self
            .adapter
            .as_ref()
            .filter(|_| shape.construction_method != DFlashTfmTreeConstructionMethod::Argmax)
            .map(|adapter| {
                DraftCandidates::encode(
                    &self.top_k,
                    &dflash_output.logits,
                    dflash_depth - 1,
                    self.draft.vocab_size(),
                    adapter.candidate_pool_size(),
                    command_buffer,
                )
            })
            .transpose()
            .map_err(DFlashTreeError::Backend)?;

        Ok(TreeDraft {
            dflash_output,
            dflash_depth,
            root_position,
            candidates,
        })
    }

    fn encode_proposal(
        &self,
        draft: &TreeDraft<B>,
        target_output_norm: impl BufferRef<B>,
        target_output_token: impl BufferRef<B, Buffer = B::GlobalGpuBuffer>,
        target_embedding: &Embedding<B>,
        shape: &DFlashTfmTreeShape,
        sampling_method: &SamplingMethod,
        prng: &PRng,
        command_buffer: &mut B::Encoder,
    ) -> Result<ProposalSource<B>, DFlashTreeError<B>> {
        let TreeDraft {
            dflash_output,
            dflash_depth,
            root_position,
            candidates,
            ..
        } = draft;

        // The target samples argmax(l / T + G) = argmax(l + T G): the draft sees the noise scaled by T.
        let temperature = match sampling_method {
            SamplingMethod::Stochastic {
                temperature: Some(temperature),
                ..
            } => *temperature,
            _ => 1.0,
        };
        let depth_seeds = |count: u32| {
            (0..count).map(|depth| prng.derive(*root_position as u64 + depth as u64)).collect::<Box<[u64]>>()
        };

        let source = match (&shape.construction_method, &self.adapter) {
            (DFlashTfmTreeConstructionMethod::Argmax, _) => {
                let chain_length = shape.tree_budget - 1;
                let batch_topology = BatchTopology::flat(chain_length);
                let sampled = self
                    .sampling
                    .encode(
                        &dflash_output.logits,
                        None::<&B::ConstantBuffer>,
                        None::<&B::ConstantBuffer>,
                        None::<&B::GlobalGpuBuffer>,
                        None::<&B::ConstantBuffer>,
                        &batch_topology,
                        (0..chain_length).into(),
                        &SamplingMethod::Greedy,
                        command_buffer,
                    )
                    .map_err(DFlashTreeError::Backend)?;
                ProposalSource::Argmax {
                    sampled,
                    chain_length,
                }
            },
            (
                DFlashTfmTreeConstructionMethod::Selector {
                    noise_sigma,
                },
                Some(TreeAdapter::Selector(selector)),
            ) => {
                let noise_scale = match sampling_method {
                    SamplingMethod::Greedy => 0.0,
                    SamplingMethod::Stochastic {
                        ..
                    } => temperature / noise_sigma,
                };
                let packed_tree = selector.encode_tree(
                    &dflash_output.draft_hidden,
                    candidates.as_ref().expect("selector drafts are ranked"),
                    target_output_token,
                    &depth_seeds(shape.max_tree_depth - 1),
                    shape.tree_budget,
                    noise_scale,
                    command_buffer,
                )?;
                ProposalSource::Tree {
                    packed_tree,
                    frontier: None,
                    tree_slot_count: shape.tree_budget,
                    frontier_capacity: 0,
                }
            },
            (
                DFlashTfmTreeConstructionMethod::Weaver {
                    rounds,
                    expand_per_round,
                    expand_width,
                    prune_sigma,
                },
                Some(adapter),
            ) => {
                let (head, prune_sigma) = match sampling_method {
                    SamplingMethod::Greedy => (None, None),
                    SamplingMethod::Stochastic {
                        ..
                    } => match &self.confidence_head {
                        Some(head) => (Some(head), None),
                        None => (None, *prune_sigma),
                    },
                };
                let rounds_shape = TreeRoundsShape {
                    tree_budget: shape.tree_budget,
                    max_depth: shape.max_tree_depth,
                    dflash_depth: *dflash_depth,
                    rounds: *rounds,
                    expand_per_round: *expand_per_round,
                    expand_width: *expand_width,
                    noise_scale: temperature,
                    prune_noise_scale: prune_sigma.map(|sigma| temperature / sigma),
                    vocab_size: target_embedding.vocab_size(),
                };
                let tree_slot_count = rounds_shape.slot_count();
                let frontier_capacity = tree_slot_count * rounds_shape.expand_width;
                let candidates = candidates.as_ref().expect("rounds drafts are ranked");
                let depth_seeds = depth_seeds(adapter.max_depth());
                let EncodedTree {
                    packed_tree,
                    frontier,
                } = match adapter {
                    TreeAdapter::Weaver(weaver) => weaver.encode_tree(
                        target_output_norm,
                        &dflash_output.draft_hidden,
                        target_embedding,
                        candidates,
                        &depth_seeds,
                        target_output_token,
                        &rounds_shape,
                        head,
                        command_buffer,
                    )?,
                    TreeAdapter::Selector(selector) => selector.encode_rounds(
                        &dflash_output.draft_hidden,
                        candidates,
                        target_output_token,
                        &depth_seeds,
                        &rounds_shape,
                        head,
                        command_buffer,
                    )?,
                };
                ProposalSource::Tree {
                    packed_tree,
                    frontier: Some(frontier),
                    tree_slot_count,
                    frontier_capacity,
                }
            },
            (method, _) => return Err(DFlashTreeError::MissingAdapter(method.clone())),
        };

        Ok(source)
    }

    /// Encodes the tree of `shape` over `draft`, which [`Self::encode_draft`] encoded for the same shape.
    pub fn propose_tree(
        &self,
        draft: &TreeDraft<B>,
        target_output_norm: impl BufferRef<B>,
        target_output_token: impl BufferRef<B, Buffer = B::GlobalGpuBuffer>,
        target_embedding: &Embedding<B>,
        shape: DFlashTfmTreeShape,
        sampling_method: &SamplingMethod,
        prng: &PRng,
        command_buffer: &mut B::Encoder,
    ) -> Result<TreeProposal<B>, DFlashTreeError<B>> {
        let source = self.encode_proposal(
            draft,
            target_output_norm,
            target_output_token,
            target_embedding,
            &shape,
            sampling_method,
            prng,
            command_buffer,
        )?;
        let root_position = draft.root_position;

        let budget = shape.tree_budget;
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
            } => {
                // The linearize kernel's scratch: one selection-state word per
                // tree slot, then the DFS emission stack.
                let total_slots = (*tree_slot_count + *frontier_capacity) as usize;
                let mut stack = command_buffer
                    .allocate_scratch((total_slots + 3 * (shape.max_tree_depth as usize + 2)) * word_bytes)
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
