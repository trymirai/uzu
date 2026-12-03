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

pub use crate::encodable_block::draft::common::DFlashState;
use crate::{
    backends::common::{
        Backend, BufferRef, CommandBuffer, CommandBufferEncoding, Context, Kernels,
        gpu_types::trie::TrieNode as GpuTrieNode,
        kernel::{LinearizeChainKernel, LinearizeTreeKernel},
    },
    config::{AnyDraftAdapterConfig, speculator::AnySpeculatorConfig},
    data_type::DataType,
    encodable_block::{
        batch_topology::BatchTopology,
        confidence_head::{ConfidenceHead, ConfidenceHeadError},
        draft::{
            common::{DFlashEncodeError, DFlashNewError, DFlashOutput, DraftModel},
            dflare::DFlare,
            dflash::DFlash,
        },
        embedding::Embedding,
        sampling::{PRng, Sampling, SamplingMethod},
        weaver::{EncodedWeaverTree, Weaver, WeaverEncodeError, WeaverNewError, WeaverTreeShape},
    },
    safetensors::{ParameterLoader, ParameterLoaderError},
    utils::file,
};

#[derive(Debug, Error)]
pub enum DFlashTreeError<B: Backend> {
    #[error("backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("DFlash draft error: {0}")]
    DFlash(#[from] DFlashEncodeError<B>),
    #[error("Weaver error: {0}")]
    Weaver(#[from] WeaverEncodeError<B>),
    #[error("invalid tree shape: {0}")]
    InvalidTreeShape(String),
}

#[derive(Debug, Error)]
pub enum DFlashSpeculatorLoadError<B: Backend> {
    #[error("backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("I/O error: {0}")]
    IO(#[from] io::Error),
    #[error("Serde error: {0}")]
    Serde(#[from] serde_json::Error),
    #[error("ParameterLoader error: {0}")]
    ParameterLoader(#[from] ParameterLoaderError<B>),
    #[error("DFlash error: {0}")]
    DFlash(#[from] DFlashNewError<B>),
    #[error("Weaver error: {0}")]
    Weaver(#[from] WeaverNewError<B>),
    #[error("confidence head error: {0}")]
    ConfidenceHead(#[from] ConfidenceHeadError<B>),
    #[error("draft vocabulary of {draft} tokens exceeds the target's {target}")]
    VocabularyMismatch {
        draft: u32,
        target: u32,
    },
}

#[derive(Serialize, Deserialize, PartialEq, Debug, Clone)]
#[serde(tag = "type")]
pub enum DFlashTfmTreeConstructionMethod {
    Argmax,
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
    dflash_output: DFlashOutput<B>,
    dflash_depth: u32,
    root_position: u32,
}

enum ProposalSource<B: Backend> {
    Argmax {
        sampled: B::GlobalGpuBuffer,
        chain_length: u32,
    },
    Weaver {
        tree: EncodedWeaverTree<B>,
        tree_slot_count: u32,
        frontier_capacity: u32,
    },
}

enum Draft<B: Backend> {
    DFlash(DFlash<B>),
    DFlare(DFlare<B>),
}

impl<B: Backend> Draft<B> {
    fn model(&self) -> &DraftModel<B> {
        match self {
            Self::DFlash(dflash) => dflash.model(),
            Self::DFlare(dflare) => dflare.model(),
        }
    }

    fn encode_accept(
        &self,
        target_features: impl ExactSizeIterator<Item = impl BufferRef<Backend = B>>,
        accepted_indices: &[u32],
        state: &mut DFlashState<B>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), DFlashEncodeError<B>> {
        match self {
            Self::DFlash(dflash) => dflash.encode_accept(target_features, accepted_indices, state, command_buffer),
            Self::DFlare(dflare) => dflare.encode_accept(target_features, accepted_indices, state, command_buffer),
        }
    }

    fn encode_draft(
        &self,
        target_embedding: &Embedding<B>,
        target_output_token: impl BufferRef<Backend = B>,
        batch_size: u32,
        state: &mut DFlashState<B>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<DFlashOutput<B>, DFlashEncodeError<B>> {
        match self {
            Self::DFlash(dflash) => {
                dflash.encode_draft(target_embedding, target_output_token, batch_size, state, command_buffer)
            },
            Self::DFlare(dflare) => {
                dflare.encode_draft(target_embedding, target_output_token, batch_size, state, command_buffer)
            },
        }
    }
}

pub struct DFlashTfmSpeculator<B: Backend> {
    context: Arc<B::Context>,
    draft: Draft<B>,
    weaver: Option<Weaver<B>>,
    confidence_head: Option<ConfidenceHead<B>>,
    sampling: Sampling<B>,
    linearize_chain: [<B::Kernels as Kernels>::LinearizeChainKernel; 2],
    linearize_tree: [<B::Kernels as Kernels>::LinearizeTreeKernel; 2],
    shape: DFlashTfmTreeShape,
}

pub struct ResolvedDFlashTfmSpeculator {
    model_path: PathBuf,
    config: AnySpeculatorConfig,
    shape: DFlashTfmTreeShape,
}

impl ResolvedDFlashTfmSpeculator {
    pub fn hidden_feature_indices(&self) -> &[u32] {
        match &self.config {
            AnySpeculatorConfig::DFlashSpeculatorConfig(config) => &config.draft_config.target_layer_ids,
            AnySpeculatorConfig::DFlareSpeculatorConfig(config) => &config.draft_config.target_layer_ids,
        }
    }

    pub fn tree_budget(&self) -> u32 {
        self.shape.tree_budget
    }
}

impl<B: Backend> DFlashTfmSpeculator<B> {
    /// Loads the kind of speculator but not the weights (see [`Self::load`])
    pub async fn resolve(
        model_path: &Path,
        context: &B::Context,
    ) -> Result<Option<ResolvedDFlashTfmSpeculator>, DFlashSpeculatorLoadError<B>> {
        let mut shapes: HashMap<String, DFlashTfmTreeShape> =
            serde_json::from_slice(&file::read(model_path.join("shapes.json")).await?)?;

        let Some(shape) = context
            .device_name()
            .and_then(|device_name| shapes.remove(device_name))
            .or_else(|| shapes.remove("default"))
        else {
            return Ok(None);
        };

        let config = serde_json::from_slice(&file::read(model_path.join("config.json")).await?)?;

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

        let (draft, adapter_config, confidence_head_config) = match &config {
            AnySpeculatorConfig::DFlashSpeculatorConfig(config) => (
                Draft::DFlash(
                    DFlash::new(
                        data_type,
                        &config.draft_config,
                        readout_input_hadamard_factors,
                        &draft_tree,
                        &*context,
                    )
                    .await?,
                ),
                &config.adapter_config,
                config.confidence_head_config.as_ref(),
            ),
            AnySpeculatorConfig::DFlareSpeculatorConfig(config) => (
                Draft::DFlare(
                    DFlare::new(
                        data_type,
                        &config.draft_config,
                        readout_input_hadamard_factors,
                        &draft_tree,
                        &*context,
                    )
                    .await?,
                ),
                &config.adapter_config,
                None,
            ),
        };
        let draft_vocab_size = draft.model().vocab_size();
        if draft_vocab_size > target_embedding.vocab_size() {
            return Err(DFlashSpeculatorLoadError::VocabularyMismatch {
                draft: draft_vocab_size,
                target: target_embedding.vocab_size(),
            });
        }
        let weaver = match adapter_config {
            Some(AnyDraftAdapterConfig::WeaverConfig(weaver_config)) => Some(
                Weaver::new(
                    draft_vocab_size,
                    weaver_config,
                    target_embedding.readout_input_hadamard_factors(),
                    &speculator_tree.subtree("adapter"),
                    &*context,
                )
                .await?,
            ),
            Some(AnyDraftAdapterConfig::DSparkConfig(_)) => todo!("DSpark adapter"),
            None => None,
        };
        let confidence_head = match confidence_head_config {
            Some(head_config) => Some(
                ConfidenceHead::new(
                    head_config,
                    &speculator_tree.subtree("confidence_head"),
                    target_embedding,
                    weaver.as_ref().map_or(0, Weaver::max_depth),
                    &*context,
                )
                .await?,
            ),
            None => None,
        };

        weight_loader.assert_all_tensors_read()?;

        let sampling = Sampling::new(draft_vocab_size, data_type);

        let linearize_chain = [
            <B::Kernels as Kernels>::LinearizeChainKernel::new(&*context, false)
                .map_err(DFlashSpeculatorLoadError::Backend)?,
            <B::Kernels as Kernels>::LinearizeChainKernel::new(&*context, true)
                .map_err(DFlashSpeculatorLoadError::Backend)?,
        ];
        let linearize_tree = [
            <B::Kernels as Kernels>::LinearizeTreeKernel::new(&*context, false)
                .map_err(DFlashSpeculatorLoadError::Backend)?,
            <B::Kernels as Kernels>::LinearizeTreeKernel::new(&*context, true)
                .map_err(DFlashSpeculatorLoadError::Backend)?,
        ];

        Ok(Self {
            context,
            draft,
            weaver,
            confidence_head,
            sampling,
            linearize_chain,
            linearize_tree,
            shape,
        })
    }

    pub fn empty_state(
        &self,
        context_capacity: u32,
    ) -> Result<DFlashState<B>, B::Error> {
        self.draft.model().empty_state(context_capacity, &self.context)
    }

    pub fn encode_accept(
        &self,
        state: &mut DFlashState<B>,
        target_features: impl ExactSizeIterator<Item = impl BufferRef<Backend = B>>,
        accepted_indices: &[u32],
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), DFlashTreeError<B>> {
        self.draft
            .encode_accept(target_features, accepted_indices, state, command_buffer)
            .map_err(DFlashTreeError::DFlash)
    }

    pub fn make_shape(
        &self,
        max_depth: Option<u32>,
    ) -> Option<DFlashTfmTreeShape> {
        if max_depth.is_some_and(|max_depth| max_depth < 2) {
            return None;
        }

        let mut shape = self.shape.clone();

        if let Some(max_depth) = max_depth {
            shape.max_tree_depth = u32::min(shape.max_tree_depth, max_depth);

            if let DFlashTfmTreeConstructionMethod::Weaver {
                rounds,
                ..
            } = &mut shape.construction_method
            {
                *rounds = u32::min(*rounds, max_depth);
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

        let block_size = self.draft.model().block_size();
        let dflash_depth = shape.dflash_depth_override.unwrap_or(block_size);
        if !(2..=block_size).contains(&dflash_depth) {
            return Err(DFlashTreeError::InvalidTreeShape(format!(
                "dflash depth {dflash_depth} is outside 2..={block_size}"
            )));
        }

        match &shape.construction_method {
            DFlashTfmTreeConstructionMethod::Argmax => {
                if shape.tree_budget > dflash_depth {
                    return Err(DFlashTreeError::InvalidTreeShape(format!(
                        "argmax chain of {} nodes needs {} draft rows, dflash depth is {}",
                        shape.tree_budget,
                        shape.tree_budget - 1,
                        dflash_depth
                    )));
                }
            },
            DFlashTfmTreeConstructionMethod::Weaver {
                ..
            } => {
                let weaver =
                    self.weaver.as_ref().expect("weaver tree construction requires a speculator with weaver weights");
                // `max_depth` counts the root; the weaver's `max_depth` counts edges.
                if shape.max_tree_depth < 2 || shape.max_tree_depth > weaver.max_depth() + 1 {
                    return Err(DFlashTreeError::InvalidTreeShape(format!(
                        "tree max_depth {} is outside 2..={}",
                        shape.max_tree_depth,
                        weaver.max_depth() + 1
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
            },
        }

        Ok(dflash_depth)
    }

    /// Encodes the draft that [`Self::propose_tree`] builds a tree of `shape` from.
    pub fn encode_draft(
        &self,
        state: &mut DFlashState<B>,
        target_output_token: impl BufferRef<Backend = B>,
        target_embedding: &Embedding<B>,
        shape: &DFlashTfmTreeShape,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<TreeDraft<B>, DFlashTreeError<B>> {
        let dflash_depth = self.dflash_depth(shape)?;
        let root_position = state.context_length();
        let dflash_output =
            self.draft.encode_draft(target_embedding, target_output_token, dflash_depth, state, command_buffer)?;

        Ok(TreeDraft {
            dflash_output,
            dflash_depth,
            root_position,
        })
    }

    fn encode_proposal(
        &self,
        draft: &TreeDraft<B>,
        target_output_norm: impl BufferRef<Backend = B>,
        target_output_token: impl BufferRef<Backend = B, Buffer = B::GlobalGpuBuffer>,
        target_embedding: &Embedding<B>,
        shape: &DFlashTfmTreeShape,
        sampling_method: &SamplingMethod,
        prng: &PRng,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<ProposalSource<B>, DFlashTreeError<B>> {
        let TreeDraft {
            dflash_output,
            dflash_depth,
            root_position,
        } = draft;

        let source = match &shape.construction_method {
            DFlashTfmTreeConstructionMethod::Argmax => {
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
            DFlashTfmTreeConstructionMethod::Weaver {
                rounds,
                expand_per_round,
                expand_width,
                prune_sigma,
            } => {
                let weaver =
                    self.weaver.as_ref().expect("weaver tree construction requires a speculator with weaver weights");
                let depth_seeds = (0..weaver.max_depth())
                    .map(|depth| prng.derive(*root_position as u64 + depth as u64))
                    .collect::<Box<[u64]>>();
                let (head, prune_sigma) = match sampling_method {
                    SamplingMethod::Greedy => (None, None),
                    SamplingMethod::Stochastic {
                        ..
                    } => match &self.confidence_head {
                        Some(head) => (Some(head), None),
                        None => (None, *prune_sigma),
                    },
                };
                // The target samples argmax(l / T + G) = argmax(l + T G): the tree sees the noise scaled by T.
                let noise_scale = match sampling_method {
                    SamplingMethod::Stochastic {
                        temperature: Some(temperature),
                        ..
                    } => *temperature,
                    _ => 1.0,
                };
                let weaver_shape = WeaverTreeShape {
                    tree_budget: shape.tree_budget,
                    max_depth: shape.max_tree_depth,
                    dflash_depth: *dflash_depth,
                    rounds: *rounds,
                    expand_per_round: *expand_per_round,
                    expand_width: *expand_width,
                    noise_scale,
                    prune_noise_scale: prune_sigma.map(|sigma| noise_scale / sigma),
                };
                let tree_slot_count = weaver_shape.slot_count();
                let frontier_capacity = tree_slot_count * weaver_shape.expand_width;
                let tree = weaver.encode_tree(
                    target_output_norm,
                    &dflash_output.draft_hidden,
                    target_embedding,
                    &dflash_output.logits,
                    &depth_seeds,
                    target_output_token,
                    weaver_shape,
                    head,
                    command_buffer,
                )?;
                ProposalSource::Weaver {
                    tree,
                    tree_slot_count,
                    frontier_capacity,
                }
            },
        };

        Ok(source)
    }

    /// Encodes the tree of `shape` over `draft`, which [`Self::encode_draft`] encoded for the same shape.
    pub fn propose_tree(
        &self,
        draft: TreeDraft<B>,
        target_output_norm: impl BufferRef<Backend = B>,
        target_output_token: impl BufferRef<Backend = B, Buffer = B::GlobalGpuBuffer>,
        target_embedding: &Embedding<B>,
        shape: DFlashTfmTreeShape,
        sampling_method: &SamplingMethod,
        prng: &PRng,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<TreeProposal<B>, DFlashTreeError<B>> {
        let source = self.encode_proposal(
            &draft,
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
            ProposalSource::Weaver {
                tree,
                tree_slot_count,
                frontier_capacity,
            } => {
                // The linearize kernel's scratch: one selection-state word per
                // weaver slot, then the DFS emission stack.
                let total_slots = (*tree_slot_count + *frontier_capacity) as usize;
                let mut stack = command_buffer
                    .allocate_scratch((total_slots + 3 * (shape.max_tree_depth as usize + 2)) * word_bytes)
                    .map_err(DFlashTreeError::Backend)?;
                self.linearize_tree[usize::from(with_seeds)].encode(
                    tree.packed_tree(),
                    tree.frontier(),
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
