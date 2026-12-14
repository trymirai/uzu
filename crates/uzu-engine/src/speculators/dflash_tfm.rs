use std::{
    collections::{BTreeMap, HashMap},
    io,
    mem::size_of,
    path::{Path, PathBuf},
    sync::Arc,
};

use derive_more::Debug;
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use crate::encodable_block::dflash::DFlashState;
use crate::{
    backends::common::{
        Backend, BufferRef, CommandBuffer, CommandBufferEncoding, Context, Kernels,
        gpu_types::trie::TrieNode as GpuTrieNode,
        kernel::{LinearizeChainKernel, LinearizeTreeKernel},
    },
    config::{
        AnyDraftAdapterConfig,
        speculator::{AnySpeculatorConfig, dflash::DFlashSpeculatorConfig},
    },
    data_type::DataType,
    encodable_block::{
        batch_topology::BatchTopology,
        confidence_head::{ConfidenceHead, ConfidenceHeadError},
        dflash::{DFlash, DFlashEncodeError, DFlashNewError, DFlashOutput},
        embedding::Embedding,
        sampling::{PRng, Sampling, SamplingMethod},
        weaver::{EncodedWeaverTree, Weaver, WeaverCandidates, WeaverEncodeError, WeaverNewError, WeaverTreeShape},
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
    #[error("Invalide shape override: {0}")]
    InvalidShapeOverride(#[source] serde_json::Error),
    #[error("Invalid UZU_TREE_CUT: {0}")]
    InvalidTreeCut(#[source] serde_json::Error),
    #[error("ParameterLoader error: {0}")]
    ParameterLoader(#[from] ParameterLoaderError<B>),
    #[error("DFlash error: {0}")]
    DFlash(#[from] DFlashNewError<B>),
    #[error("Weaver error: {0}")]
    Weaver(#[from] WeaverNewError<B>),
    #[error("confidence head error: {0}")]
    ConfidenceHead(#[from] ConfidenceHeadError<B>),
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

/// `UZU_TREE_CUT`: verify fewer real tree nodes than `tree_budget` on a step. The Weaver tree is still built and the
/// verifier still runs `tree_budget` rows; the rows past the cut are padding. Without `force` the cut is chosen on the
/// GPU, in the linearize kernel, as the k that maximizes E_k - lambda * step_ms[k]: E_k is the expected number of
/// accepted draft tokens among the k best nodes (their summed path probabilities, which the confidence head
/// calibrates) and lambda the request's rate in tokens per millisecond, so choosing costs nothing on the CPU.
#[derive(Deserialize, Debug, Clone)]
pub struct TreeCutConfig {
    /// The duration in milliseconds of a decode step that verifies k real nodes, for every k the cut may choose.
    #[serde(default)]
    pub step_ms: BTreeMap<u32, f32>,
    /// Keep exactly this many nodes on every step instead (for latency measurements).
    #[serde(default)]
    pub force: Option<u32>,
    /// Padding rows repeat the root's token, so a MoE verifier routes them to the root's experts; else token 0.
    #[serde(default = "default_pad_root")]
    pub pad_root: bool,
    /// Dual verification: the verifier is encoded both for `tree_budget` rows and for this many, and the encoding whose
    /// batch holds the cut's nodes is submitted (the smaller one when they fit). With step durations only at these two
    /// sizes the cut chooses between them; durations at other sizes (of the batch that holds them, padding included)
    /// let it cut inside either batch too.
    #[serde(default)]
    pub dual: Option<u32>,
    /// The rate in tokens per millisecond assumed before the request has its own, and its weight in steps.
    #[serde(default = "default_prior_rate")]
    pub prior_rate: f32,
    #[serde(default = "default_prior_steps")]
    pub prior_steps: f32,
}

fn default_pad_root() -> bool {
    true
}

fn default_prior_rate() -> f32 {
    0.15
}

fn default_prior_steps() -> f32 {
    5.0
}

impl TreeCutConfig {
    /// The request's rate in tokens per millisecond: `tokens` returned over `passes` decode passes whose steps took
    /// `mean_step_ms` on average, blended with the prior.
    pub fn rate(
        &self,
        tokens: f64,
        passes: f64,
        mean_step_ms: f64,
    ) -> f32 {
        let prior = self.prior_steps as f64;
        ((prior * self.prior_rate as f64 * mean_step_ms + tokens) / (mean_step_ms * (prior + passes))) as f32
    }
}

pub struct TreeProposal<B: Backend> {
    pub topology: BatchTopology<B>,
    pub token_ids: B::GlobalGpuBuffer,
    /// Present iff sampling is stochastic.
    pub seeds: Option<B::GlobalGpuBuffer>,
    /// UZU_TREE_CUT `dual`: the first rows of the proposal as a batch of their own, the cut's subtree when it cut.
    pub small: Option<TreeVariant<B>>,
}

pub struct TreeVariant<B: Backend> {
    pub topology: BatchTopology<B>,
    pub token_ids: B::GlobalGpuBuffer,
    pub seeds: Option<B::GlobalGpuBuffer>,
}

/// A draft whose tree is still to be proposed.
pub struct TreeDraft<B: Backend> {
    dflash_output: DFlashOutput<B>,
    dflash_depth: u32,
    root_position: u32,
    candidates: Option<WeaverCandidates<B>>,
    source: Option<ProposalSource<B>>,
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
    Weaver {
        tree: EncodedWeaverTree<B>,
        tree_slot_count: u32,
        frontier_capacity: u32,
    },
}

pub struct DFlashTfmSpeculator<B: Backend> {
    context: Arc<B::Context>,
    dflash: DFlash<B>,
    weaver: Option<Weaver<B>>,
    confidence_head: Option<ConfidenceHead<B>>,
    sampling: Sampling<B>,
    linearize_chain: [<B::Kernels as Kernels>::LinearizeChainKernel; 2],
    linearize_tree: [<B::Kernels as Kernels>::LinearizeTreeKernel; 2],
    shape: DFlashTfmTreeShape,
    tree_cut: Option<TreeCutConfig>,
}

pub struct ResolvedDFlashTfmSpeculator {
    model_path: PathBuf,
    config: DFlashSpeculatorConfig,
    shape: DFlashTfmTreeShape,
}

impl ResolvedDFlashTfmSpeculator {
    pub fn hidden_feature_indices(&self) -> &[u32] {
        &self.config.draft_config.target_layer_ids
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

        let config = match serde_json::from_slice(&file::read(model_path.join("config.json")).await?)? {
            AnySpeculatorConfig::DFlashSpeculatorConfig(config) => config,
            AnySpeculatorConfig::DFlareSpeculatorConfig(_) => todo!("DFlare speculator"),
        };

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

        let draft_vocab_size = config.draft_config.vocab_size;

        let weight_loader = ParameterLoader::new(model_path.join("model.safetensors"), &*context).await?;
        let speculator_tree = weight_loader.tree();

        let dflash = DFlash::new(
            data_type,
            &config.draft_config,
            target_embedding.readout_input_hadamard_factors(),
            &speculator_tree.subtree("draft_model"),
            &*context,
        )
        .await?;
        let weaver = match &config.adapter_config {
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
        let confidence_head = match &config.confidence_head_config {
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

        let tree_cut = std::env::var_os("UZU_TREE_CUT")
            .map(|value| serde_json::from_slice(value.as_encoded_bytes()))
            .transpose()
            .map_err(DFlashSpeculatorLoadError::InvalidTreeCut)?;

        Ok(Self {
            context,
            dflash,
            weaver,
            confidence_head,
            sampling,
            linearize_chain,
            linearize_tree,
            shape,
            tree_cut,
        })
    }

    pub fn tree_cut(&self) -> Option<&TreeCutConfig> {
        self.tree_cut.as_ref()
    }

    pub fn max_context_length(&self) -> u32 {
        self.dflash.max_context_length()
    }

    pub fn empty_state(
        &self,
        context_capacity: u32,
    ) -> Result<DFlashState<B>, B::Error> {
        self.dflash.empty_state(context_capacity, &self.context)
    }

    pub fn encode_accept(
        &self,
        state: &mut DFlashState<B>,
        target_features: &[B::ScratchBuffer],
        accepted_indices: &[u32],
        prefill_end: Option<u32>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), DFlashTreeError<B>> {
        self.dflash
            .encode_accept(target_features, accepted_indices, prefill_end, state, command_buffer)
            .map_err(DFlashTreeError::DFlash)
    }

    pub fn make_shape(
        &self,
        remaining_context: Option<u32>,
    ) -> Option<DFlashTfmTreeShape> {
        let draft_depth = self.shape.dflash_depth_override.unwrap_or(self.dflash.block_size());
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

        let block_size = self.dflash.block_size();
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
            self.dflash.encode_draft(target_embedding, target_output_token, dflash_depth, state, command_buffer)?;
        let candidates = self
            .weaver
            .as_ref()
            .filter(|_| matches!(shape.construction_method, DFlashTfmTreeConstructionMethod::Weaver { .. }))
            .map(|weaver| weaver.encode_candidates(&dflash_output.logits, dflash_depth - 1, command_buffer))
            .transpose()?;

        Ok(TreeDraft {
            dflash_output,
            dflash_depth,
            root_position,
            candidates,
            source: None,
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
            candidates,
            ..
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
                    candidates.as_ref().expect("weaver drafts are ranked"),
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
        draft: &mut TreeDraft<B>,
        target_output_norm: impl BufferRef<Backend = B>,
        target_output_token: impl BufferRef<Backend = B, Buffer = B::GlobalGpuBuffer>,
        target_embedding: &Embedding<B>,
        shape: DFlashTfmTreeShape,
        sampling_method: &SamplingMethod,
        prng: &PRng,
        cut_lambda: f32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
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
                // cut_costs[k] for k = 0..=budget; a k without a step duration is never chosen.
                let (cut_costs, cut_lambda, cut_force, pad_root) = match &self.tree_cut {
                    Some(cut) => (
                        (0..=budget).map(|k| cut.step_ms.get(&k).copied().unwrap_or(f32::INFINITY)).collect(),
                        if cut.force.is_some() {
                            0.0
                        } else {
                            cut_lambda
                        },
                        cut.force.unwrap_or(0),
                        u32::from(cut.pad_root),
                    ),
                    None => (vec![0.0f32; budget as usize + 1], 0.0, 0, 0),
                };
                let cut_costs =
                    command_buffer.allocate_constant_from_slice(&cut_costs).map_err(DFlashTreeError::Backend)?;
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
                    &cut_costs,
                    cut_lambda,
                    cut_force,
                    pad_root,
                    command_buffer,
                );
            },
        }

        let is_flat = matches!(source, ProposalSource::Argmax { .. });
        draft.source = Some(source);

        // Dual verification: when the cut keeps `small` nodes they are the first `small` rows, a trie of their own.
        let small = match (&self.tree_cut, !is_flat) {
            (
                Some(TreeCutConfig {
                    dual: Some(small),
                    force: None,
                    ..
                }),
                true,
            ) if *small >= 2 && *small < budget => {
                let rows = *small as usize;
                let mut small_nodes =
                    context.create_buffer_gpu(rows * size_of::<GpuTrieNode>()).map_err(DFlashTreeError::Backend)?;
                let mut small_tokens =
                    context.create_buffer_gpu(rows * word_bytes).map_err(DFlashTreeError::Backend)?;
                command_buffer.encode_copy((&nodes).subrange(..rows * size_of::<GpuTrieNode>()), &mut small_nodes);
                command_buffer.encode_copy((&token_ids).subrange(..rows * word_bytes), &mut small_tokens);
                let small_seeds = match &seeds {
                    Some(seeds) => {
                        let mut small_seeds =
                            context.create_buffer_gpu(rows * size_of::<u64>()).map_err(DFlashTreeError::Backend)?;
                        command_buffer.encode_copy(seeds.subrange(..rows * size_of::<u64>()), &mut small_seeds);
                        Some(small_seeds)
                    },
                    None => None,
                };
                Some(TreeVariant {
                    topology: BatchTopology::trie(small_nodes, *small, false),
                    token_ids: small_tokens,
                    seeds: small_seeds,
                })
            },
            _ => None,
        };

        Ok(TreeProposal {
            topology: BatchTopology::trie(nodes, budget, is_flat),
            token_ids,
            seeds,
            small,
        })
    }
}

#[cfg(test)]
#[path = "../../unit/speculators/dflash_tfm_test.rs"]
mod tests;
