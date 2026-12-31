use crate::{
    backends::common::{Backend, Subbuffer, gpu_types::weaver::CANDIDATES_MAX},
    config::{AnyDraftAdapterConfig, speculator::AnySpeculatorConfig},
    encodable_block::{
        batch_topology::BatchTopology,
        candidate_selector::CandidateSelector,
        confidence_head::ConfidenceHead,
        draft::common::{DATA_TYPE, DraftModel},
        embedding::Embedding,
        sampling::{PRng, Sampling, SamplingMethod},
        weaver::{EncodedWeaverTree, Weaver, WeaverTreeShape},
    },
    safetensors::ParameterTree,
    speculators::dflash_tfm::{
        DFlashSpeculatorLoadError, DFlashTfmTreeConstructionMethod as Method, DFlashTfmTreeShape, DFlashTreeError,
        TreeDraft,
    },
};

pub(super) struct ProposalInputs<'a, B: Backend> {
    pub draft: &'a TreeDraft<B>,
    pub target_output_norm: Subbuffer<'a, B::ScratchBuffer, false>,
    pub target_output_token: Subbuffer<'a, B::GlobalGpuBuffer, false>,
    pub target_embedding: &'a Embedding<B>,
    pub remaining_context: Option<u32>,
    pub sampling_method: &'a SamplingMethod,
    pub prng: &'a PRng,
}

impl<B: Backend> ProposalInputs<'_, B> {
    fn depth_seeds(
        &self,
        count: u32,
    ) -> Box<[u64]> {
        (0..count).map(|depth| self.prng.derive(self.draft.root_position as u64 + depth as u64)).collect()
    }

    // The target samples argmax(l / T + G) = argmax(l + T G): the draft sees the noise scaled by T.
    fn temperature(&self) -> f32 {
        match self.sampling_method {
            SamplingMethod::Stochastic {
                temperature: Some(temperature),
                ..
            } => *temperature,
            _ => 1.0,
        }
    }
}

pub(super) enum ProposalSource<B: Backend> {
    Argmax {
        sampled: B::GlobalGpuBuffer,
        chain_length: u32,
    },
    Tree {
        packed_tree: B::GlobalGpuBuffer,
        frontier: Option<B::GlobalGpuBuffer>,
        tree_slot_count: u32,
        frontier_capacity: u32,
        max_depth: u32,
    },
}

pub(super) trait TreeBuilder<B: Backend>: Send + Sync {
    fn candidate_pool_size(&self) -> Option<u32>;
    fn tree_and_frontier_slots(&self) -> u32;
    fn encode_proposal(
        &self,
        inputs: ProposalInputs<'_, B>,
        command_buffer: &mut B::Encoder,
    ) -> Result<ProposalSource<B>, DFlashTreeError<B>>;
}

impl DFlashTfmTreeShape {
    pub(super) fn draft_depth<B: Backend>(
        &self,
        block_size: u32,
    ) -> Result<u32, DFlashTreeError<B>> {
        assert!(self.tree_budget >= 2, "tree budget needs at least a root and one draft token");
        let depth = self.dflash_depth_override.unwrap_or(block_size);
        if !(2..=block_size).contains(&depth) {
            return Err(DFlashTreeError::InvalidTreeShape(format!("dflash depth {depth} is outside 2..={block_size}")));
        }
        if self.construction_method == Method::Argmax && self.tree_budget > depth {
            return Err(DFlashTreeError::InvalidTreeShape(format!(
                "argmax chain of {} nodes needs {} draft rows, dflash depth is {}",
                self.tree_budget,
                self.tree_budget - 1,
                depth
            )));
        }
        Ok(depth)
    }

    pub(super) fn check_selector<B: Backend>(
        &self,
        block_size: u32,
        dflash_depth: u32,
        max_tree_slots: u32,
        noise_sigma: f32,
    ) -> Result<(), DFlashTreeError<B>> {
        if self.tree_budget > max_tree_slots {
            return Err(DFlashTreeError::InvalidTreeShape(format!(
                "tree budget {} exceeds the selector's {} slots",
                self.tree_budget, max_tree_slots
            )));
        }
        if !(noise_sigma > 0.0 && noise_sigma.is_finite()) {
            return Err(DFlashTreeError::InvalidTreeShape(format!(
                "selector noise_sigma {noise_sigma} must be positive and finite"
            )));
        }
        self.check_tree_depth(block_size, dflash_depth)
    }

    fn check_tree_depth<B: Backend>(
        &self,
        depth_limit: u32,
        dflash_depth: u32,
    ) -> Result<(), DFlashTreeError<B>> {
        if !(2..=depth_limit).contains(&self.max_tree_depth) {
            return Err(DFlashTreeError::InvalidTreeShape(format!(
                "tree max_depth {} is outside 2..={depth_limit}",
                self.max_tree_depth,
            )));
        }
        if self.max_tree_depth > dflash_depth {
            return Err(DFlashTreeError::InvalidTreeShape(format!(
                "tree of max_depth {} needs {} draft rows, dflash depth is {}",
                self.max_tree_depth,
                self.max_tree_depth - 1,
                dflash_depth
            )));
        }
        Ok(())
    }
}

impl<B: Backend> dyn TreeBuilder<B> {
    pub(super) async fn load(
        config: &AnySpeculatorConfig,
        shape: DFlashTfmTreeShape,
        draft: &DraftModel<B>,
        dflash_depth: u32,
        target_embedding: &Embedding<B>,
        tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Box<dyn TreeBuilder<B>>, DFlashSpeculatorLoadError<B>> {
        let head_config = match config {
            AnySpeculatorConfig::DFlashSpeculatorConfig(config) => config.confidence_head_config.as_ref(),
            AnySpeculatorConfig::DFlareSpeculatorConfig(_) => None,
        };
        let check_pool_size = |size| {
            if !(1..=CANDIDATES_MAX.min(draft.vocab_size())).contains(&size) {
                return Err(DFlashSpeculatorLoadError::InvalidCandidatePoolSize(size));
            }
            Ok(())
        };
        // An Argmax override still loads and validates all the checkpoint's adapter tensors.
        let factors = target_embedding.readout_input_hadamard_factors();
        let adapter = tree.subtree("adapter");
        match config.adapter_config() {
            Some(AnyDraftAdapterConfig::WeaverConfig(config)) => {
                let weaver = Weaver::new(draft.vocab_size(), config, factors, &adapter, context).await?;
                check_pool_size(weaver.candidate_pool_size())?;
                let confidence_head = if let Some(config) = head_config {
                    Some(
                        ConfidenceHead::new(
                            config,
                            &tree.subtree("confidence_head"),
                            target_embedding,
                            weaver.max_depth(),
                            context,
                        )
                        .await?,
                    )
                } else {
                    None
                };
                if let Method::Weaver {
                    rounds,
                    expand_per_round,
                    expand_width,
                    prune_sigma,
                } = shape.construction_method
                {
                    // The tree depth counts the root, while Weaver counts edges.
                    shape.check_tree_depth(weaver.max_depth() + 1, dflash_depth)?;
                    return Ok(Box::new(WeaverBuilder {
                        weaver,
                        confidence_head,
                        prune_sigma,
                        shape: WeaverTreeShape {
                            tree_budget: shape.tree_budget,
                            max_depth: shape.max_tree_depth,
                            dflash_depth,
                            rounds,
                            expand_per_round,
                            expand_width,
                            noise_scale: 1.0,
                            prune_noise_scale: None,
                        },
                    }));
                }
            },
            _ if head_config.is_some() => return Err(DFlashSpeculatorLoadError::ConfidenceHeadWithoutWeaver),
            Some(AnyDraftAdapterConfig::CandidateSelectorConfig(config)) => {
                let selector = CandidateSelector::new(
                    target_embedding.model_dim(),
                    target_embedding.vocab_size(),
                    config,
                    factors,
                    &adapter,
                    context,
                )
                .await?;
                check_pool_size(selector.candidate_pool_size())?;
                if let Method::Selector {
                    noise_sigma,
                } = shape.construction_method
                {
                    shape.check_selector(draft.block_size(), dflash_depth, selector.max_tree_slots(), noise_sigma)?;
                    return Ok(Box::new(SelectorBuilder {
                        selector,
                        noise_sigma,
                        tree_budget: shape.tree_budget,
                        max_depth: shape.max_tree_depth,
                    }));
                }
            },
            Some(AnyDraftAdapterConfig::DSparkConfig(_)) => todo!("DSpark adapter"),
            None => {},
        }
        if shape.construction_method != Method::Argmax {
            return Err(DFlashTreeError::MissingAdapter(shape.construction_method).into());
        }
        Ok(Box::new(Argmax {
            sampling: Sampling::new(draft.vocab_size(), DATA_TYPE),
            chain_length: shape.tree_budget - 1,
        }))
    }
}

struct Argmax<B: Backend> {
    sampling: Sampling<B>,
    chain_length: u32,
}

impl<B: Backend> TreeBuilder<B> for Argmax<B> {
    fn candidate_pool_size(&self) -> Option<u32> {
        None
    }

    fn tree_and_frontier_slots(&self) -> u32 {
        0
    }

    fn encode_proposal(
        &self,
        inputs: ProposalInputs<'_, B>,
        command_buffer: &mut B::Encoder,
    ) -> Result<ProposalSource<B>, DFlashTreeError<B>> {
        let sampled = self
            .sampling
            .encode(
                &inputs.draft.dflash_output.logits,
                None::<&B::ConstantBuffer>,
                None::<&B::ConstantBuffer>,
                None::<&B::GlobalGpuBuffer>,
                None::<&B::ConstantBuffer>,
                &BatchTopology::flat(self.chain_length),
                (0..self.chain_length).into(),
                &SamplingMethod::Greedy,
                command_buffer,
            )
            .map_err(DFlashTreeError::Backend)?;
        Ok(ProposalSource::Argmax {
            sampled,
            chain_length: self.chain_length,
        })
    }
}

struct SelectorBuilder<B: Backend> {
    selector: CandidateSelector<B>,
    tree_budget: u32,
    max_depth: u32,
    noise_sigma: f32,
}

impl<B: Backend> TreeBuilder<B> for SelectorBuilder<B> {
    fn candidate_pool_size(&self) -> Option<u32> {
        Some(self.selector.candidate_pool_size())
    }

    fn tree_and_frontier_slots(&self) -> u32 {
        self.tree_budget
    }

    fn encode_proposal(
        &self,
        inputs: ProposalInputs<'_, B>,
        command_buffer: &mut B::Encoder,
    ) -> Result<ProposalSource<B>, DFlashTreeError<B>> {
        let noise_scale = match inputs.sampling_method {
            SamplingMethod::Greedy => 0.0,
            SamplingMethod::Stochastic {
                ..
            } => inputs.temperature() / self.noise_sigma,
        };
        let packed_tree = self.selector.encode_tree(
            &inputs.draft.dflash_output.draft_hidden,
            inputs.draft.candidates.as_ref().expect("selector drafts are ranked"),
            inputs.target_output_token,
            &inputs.depth_seeds(self.max_depth - 1),
            self.tree_budget,
            noise_scale,
            command_buffer,
        )?;
        Ok(ProposalSource::Tree {
            packed_tree,
            frontier: None,
            tree_slot_count: self.tree_budget,
            frontier_capacity: 0,
            max_depth: self.max_depth,
        })
    }
}

struct WeaverBuilder<B: Backend> {
    weaver: Weaver<B>,
    confidence_head: Option<ConfidenceHead<B>>,
    shape: WeaverTreeShape,
    prune_sigma: Option<f32>,
}

impl<B: Backend> TreeBuilder<B> for WeaverBuilder<B> {
    fn candidate_pool_size(&self) -> Option<u32> {
        Some(self.weaver.candidate_pool_size())
    }

    fn tree_and_frontier_slots(&self) -> u32 {
        self.shape.slot_count() * (1 + self.shape.expand_width)
    }

    fn encode_proposal(
        &self,
        inputs: ProposalInputs<'_, B>,
        command_buffer: &mut B::Encoder,
    ) -> Result<ProposalSource<B>, DFlashTreeError<B>> {
        let (head, prune_sigma) = match inputs.sampling_method {
            SamplingMethod::Greedy => (None, None),
            SamplingMethod::Stochastic {
                ..
            } => match &self.confidence_head {
                Some(head) => (Some(head), None),
                None => (None, self.prune_sigma),
            },
        };
        let temperature = inputs.temperature();
        let shape = WeaverTreeShape {
            rounds: self.shape.rounds.min(inputs.remaining_context.unwrap_or(u32::MAX)),
            noise_scale: temperature,
            prune_noise_scale: prune_sigma.map(|sigma| temperature / sigma),
            ..self.shape
        };
        let tree_slot_count = shape.slot_count();
        let frontier_capacity = tree_slot_count * shape.expand_width;
        let EncodedWeaverTree {
            packed_tree,
            frontier,
        } = self.weaver.encode_tree(
            inputs.target_output_norm,
            &inputs.draft.dflash_output.draft_hidden,
            inputs.target_embedding,
            inputs.draft.candidates.as_ref().expect("weaver drafts are ranked"),
            &inputs.depth_seeds(self.weaver.max_depth()),
            inputs.target_output_token,
            shape,
            head,
            command_buffer,
        )?;
        Ok(ProposalSource::Tree {
            packed_tree,
            frontier: Some(frontier),
            tree_slot_count,
            frontier_capacity,
            max_depth: self.shape.max_depth,
        })
    }
}
