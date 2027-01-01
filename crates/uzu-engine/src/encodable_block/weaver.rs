use std::sync::Arc;

use derive_more::Debug;
use thiserror::Error;

use crate::{
    backends::common::{
        Backend, Buffer, BufferMut, BufferRef, CommandBufferEncoding, Kernels,
        gpu_types::weaver::MetadataIdx,
        kernel::{AncestorAttentionKernel, AttentionArguments, AttentionInput, AttentionKernel, attention::KeyBlocks},
    },
    config::weaver::WeaverConfig,
    data_type::DataType,
    encodable_block::{
        confidence_head::ConfidenceHead,
        draft::{
            candidates::DraftCandidates,
            common::DATA_TYPE,
            hidden_unrotation::HiddenUnrotation,
            tree_rounds::{EncodedTree, RoundNodes, TreeRounds, TreeRoundsError, TreeRoundsShape},
        },
        embedding::{Embedding, EmbeddingError},
        linear::{Linear, LinearBlockError, LinearEncodeError, OutputBasis},
        mixer::attention::{KVCache, KVCacheState, rope::RoPE},
        mlp::{MlpBlockNewError, MlpEncodeError},
        normalization::{Normalization, NormalizationNewError, ShortcutMode},
        weaver_layer::{PreparedPrefixAttention, WeaverLayer},
    },
    safetensors::ParameterTree,
    utils::size_for_shape::size_for_shape,
};

pub struct Weaver<B: Backend> {
    token_embedding_norm: Normalization<B>,
    token_embedding_projection: Box<dyn Linear<B>>,
    hidden_state_norm: Normalization<B>,
    hidden_state_projection: Box<dyn Linear<B>>,
    layers: Box<[WeaverLayer<B>]>,
    readout_norm: Normalization<B>,
    readout_query_projection: Box<dyn Linear<B>>,
    hidden_unrotation: Option<HiddenUnrotation<B>>,
    rope: RoPE<B>,
    rounds: TreeRounds<B>,
    model_dim: u32,
    target_model_dim: u32,
}

#[derive(Debug, Error)]
pub enum WeaverNewError<B: Backend> {
    #[error("Attention kernel error: {0}")]
    Attention(#[source] <<B::Kernels as Kernels<B>>::AttentionKernel as AttentionKernel<B>>::Error),
    #[error("linear error: {0}")]
    Linear(#[from] LinearBlockError<B>),
    #[error("mlp error: {0}")]
    Mlp(#[from] MlpBlockNewError<B>),
    #[error("normalization error: {0}")]
    Normalization(#[from] NormalizationNewError<B>),
    #[error("backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("Weaver requires at least one layer")]
    InvalidLayerCount,
    #[error("model_dim must be divisible by num_heads")]
    InvalidHeadConfig,
    #[error("rope head_dim {actual} does not match model_dim / num_heads = {expected}")]
    InvalidRopeHeadDim {
        expected: u32,
        actual: u32,
    },
    #[error("rope max_sequence_length {actual} is too small for max_depth {max_depth} (needs {max_depth} + 1)")]
    InvalidRopeLength {
        max_depth: u32,
        actual: u32,
    },
}

#[derive(Debug, Error)]
pub enum WeaverEncodeError<B: Backend> {
    #[error("backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("tree error: {0}")]
    Tree(#[from] TreeRoundsError<B>),
    #[error("Linear error: {0}")]
    Linear(#[from] LinearEncodeError<B>),
    #[error("MLP error: {0}")]
    Mlp(#[from] MlpEncodeError<B>),
    #[error("Attention kernel error: {0}")]
    Attention(#[source] <<B::Kernels as Kernels<B>>::AttentionKernel as AttentionKernel<B>>::Error),
    #[error("embedding error: {0}")]
    Embedding(#[from] EmbeddingError<B>),
}

impl<B: Backend> Weaver<B> {
    pub async fn new(
        config: &WeaverConfig,
        readout_input_hadamard_factors: Option<Arc<B::GlobalGpuBuffer>>,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, WeaverNewError<B>> {
        if config.num_layers == 0 {
            return Err(WeaverNewError::InvalidLayerCount);
        }
        if config.num_heads == 0 || !config.model_dim.is_multiple_of(config.num_heads) {
            return Err(WeaverNewError::InvalidHeadConfig);
        }
        let head_dim = config.model_dim / config.num_heads;
        if *config.rope_config.head_dim() != head_dim {
            return Err(WeaverNewError::InvalidRopeHeadDim {
                expected: head_dim,
                actual: *config.rope_config.head_dim(),
            });
        }
        if *config.rope_config.max_sequence_length() <= config.max_depth {
            return Err(WeaverNewError::InvalidRopeLength {
                max_depth: config.max_depth,
                actual: *config.rope_config.max_sequence_length(),
            });
        }
        let token_embedding_norm = Normalization::new(
            config.target_embedding_dim,
            DATA_TYPE,
            DATA_TYPE,
            None,
            ShortcutMode::None,
            &config.norm_config,
            &parameter_tree.subtree("embedding_norm"),
            context,
        )
        .await?;
        let hidden_state_norm = Normalization::new(
            config.target_model_dim,
            DATA_TYPE,
            DATA_TYPE,
            None,
            ShortcutMode::None,
            &config.norm_config,
            &parameter_tree.subtree("hidden_state_norm"),
            context,
        )
        .await?;
        let token_embedding_projection = <dyn Linear<B>>::new(
            config.target_embedding_dim,
            config.model_dim,
            DATA_TYPE,
            true,
            &parameter_tree.subtree("embedding_projection"),
            context,
        )
        .await?;
        let layer_parameters = parameter_tree.subtree("blocks");
        let mut layers = Vec::with_capacity(config.num_layers as usize);
        for index in 0..config.num_layers {
            layers.push(
                WeaverLayer::new(index > 0, config, &layer_parameters.subtree(&index.to_string()), context).await?,
            );
        }
        let readout_norm = Normalization::new(
            config.model_dim,
            DATA_TYPE,
            DATA_TYPE,
            None,
            ShortcutMode::AddBeforeNorm,
            &config.norm_config,
            &parameter_tree.subtree("output_norm"),
            context,
        )
        .await?;
        let hidden_state_projection = <dyn Linear<B>>::new(
            config.target_model_dim,
            config.model_dim,
            DATA_TYPE,
            true,
            &parameter_tree.subtree("hidden_state_projection"),
            context,
        )
        .await?;
        let query_projection_tree = parameter_tree.subtree("query_projection");
        // The query output signs must match the tied readout's input signs.
        let output_basis = if readout_input_hadamard_factors.is_some() {
            OutputBasis::Rotated
        } else {
            OutputBasis::Original
        };
        let readout_query_projection = <dyn Linear<B>>::new_mixed_precision(
            config.model_dim,
            config.target_model_dim,
            DATA_TYPE,
            DATA_TYPE,
            DATA_TYPE,
            false,
            output_basis,
            &query_projection_tree,
            context,
        )
        .await?;
        let hidden_unrotation = readout_input_hadamard_factors
            .map(|factors| HiddenUnrotation::new(factors, context))
            .transpose()
            .map_err(WeaverNewError::Backend)?;
        Ok(Self {
            token_embedding_norm,
            token_embedding_projection,
            hidden_state_norm,
            hidden_state_projection,
            layers: layers.into_boxed_slice(),
            readout_norm,
            readout_query_projection,
            hidden_unrotation,
            rope: RoPE::new(&config.rope_config, context).map_err(WeaverNewError::Backend)?,
            rounds: TreeRounds::new(config.max_depth, config.candidate_pool_size, context)
                .map_err(WeaverNewError::Backend)?,
            model_dim: config.model_dim,
            target_model_dim: config.target_model_dim,
        })
    }

    pub fn max_depth(&self) -> u32 {
        self.rounds.max_depth()
    }

    pub fn candidate_pool_size(&self) -> u32 {
        self.rounds.candidate_pool_size()
    }

    fn encode_prefix(
        &self,
        target_hidden: impl BufferRef<B>,
        draft_hidden: impl BufferRef<B>,
        depth: u32,
        command_buffer: &mut B::Encoder,
    ) -> Result<Vec<KVCache<B>>, WeaverEncodeError<B>> {
        let command_buffer = &mut *command_buffer.debug_group("weaver prefix");

        let hidden_row_bytes = size_for_shape(&[self.target_model_dim], DATA_TYPE);
        let mut prefix_hidden = command_buffer
            .allocate_scratch_for_shape(&[depth, self.target_model_dim], DATA_TYPE)
            .map_err(WeaverEncodeError::Backend)?;
        command_buffer
            .encode_copy(target_hidden.subrange(..hidden_row_bytes), prefix_hidden.subrange_mut(..hidden_row_bytes));
        command_buffer.encode_copy(
            draft_hidden.subrange(hidden_row_bytes..depth as usize * hidden_row_bytes),
            prefix_hidden.subrange_mut(hidden_row_bytes..),
        );
        if let Some(unrotation) = &self.hidden_unrotation {
            unrotation.encode(&mut prefix_hidden, depth, self.target_model_dim, command_buffer);
        }
        let normalized_prefix = self
            .hidden_state_norm
            .encode(&prefix_hidden, 0, depth, None, None, command_buffer)
            .map_err(WeaverEncodeError::Backend)?;
        let mut residual_input = self.hidden_state_projection.encode(normalized_prefix, depth, command_buffer)?;
        let (last_layer, preceding_layers) = self.layers.split_last().expect("Weaver must have at least one layer");
        let mut residual_state =
            command_buffer.allocate_scratch(residual_input.size()).map_err(WeaverEncodeError::Backend)?;
        let mut prefix_kv_layers = Vec::with_capacity(self.layers.len());
        for layer in preceding_layers {
            let PreparedPrefixAttention {
                query_codes,
                query_scales,
                kv_cache,
            } = layer.encode_prefix_attention(
                &residual_input,
                &mut residual_state,
                &self.rope,
                depth,
                command_buffer,
            )?;
            let cache = KVCacheState::new(0, None);
            let attention_output = layer
                .prefix_attention
                .encode(
                    AttentionInput {
                        query_codes: &query_codes,
                        query_scales: &query_scales,
                        k_codes: kv_cache.k_codes.as_ref(),
                        k_scales: kv_cache.k_scales.as_ref(),
                        v_codes: kv_cache.v_codes.as_ref(),
                        v_scales: kv_cache.v_scales.as_ref(),
                    },
                    AttentionArguments {
                        suffix_length: depth,
                        trie: None::<&B::ConstantBuffer>,
                        key_blocks: None::<KeyBlocks<&B::ConstantBuffer>>,
                        sinks: None,
                        cache,
                        gate: None::<&B::ConstantBuffer>,
                        relative_logits: None::<&B::ConstantBuffer>,
                    },
                    command_buffer,
                )
                .map_err(WeaverEncodeError::Attention)?;
            residual_input =
                layer.encode_post_attention(attention_output, &mut residual_state, depth, command_buffer)?;
            prefix_kv_layers.push(kv_cache);
        }
        prefix_kv_layers.push(
            last_layer
                .encode_prefix_attention(&residual_input, &mut residual_state, &self.rope, depth, command_buffer)?
                .kv_cache,
        );

        Ok(prefix_kv_layers)
    }

    /// The corrections of the candidates of `nodes`: `[nodes, candidate_pool_size]`.
    fn encode_residuals(
        &self,
        nodes: RoundNodes<'_, B>,
        target_embedding: &Embedding<B>,
        prefix_kv_layers: &[KVCache<B>],
        node_kv_layers: &mut [KVCache<B>],
        shape: &TreeRoundsShape,
        command_buffer: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, WeaverEncodeError<B>> {
        // Embed the nodes' tokens and run every layer against the prefix KV and each node's ancestors.
        let token_embedding = target_embedding.encode_lookup(nodes.token_ids, nodes.count, command_buffer)?;
        let normalized_embedding = self
            .token_embedding_norm
            .encode(&token_embedding, 0, nodes.count, None, None, command_buffer)
            .map_err(WeaverEncodeError::Backend)?;
        let mut residual_input =
            self.token_embedding_projection.encode(normalized_embedding, nodes.count, command_buffer)?;
        let mut residual_state =
            command_buffer.allocate_scratch(residual_input.size()).map_err(WeaverEncodeError::Backend)?;
        let metadata_field_bytes = size_for_shape(&[nodes.count], DataType::U32);
        for ((layer, prefix_kv), node_kv) in self.layers.iter().zip(prefix_kv_layers).zip(node_kv_layers) {
            let input = layer
                .pre_attention_norm
                .encode(&residual_input, 0, nodes.count, Some(&mut residual_state), None, command_buffer)
                .map_err(WeaverEncodeError::Backend)?;
            let current_qkv = layer.qkv_projection.encode(input, nodes.count, command_buffer)?;
            let mut attention_output = command_buffer
                .allocate_scratch_for_shape(&[nodes.count, self.model_dim], DATA_TYPE)
                .map_err(WeaverEncodeError::Backend)?;
            layer.ancestor_attention.encode(
                prefix_kv.k_codes.as_ref(),
                prefix_kv.k_scales.as_ref(),
                prefix_kv.v_codes.as_ref(),
                prefix_kv.v_scales.as_ref(),
                node_kv.k_codes.as_mut(),
                node_kv.k_scales.as_mut(),
                node_kv.v_codes.as_mut(),
                node_kv.v_scales.as_mut(),
                &current_qkv,
                &self.rope.inverse_frequencies,
                nodes.metadata,
                nodes.ancestor_indices,
                nodes.metadata.subrange(MetadataIdx::AncestorCount as usize * metadata_field_bytes..),
                nodes.metadata.subrange(MetadataIdx::TreeSlot as usize * metadata_field_bytes..),
                &mut attention_output,
                nodes.count,
                shape.dflash_depth,
                self.max_depth(),
                shape.slot_count(),
                layer.max_depth,
                self.rope.scale,
                layer.attention_scale,
                command_buffer,
            );
            residual_input =
                layer.encode_post_attention(attention_output, &mut residual_state, nodes.count, command_buffer)?;
        }

        let normalized_output = self
            .readout_norm
            .encode(&residual_input, 0, nodes.count, Some(&mut residual_state), None, command_buffer)
            .map_err(WeaverEncodeError::Backend)?;
        let query = self.readout_query_projection.encode(normalized_output, nodes.count, command_buffer)?;
        Ok(target_embedding.encode_readout(
            &query,
            nodes.count,
            self.candidate_pool_size(),
            Some(nodes.candidate_ids),
            false,
            command_buffer,
        )?)
    }

    pub fn encode_tree(
        &self,
        target_hidden: impl BufferRef<B>,
        draft_hidden: impl BufferRef<B>,
        target_embedding: &Embedding<B>,
        candidates: &DraftCandidates<B>,
        depth_seeds: &[u64],
        root_token: impl BufferRef<B>,
        shape: &TreeRoundsShape,
        confidence_head: Option<&ConfidenceHead<B>>,
        command_buffer: &mut B::Encoder,
    ) -> Result<EncodedTree<B>, WeaverEncodeError<B>> {
        let command_buffer = &mut *command_buffer.debug_group("weaver tree");
        self.rounds.validate(shape, depth_seeds)?;
        let prefix_kv_layers = self.encode_prefix(target_hidden, draft_hidden, shape.dflash_depth, command_buffer)?;
        // One KV slot per tree slot.
        let mut node_kv_layers = prefix_kv_layers
            .iter()
            .map(|prefix| KVCache::allocate_scratch(prefix.layout, shape.slot_count(), command_buffer))
            .collect::<Result<Vec<_>, _>>()
            .map_err(WeaverEncodeError::Backend)?;
        self.rounds.encode(
            draft_hidden,
            candidates,
            depth_seeds,
            root_token,
            shape,
            confidence_head,
            |nodes, command_buffer| {
                self.encode_residuals(
                    nodes,
                    target_embedding,
                    &prefix_kv_layers,
                    &mut node_kv_layers,
                    shape,
                    command_buffer,
                )
            },
            command_buffer,
        )
    }
}
