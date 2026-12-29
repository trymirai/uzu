use derive_more::Debug;
use thiserror::Error;

use crate::{
    backends::common::{
        Backend, BufferMut, BufferRef, CommandBufferEncoding, GpuBuffer, Kernels, Subbuffer,
        gpu_types::{
            qkv_norm::{QKVL2Op, QKVNormParams},
            rope::RoPEKind,
        },
        kernel::{
            AttentionArguments, AttentionInput, AttentionKernel, AttentionKernelConfig, AttentionPrepareKernel,
            attention::{KeyBlocks, TokenLogitBiasConfig},
        },
    },
    config::{
        normalization::UpcastMode,
        rope::AnyRoPEConfig,
        token_mixer::{
            attention::{AttentionConfig, HeadNormConfig, LogScalingConfig, ProjectionLayout},
            sparse_attention::SparseAttentionIndexerConfig,
        },
    },
    data_type::DataType,
    encodable_block::{
        batch_topology::{BatchKind, BatchTopology},
        cell_grid::CellGrid,
        convolution::ConvolutionNewError,
        linear::{InputRhtParameters, Linear, LinearBlockError, LinearEncodeError},
        mixer::{
            Mixer, MixerEncodeError, MixerState,
            attention::{
                rope::RoPE,
                stacked::{StackedProjection, StackedProjections},
            },
        },
        residual::SublayerInput,
    },
    safetensors::{ParameterLoaderError, ParameterTree},
    utils::{maybe_mut::MaybeMut, size_for_shape::size_for_shape},
};

mod indexer;
mod stacked;
mod state;

use indexer::Indexer;
pub use state::{ATTENTION_SUFFIX_CAPACITY, AttentionState, KVCache, KVCacheState};

pub mod rope;

pub struct Attention<B: Backend> {
    indexer: Option<Indexer<B>>,
    head_dim: u32,
    num_q_heads: u32,
    num_groups: u32,
    num_kv_heads: Option<u32>,
    ring_capacity: Option<u32>,
    rope: Option<RoPE<B>>,
    data_type: DataType,
    has_gate: bool,
    projection_dim: u32,
    gate_offset: u32,
    projection: Box<dyn Linear<B>>,
    qkv_norm_params: QKVNormParams,
    qkv_norm_scales: [Option<B::GlobalGpuBuffer>; 3],
    prepare: <B::Kernels as Kernels<B>>::AttentionPrepareKernel,
    prepare_trie: <B::Kernels as Kernels<B>>::AttentionPrepareKernel,
    prepare_kv_only: <B::Kernels as Kernels<B>>::AttentionPrepareKernel,
    prepare_kv_only_trie: <B::Kernels as Kernels<B>>::AttentionPrepareKernel,
    log_scaling: Option<LogScalingConfig>,
    sinks: Option<B::GlobalGpuBuffer>,
    kernel: <B::Kernels as Kernels<B>>::AttentionKernel,
    out_projection: Box<dyn Linear<B>>,
    stacked: Option<StackedProjection<B>>,
}

enum Projections<'a, B: Backend> {
    Fused(Subbuffer<'a, B::ScratchBuffer, false>),
    Stacked(&'a StackedProjection<B>, StackedProjections<B>),
}

#[derive(Debug, Error)]
pub enum AttentionNewError<B: Backend> {
    #[error("Sparse attention indexer is not supported by this backend")]
    IndexerNotSupported,
    #[error("Attention kernel error: {0}")]
    Kernel(#[source] <<B::Kernels as Kernels<B>>::AttentionKernel as AttentionKernel<B>>::Error),
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("Parameter loader error: {0}")]
    ParameterLoader(#[from] ParameterLoaderError<B>),
    #[error("Linear error: {0}")]
    Linear(#[from] LinearBlockError<B>),
    #[error("Convolution error: {0}")]
    Convolution(#[from] ConvolutionNewError<B>),
    #[error("Unsupported attention configuration: {0}")]
    UnsupportedConfiguration(&'static str),
}

#[derive(Debug, Error)]
pub enum AttentionEncodeError<B: Backend> {
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("Linear error: {0}")]
    Linear(#[from] LinearEncodeError<B>),
    #[error("Attention kernel error: {0}")]
    Kernel(#[source] <<B::Kernels as Kernels<B>>::AttentionKernel as AttentionKernel<B>>::Error),
}

impl<B: Backend> Attention<B> {
    pub async fn new(
        hidden_dim: u32,
        data_type: DataType,
        rope_config: Option<&AnyRoPEConfig>,
        config: &AttentionConfig,
        indexer_config: Option<&SparseAttentionIndexerConfig>,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<(Self, Option<InputRhtParameters<B>>), AttentionNewError<B>> {
        let rope = rope_config
            .map(|rope_config| RoPE::new(rope_config, context))
            .transpose()
            .map_err(AttentionNewError::Backend)?;
        let indexer = if let Some(indexer_config) = indexer_config {
            assert_eq!(data_type, DataType::BF16, "sparse attention requires bf16");
            assert!(
                config.is_causal
                    && !config.is_kv_sharing
                    && !config.has_sinks
                    && !config.has_qkvg_biases
                    && config.sliding_window_size.is_none(),
                "sparse attention requires causal, no KV sharing, sinks, biases or sliding window"
            );
            Some(
                Indexer::new(
                    indexer_config.clone(),
                    rope.as_ref().expect("sparse attention requires RoPE"),
                    &parameter_tree.subtree("indexer"),
                    context,
                )
                .await?,
            )
        } else {
            None
        };
        let attention_tree = indexer.as_ref().map(|_| parameter_tree.subtree("attention"));
        let parameter_tree = attention_tree.as_ref().unwrap_or(parameter_tree);
        let projection_dim = match &config.stacked_projection_config {
            Some(stacked_config) => StackedProjection::<B>::query_stack_dim(config, stacked_config),
            None => config.qkvg_head_count() * config.head_dim + indexer.as_ref().map_or(0, Indexer::projection_dim),
        };
        let projection_tree = parameter_tree.subtree("qkvg_projection");
        let (projection, in_projection_input_hadamard_factors) = if config
            .stacked_projection_config
            .as_ref()
            .is_some_and(|stacked_config| matches!(stacked_config.layout, ProjectionLayout::GroupedWithConvTaps))
        {
            let projection = <dyn Linear<B>>::new(
                hidden_dim,
                projection_dim,
                data_type,
                config.has_qkvg_biases,
                &projection_tree,
                context,
            )
            .await?;
            (projection, None)
        } else {
            <dyn Linear<B>>::new_with_input_rht(
                hidden_dim,
                projection_dim,
                data_type,
                config.has_qkvg_biases,
                &projection_tree,
                context,
            )
            .await?
        };
        let out_projection = <dyn Linear<B>>::new(
            config.num_heads * config.head_dim,
            hidden_dim,
            data_type,
            config.has_out_biases,
            &parameter_tree.subtree("out_projection"),
            context,
        )
        .await?;
        let stacked = match &config.stacked_projection_config {
            Some(stacked_config) => Some(
                StackedProjection::new(hidden_dim, data_type, config, stacked_config, parameter_tree, context).await?,
            ),
            None => None,
        };
        let attention = Self::from_parts(
            data_type,
            rope,
            config,
            projection,
            out_projection,
            indexer,
            stacked,
            parameter_tree,
            context,
        )
        .await?;
        Ok((attention, in_projection_input_hadamard_factors))
    }

    pub async fn with_projections(
        data_type: DataType,
        rope: Option<RoPE<B>>,
        config: &AttentionConfig,
        projection: Box<dyn Linear<B>>,
        out_projection: Box<dyn Linear<B>>,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, AttentionNewError<B>> {
        Self::from_parts(data_type, rope, config, projection, out_projection, None, None, parameter_tree, context).await
    }

    async fn from_parts(
        data_type: DataType,
        rope: Option<RoPE<B>>,
        config: &AttentionConfig,
        projection: Box<dyn Linear<B>>,
        out_projection: Box<dyn Linear<B>>,
        indexer: Option<Indexer<B>>,
        stacked: Option<StackedProjection<B>>,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, AttentionNewError<B>> {
        if config.logit_soft_cap.is_some() {
            todo!("attention logit soft capping");
        }
        if config.stacked_projection_config.is_some() && stacked.is_none() {
            return Err(AttentionNewError::UnsupportedConfiguration("stacked projections with external projections"));
        }
        if indexer.is_some() && stacked.is_some() {
            return Err(AttentionNewError::UnsupportedConfiguration("sparse attention with stacked projections"));
        }

        let is_kv_sharing = config.is_kv_sharing;

        let head_dim = config.head_dim;
        let num_groups = config.num_groups;
        let num_q_heads = config.num_heads;
        let num_kv_heads = (!is_kv_sharing).then_some(num_groups);

        let is_causal = config.is_causal;
        let sliding_window_size = config.sliding_window_size;

        let query_norm_config = config.query_norm_config.clone();
        // TODO: Fix lalamo config, those two must be None if kv sharing.
        let key_norm_config = (!is_kv_sharing).then(|| config.key_norm_config.clone()).flatten();
        let value_norm_config =
            (!is_kv_sharing).then(|| config.value_norm_config().map(HeadNormConfig::Normalization)).flatten();
        let mut qkv_norm_params = QKVNormParams::default();
        let mut qkv_norm_scales = [None, None, None];
        for (i, (config, name)) in
            [(query_norm_config, "query_norm"), (key_norm_config, "key_norm"), (value_norm_config, "value_norm")]
                .into_iter()
                .enumerate()
        {
            match config {
                None => {},
                Some(HeadNormConfig::L2Clip(config)) => {
                    qkv_norm_params.op[i] = QKVL2Op::Clip as u32;
                    qkv_norm_params.epsilon[i] = config.epsilon;
                    qkv_norm_params.clip_threshold[i] = config.threshold;
                },
                Some(HeadNormConfig::Normalization(config)) => {
                    qkv_norm_params.op[i] = QKVL2Op::RmsNorm as u32;
                    qkv_norm_params.full_layer[i] = u32::from(config.upcast_mode == UpcastMode::FullLayer);
                    qkv_norm_params.epsilon[i] = config.epsilon;
                    qkv_norm_params.scale_offset[i] = config.scale_offset.unwrap_or(0.0);
                    if config.has_scale {
                        qkv_norm_scales[i] =
                            Some(parameter_tree.subtree(name).read_buffer("scales", &[head_dim], DataType::F32).await?);
                    }
                },
            }
        }

        let sinks = if config.has_sinks && stacked.is_none() {
            Some(parameter_tree.read_buffer("sinks", &[num_q_heads], data_type).await?)
        } else {
            None
        };

        assert!(sliding_window_size.is_none_or(|size| size > 0), "zero sliding window size");
        let ring_capacity = sliding_window_size;
        let is_kv_cache_ring = ring_capacity.is_some();

        let (projection_dim, gate_offset) = match &config.stacked_projection_config {
            Some(stacked_config) => {
                (StackedProjection::<B>::query_stack_dim(config, stacked_config), num_q_heads * head_dim)
            },
            None => {
                let projection_dim =
                    config.qkvg_head_count() * config.head_dim + indexer.as_ref().map_or(0, Indexer::projection_dim);
                (projection_dim, projection_dim - num_q_heads * head_dim)
            },
        };
        let kernel = <B::Kernels as Kernels<B>>::AttentionKernel::new(
            context,
            AttentionKernelConfig {
                head_dim,
                num_groups,
                num_q_heads,
                has_sinks: config.has_sinks,
                gate_row_stride: config.has_gate.then_some(projection_dim),
                is_kv_cache_ring,
                is_causal,
                sliding_window_size,
                scale: config.scale,
                data_type,
                sparse_compression_ratio: indexer.as_ref().map(|indexer| indexer.config.compression_ratio),
                token_logit_bias: stacked.as_ref().map(|stacked| TokenLogitBiasConfig {
                    sink_row_stride: projection_dim,
                    relative_extent: stacked.relative_bias.extent,
                }),
            },
        )
        .map_err(AttentionNewError::Kernel)?;

        let rope_kind = rope.as_ref().map_or(RoPEKind::None, RoPE::kind);
        let rope_class_rows = rope.as_ref().map_or(0, RoPE::class_rows);
        let new_prepare =
            |append_kv: bool, has_queries: bool, has_trie: bool, stacked: Option<&StackedProjection<B>>| {
                let relative_bias = stacked.map(|stacked| &stacked.relative_bias);
                let log_scaling = config.log_scaling_config.as_ref().filter(|_| has_queries);
                <B::Kernels as Kernels<B>>::AttentionPrepareKernel::new(
                    context,
                    data_type,
                    head_dim,
                    rope_kind,
                    rope_class_rows,
                    rope.as_ref().map(|rope| rope.dim),
                    num_groups,
                    kernel.kv_layout().backend_opaque_layout,
                    append_kv,
                    has_queries,
                    has_queries && qkv_norm_scales[0].is_some(),
                    qkv_norm_scales[1].is_some(),
                    qkv_norm_scales[2].is_some(),
                    false,
                    0,
                    has_trie,
                    stacked.is_some(),
                    relative_bias.map(|relative_bias| relative_bias.num_channels),
                    relative_bias.map(|relative_bias| relative_bias.extent),
                    stacked.map(|stacked| stacked.relative_offset),
                    relative_bias.map(|relative_bias| relative_bias.clip_config.threshold),
                    relative_bias.map(|relative_bias| relative_bias.clip_config.epsilon),
                    log_scaling.is_some(),
                    log_scaling.map(|log_scaling| log_scaling.alpha),
                    log_scaling.map(|log_scaling| log_scaling.position_floor),
                )
                .map_err(AttentionNewError::Backend)
            };
        let prepare = new_prepare(!is_kv_sharing && stacked.is_none(), true, false, stacked.as_ref())?;
        let prepare_trie = new_prepare(!is_kv_sharing && stacked.is_none(), true, true, stacked.as_ref())?;
        let prepare_kv_only = new_prepare(!is_kv_sharing, false, false, None)?;
        let prepare_kv_only_trie = new_prepare(!is_kv_sharing, false, true, None)?;

        Ok(Self {
            indexer,
            head_dim,
            num_q_heads,
            num_groups,
            num_kv_heads,
            ring_capacity,
            rope,
            data_type,
            has_gate: config.has_gate,
            projection_dim,
            gate_offset,
            projection,
            qkv_norm_params,
            qkv_norm_scales,
            prepare,
            prepare_trie,
            prepare_kv_only,
            prepare_kv_only_trie,
            log_scaling: config.log_scaling_config.clone(),
            sinks,
            kernel,
            out_projection,
            stacked,
        })
    }

    pub(crate) fn head_dim(&self) -> u32 {
        self.head_dim
    }

    pub(crate) fn num_kv_heads(&self) -> Option<u32> {
        self.num_kv_heads
    }

    pub(crate) fn ring_capacity(&self) -> Option<u32> {
        self.ring_capacity
    }

    pub(crate) fn rope(&self) -> Option<&RoPE<B>> {
        self.rope.as_ref()
    }

    pub(crate) fn has_indexer(&self) -> bool {
        self.indexer.is_some()
    }

    pub(crate) fn has_stacked(&self) -> bool {
        self.stacked.is_some()
    }

    pub(crate) fn kv_layout(&self) -> crate::backends::common::kernel::kv_layout::KVLayout {
        self.kernel.kv_layout()
    }

    fn attend(
        &self,
        hidden: SublayerInput<B>,
        batch_dim: &BatchTopology<B>,
        state: Option<MaybeMut<AttentionState<B>>>,
        command_buffer: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, AttentionEncodeError<B>> {
        let suffix_length = batch_dim.size();
        let qkvg;
        let projections = match (&self.stacked, hidden) {
            (Some(stacked), hidden) => Projections::Stacked(
                stacked,
                stacked.project(self.projection.as_ref(), hidden, suffix_length, command_buffer)?,
            ),
            (None, SublayerInput::Single(hidden)) => {
                qkvg = self.projection.encode(hidden, suffix_length, command_buffer)?;
                Projections::Fused(qkvg.subrange(..))
            },
            (None, SublayerInput::StackedQkv(_)) => unreachable!("rejected in TransformerLayer::new"),
        };
        let attention_output = self.attend_projected(&projections, batch_dim, state, command_buffer)?;
        Ok(self.out_projection.encode(attention_output, suffix_length, command_buffer)?)
    }

    /// Attends within each window as within a separate image. `hidden` has the rows of the windows one after another.
    pub fn encode_windows(
        &self,
        hidden: B::ScratchBuffer,
        windows: &[CellGrid],
        command_buffer: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, AttentionEncodeError<B>> {
        assert!(self.stacked.is_none(), "window attention doesn't support stacked projections");

        let command_buffer = &mut *command_buffer.debug_group("window attention");
        let row_count = windows.iter().map(|window| window.cell_count()).sum::<u32>();
        let qkvg = self.projection.encode(hidden, row_count, command_buffer)?;
        let mut output = command_buffer
            .allocate_scratch_for_shape(&[row_count, self.num_q_heads, self.head_dim], self.data_type)
            .map_err(AttentionEncodeError::Backend)?;

        let qkvg_row_size = size_for_shape(&[self.projection_dim], self.data_type);
        let output_row_size = size_for_shape(&[self.num_q_heads, self.head_dim], self.data_type);
        let mut start = 0;
        for &window in windows {
            let window_rows = window.cell_count();
            let end = start + window_rows as usize;
            let window_output = self.attend_projected(
                &Projections::Fused(qkvg.subrange(start * qkvg_row_size..end * qkvg_row_size)),
                &BatchTopology::image(window, 0..window_rows),
                None,
                command_buffer,
            )?;
            command_buffer.encode_copy(
                window_output.subrange(..window_rows as usize * output_row_size),
                output.subrange_mut(start * output_row_size..end * output_row_size),
            );
            start = end;
        }

        Ok(self.out_projection.encode(output, row_count, command_buffer)?)
    }

    /// Attention between the input and output projections
    fn attend_projected(
        &self,
        projections: &Projections<'_, B>,
        batch_dim: &BatchTopology<B>,
        mut state: Option<MaybeMut<AttentionState<B>>>,
        command_buffer: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, AttentionEncodeError<B>> {
        let suffix_length = batch_dim.size();
        let query_projection = match projections {
            Projections::Fused(qkvg) => *qkvg,
            Projections::Stacked(_, projections) => projections.query.subrange(..),
        };

        let gate = self
            .has_gate
            .then(|| query_projection.subrange(self.gate_offset as usize * self.data_type.size_in_bytes()..));

        // Allocated before the indexer so they can't alias the block scores RadixTopK still reads (a false barrier).
        let query_count = self.num_q_heads as usize * suffix_length as usize;
        let mut queries = command_buffer
            .allocate_scratch(query_count * self.head_dim as usize)
            .map_err(AttentionEncodeError::Backend)?;
        let mut query_scales = command_buffer
            .allocate_scratch(query_count * DataType::BF16.size_in_bytes())
            .map_err(AttentionEncodeError::Backend)?;
        let key_blocks = if let Some(indexer) = &self.indexer {
            let Some(MaybeMut::Mut(state)) = state.as_mut() else {
                panic!("sparse attention requires mutable state");
            };
            let Projections::Fused(qkvg) = projections else {
                unreachable!("rejected in Self::from_parts")
            };
            let cache = state.cache();
            let indexer_offset = ((self.num_q_heads + 2 * self.num_groups) * self.head_dim) as usize;
            indexer
                .encode(
                    state.indexer.as_mut().expect("missing indexer state"),
                    qkvg.subrange(indexer_offset * self.data_type.size_in_bytes()..),
                    self.projection_dim,
                    self.rope.as_ref().unwrap(),
                    batch_dim,
                    cache,
                    command_buffer,
                )
                .map_err(AttentionEncodeError::Backend)?
        } else {
            None
        };
        let mut scratch_kv;
        let (mut kv, cache, conv_state) = match state {
            Some(MaybeMut::Mut(state)) => {
                let cache = state.cache();
                (MaybeMut::Mut(&mut state.kv), cache, state.conv.as_mut())
            },
            Some(MaybeMut::Const(state)) => (MaybeMut::Const(&state.kv), state.cache(), None),
            None => {
                assert!(self.num_kv_heads.is_some(), "stateless query-only attention");
                assert!(batch_dim.is_flat(), "stateless attention doesn't support trie");
                scratch_kv = KVCache::allocate_scratch(self.kernel.kv_layout(), suffix_length, command_buffer)
                    .map_err(AttentionEncodeError::Backend)?;
                (MaybeMut::Mut(&mut scratch_kv), KVCacheState::new(0, self.ring_capacity), None)
            },
        };

        let trie = batch_dim.nodes();
        let (prepare, prepare_kv_only) = if trie.is_some() {
            (&self.prepare_trie, &self.prepare_kv_only_trie)
        } else {
            (&self.prepare, &self.prepare_kv_only)
        };
        let mut relative_logits_buffer;
        let (sinks, relative_logits) = match projections {
            Projections::Fused(qkvg) => {
                self.prepare(
                    prepare,
                    *qkvg,
                    self.projection_dim,
                    Some((&mut queries, &mut query_scales)),
                    None,
                    &mut kv,
                    cache,
                    batch_dim.kind(),
                    suffix_length,
                    trie,
                    self.qkv_norm_scales[1].as_ref(),
                    command_buffer,
                );
                (self.sinks.as_ref().map(|sinks| (sinks as &dyn GpuBuffer<B>).subrange(..)), None)
            },
            Projections::Stacked(stacked, projections) => {
                if let MaybeMut::Mut(kv) = &mut kv {
                    let key_values = stacked
                        .encode_key_values(projections, conv_state, batch_dim, command_buffer)
                        .map_err(AttentionEncodeError::Backend)?;
                    self.prepare(
                        prepare_kv_only,
                        &key_values,
                        2 * stacked.key_value_dim,
                        None,
                        None,
                        &mut MaybeMut::Mut(&mut **kv),
                        cache,
                        batch_dim.kind(),
                        suffix_length,
                        trie,
                        self.qkv_norm_scales[1].as_ref(),
                        command_buffer,
                    );
                }
                relative_logits_buffer = command_buffer
                    .allocate_scratch_for_shape(
                        &[suffix_length, self.num_q_heads, stacked.relative_bias.extent],
                        DataType::BF16,
                    )
                    .map_err(AttentionEncodeError::Backend)?;
                self.prepare(
                    prepare,
                    &projections.query,
                    self.projection_dim,
                    Some((&mut queries, &mut query_scales)),
                    Some((&stacked.relative_profiles, &mut relative_logits_buffer)),
                    &mut MaybeMut::Const(&*kv),
                    cache,
                    batch_dim.kind(),
                    suffix_length,
                    trie,
                    self.qkv_norm_scales[1].as_ref(),
                    command_buffer,
                );
                (Some(stacked.sinks(projections)), Some((&relative_logits_buffer as &dyn GpuBuffer<B>).subrange(..)))
            },
        };

        let input = AttentionInput {
            query_codes: &queries,
            query_scales: &query_scales,
            k_codes: kv.k_codes.as_ref(),
            k_scales: kv.k_scales.as_ref(),
            v_codes: kv.v_codes.as_ref(),
            v_scales: kv.v_scales.as_ref(),
        };
        self.kernel
            .encode(
                input,
                AttentionArguments {
                    suffix_length,
                    trie,
                    key_blocks: key_blocks.as_ref().map(|blocks| KeyBlocks {
                        query_blocks: &blocks.query_blocks,
                        blocks_per_query: blocks.blocks_per_query,
                    }),
                    sinks,
                    cache,
                    gate,
                    relative_logits,
                },
                command_buffer,
            )
            .map_err(AttentionEncodeError::Kernel)
    }

    /// Appends `batch_dim` rows of projected keys and values, `row_stride` elements apart.
    pub fn append_projected_kv(
        &self,
        key_value: impl BufferRef<B>,
        row_stride: u32,
        batch_dim: u32,
        key_norm_scales: Option<&B::GlobalGpuBuffer>,
        state: &mut AttentionState<B>,
        command_buffer: &mut B::Encoder,
    ) -> Result<(), B::Error> {
        assert!(self.stacked.is_none(), "projected key/values bypass the key/value convolutions");
        let cache = state.cache();
        let batch_dim = BatchTopology::flat(batch_dim);
        let kv = &mut MaybeMut::Mut(&mut state.kv);
        self.prepare(
            &self.prepare_kv_only,
            key_value,
            row_stride,
            None,
            None,
            kv,
            cache,
            batch_dim.kind(),
            batch_dim.size(),
            None,
            key_norm_scales.or(self.qkv_norm_scales[1].as_ref()),
            command_buffer,
        );
        state.encode_accept(&batch_dim, &(0..batch_dim.size()).collect::<Box<[u32]>>(), command_buffer)?;
        Ok(())
    }

    fn prepare(
        &self,
        prepare: &<B::Kernels as Kernels<B>>::AttentionPrepareKernel,
        qkvg: impl BufferRef<B>,
        input_row_stride: u32,
        queries: Option<(&mut B::ScratchBuffer, &mut B::ScratchBuffer)>,
        relative_bias: Option<(&B::GlobalGpuBuffer, &mut B::ScratchBuffer)>,
        kv: &mut MaybeMut<'_, KVCache<B>>,
        cache: KVCacheState,
        batch_kind: &BatchKind<B>,
        suffix_length: u32,
        trie: Option<&B::GlobalGpuBuffer>,
        key_norm_scales: Option<&B::GlobalGpuBuffer>,
        command_buffer: &mut B::Encoder,
    ) {
        assert_eq!(kv.layout, self.kernel.kv_layout(), "shared KV layout mismatch");
        let rope = self.rope.as_ref().map(|rope| rope.arguments(batch_kind, cache));
        let (k_codes, k_scales, v_codes, v_scales) = match kv {
            MaybeMut::Mut(kv) => (
                Some(kv.k_codes.as_mut()),
                Some(kv.k_scales.as_mut()),
                Some(kv.v_codes.as_mut()),
                Some(kv.v_scales.as_mut()),
            ),
            MaybeMut::Const(_) => (None, None, None, None),
        };
        let (query_codes, query_scales) = queries.unzip();
        let (relative_profiles, relative_logits) = relative_bias.unzip();
        let has_queries = query_codes.is_some();
        let num_q_heads = if has_queries {
            self.num_q_heads
        } else {
            0
        };

        prepare.encode(
            qkvg,
            query_codes,
            query_scales,
            k_codes,
            k_scales,
            v_codes,
            v_scales,
            rope.as_ref().map(|rope| rope.inverse_frequencies),
            self.qkv_norm_scales[0].as_ref().filter(|_| has_queries),
            key_norm_scales,
            self.qkv_norm_scales[2].as_ref(),
            None::<&B::GlobalGpuBuffer>,
            None::<&mut B::GlobalGpuBuffer>,
            self.qkv_norm_params,
            num_q_heads,
            rope.as_ref().map(|rope| rope.scale),
            rope.as_ref().map(|rope| rope.position_offset),
            rope.and_then(|rope| rope.grid),
            cache.prefix_len(),
            input_row_stride,
            suffix_length,
            None,
            (has_queries && self.log_scaling.is_some()).then(|| cache.sequential_rope_position()),
            trie,
            None::<&mut B::GlobalGpuBuffer>,
            relative_profiles,
            relative_logits,
            command_buffer,
        );
    }
}

impl<B: Backend> Mixer<B> for Attention<B> {
    fn max_context_length(&self) -> Option<u32> {
        self.rope.as_ref().map(|rope| rope.max_sequence_length)
    }

    fn create_empty_state(
        &self,
        max_context_length: Option<u32>,
        context: &B::Context,
    ) -> Result<Box<dyn MixerState<B>>, B::Error> {
        Ok(Box::new(AttentionState::create_empty(self, max_context_length, context)?))
    }

    fn encode(
        &self,
        hidden: SublayerInput<B>,
        batch_dim: &BatchTopology<B>,
        state: Option<MaybeMut<dyn MixerState<B>>>,
        command_buffer: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, MixerEncodeError<B>> {
        let command_buffer = &mut *command_buffer.debug_group("attention");

        let state =
            state.map(|state| state.downcast::<AttentionState<B>>().expect("incorrect type of attention state"));
        let output = self.attend(hidden, batch_dim, state, command_buffer)?;

        Ok(output)
    }
}
