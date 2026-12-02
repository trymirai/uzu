use crate::{
    backends::common::{
        Backend, BufferMut, BufferRef, CommandBufferEncoding, Context, GpuBuffer, Kernels,
        gpu_types::{
            qkv_norm::{QKVL2Op, QKVNormParams},
            rope::RoPEKind,
        },
        kernel::{
            AttentionPrepareKernel, IndexerCacheUpdateKernel,
            attention::KeyBlocks,
            indexer::IndexerKernel,
            kv_layout::{KVLayout, KVPlane},
            radix_top_k_small::MAX_K,
        },
    },
    config::{
        normalization::{NormalizationConfig, UpcastMode},
        token_mixer::sparse_attention::SparseAttentionIndexerConfig,
    },
    data_type::DataType,
    encodable_block::{
        batch_topology::BatchTopology,
        mixer::attention::{
            ATTENTION_SUFFIX_CAPACITY, AttentionNewError, KVCacheState,
            rope::RoPE,
            state::{allocate_sparse_or_dense, map_sparse},
        },
    },
    model_state::{StateAllocationError, StateError, StateTransfer},
    safetensors::ParameterTree,
};

pub struct Indexer<B: Backend> {
    pub config: SparseAttentionIndexerConfig,
    norm_params: QKVNormParams,
    query_norm_scales: Option<B::GlobalGpuBuffer>,
    key_norm_scales: Option<B::GlobalGpuBuffer>,
    prepare: [[<B::Kernels as Kernels<B>>::AttentionPrepareKernel; 2]; 2],
    kernel: <B::Kernels as Kernels<B>>::IndexerKernel,
}

impl<B: Backend> Indexer<B> {
    pub async fn new(
        config: SparseAttentionIndexerConfig,
        rope: &RoPE<B>,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, AttentionNewError<B>> {
        if !<B::Kernels as Kernels<B>>::IndexerKernel::is_supported(context) {
            return Err(AttentionNewError::IndexerNotSupported);
        }
        assert!(
            (1..=ATTENTION_SUFFIX_CAPACITY).contains(&config.compression_ratio)
                && config.token_budget.is_multiple_of(config.compression_ratio)
        );
        assert!((1..=MAX_K).contains(&(config.token_budget / config.compression_ratio)) && rope.dim <= config.head_dim);
        let mut norm_params = QKVNormParams::default();
        let mut load_norm = async |slot: usize, norm: &NormalizationConfig, name: &str| {
            assert!(!norm.subtract_mean && !norm.has_biases, "indexer requires RMS normalization");
            norm_params.op[slot] = QKVL2Op::RmsNorm as u32;
            norm_params.full_layer[slot] = u32::from(norm.upcast_mode == UpcastMode::FullLayer);
            norm_params.epsilon[slot] = norm.epsilon;
            norm_params.scale_offset[slot] = norm.scale_offset.unwrap_or(0.0);
            Ok::<_, AttentionNewError<B>>(if norm.has_scale {
                Some(parameter_tree.subtree(name).read_buffer("scales", &[config.head_dim], DataType::F32).await?)
            } else {
                None
            })
        };
        let query_norm_scales = load_norm(0, &config.query_norm_config, "query_norm").await?;
        let key_norm_scales = load_norm(1, &config.key_norm_config, "key_norm").await?;
        let prepare = |has_queries, has_trie| {
            <B::Kernels as Kernels<B>>::AttentionPrepareKernel::new(
                context,
                DataType::BF16,
                config.head_dim,
                rope.kind(),
                Some(rope.dim),
                1,
                0,
                true,
                has_queries,
                has_queries && query_norm_scales.is_some(),
                key_norm_scales.is_some(),
                false,
                true,
                config.compression_ratio,
                has_trie,
                false,
                None,
                None,
                None,
                None,
                None,
                false,
                None,
                None,
            )
            .map_err(AttentionNewError::Backend)
        };
        Ok(Self {
            prepare: [[prepare(false, false)?, prepare(false, true)?], [prepare(true, false)?, prepare(true, true)?]],
            kernel: <B::Kernels as Kernels<B>>::IndexerKernel::new(
                context,
                config.num_heads,
                config.head_dim,
                config.compression_ratio,
            )
            .map_err(AttentionNewError::Backend)?,
            config,
            norm_params,
            query_norm_scales,
            key_norm_scales,
        })
    }

    pub fn projection_dim(&self) -> u32 {
        (self.config.num_heads + 1) * self.config.head_dim
    }

    /// `projected` starts at the indexer Q/K heads.
    pub fn encode(
        &self,
        keys: &mut IndexerCache<B>,
        projected: impl BufferRef<B>,
        projected_row_stride: u32,
        rope: &RoPE<B>,
        topology: &BatchTopology<B>,
        cache: KVCacheState,
        command_buffer: &mut B::Encoder,
    ) -> Result<Option<KeyBlocks<B::ScratchBuffer>>, B::Error> {
        let prefix = cache.prefix_len();
        let rope = rope.arguments(topology.kind(), cache);
        let block_budget = self.config.token_budget / self.config.compression_ratio;
        let suffix = topology.size();
        assert!(suffix <= ATTENTION_SUFFIX_CAPACITY);
        let requires_block_ranking = (prefix + suffix) / self.config.compression_ratio > block_budget;
        let query_heads = if requires_block_ranking {
            self.config.num_heads
        } else {
            0
        };
        let block_ids_bytes = if requires_block_ranking {
            (suffix * block_budget) as usize * size_of::<i32>()
        } else {
            0
        };
        let draft_rows_bytes = (suffix * self.config.compression_ratio) as usize * size_of::<i32>();
        let mut query_blocks = command_buffer.allocate_scratch(block_ids_bytes + draft_rows_bytes)?;
        self.kernel.prepare_draft_blocks(
            topology.nodes(),
            suffix,
            prefix,
            (&mut query_blocks).subrange_mut(block_ids_bytes..),
            command_buffer,
        );
        let query_rows = suffix * query_heads;
        let (mut query_codes, mut query_scales) = if requires_block_ranking {
            let codes = command_buffer.allocate_scratch(query_rows as usize * self.config.head_dim as usize)?;
            let scales = command_buffer.allocate_scratch(query_rows as usize * DataType::BF16.size_in_bytes())?;
            (Some(codes), Some(scales))
        } else {
            (None, None)
        };
        let skipped_query_bytes =
            ((self.config.num_heads - query_heads) * self.config.head_dim) as usize * DataType::BF16.size_in_bytes();
        self.prepare[usize::from(requires_block_ranking)][usize::from(topology.nodes().is_some())].encode(
            projected.subrange(skipped_query_bytes..),
            query_codes.as_mut(),
            query_scales.as_mut(),
            Some(keys.block_codes.as_mut()),
            Some(keys.block_scales.as_mut()),
            None::<&mut B::ScratchBuffer>,
            None::<&mut B::ScratchBuffer>,
            Some(rope.inverse_frequencies),
            self.query_norm_scales.as_ref().filter(|_| requires_block_ranking),
            self.key_norm_scales.as_ref(),
            None::<&B::GlobalGpuBuffer>,
            Some((&query_blocks).subrange(block_ids_bytes..)),
            Some(&mut keys.unpooled_keys),
            self.norm_params,
            query_heads,
            Some(rope.scale),
            Some(rope.position_offset),
            rope.grid,
            0,
            projected_row_stride,
            suffix,
            Some(prefix),
            None,
            topology.nodes(),
            keys.unpooled_rope_coordinates.as_mut(),
            None::<&B::GlobalGpuBuffer>,
            None::<&mut B::GlobalGpuBuffer>,
            command_buffer,
        );
        if !requires_block_ranking {
            return Ok(None);
        }
        let (query_codes, query_scales) = query_codes.zip(query_scales).expect("block ranking requires query buffers");
        let candidates = if topology.nodes().is_none() {
            (prefix + suffix) / self.config.compression_ratio
        } else {
            prefix / self.config.compression_ratio + suffix
        };
        self.kernel.select_blocks(
            &query_codes,
            &query_scales,
            keys.block_codes.as_ref(),
            keys.block_scales.as_ref(),
            suffix,
            prefix,
            ATTENTION_SUFFIX_CAPACITY,
            candidates,
            KeyBlocks {
                query_blocks: &mut query_blocks,
                blocks_per_query: block_budget,
            },
            topology.nodes(),
            command_buffer,
        )?;
        Ok(Some(KeyBlocks {
            query_blocks,
            blocks_per_query: block_budget,
        }))
    }
}

pub struct IndexerCache<B: Backend> {
    head_dim: usize,
    compression_ratio: u32,
    max_cached_blocks: usize,
    unpooled_keys: B::GlobalGpuBuffer,
    block_codes: Box<dyn GpuBuffer<B>>,
    block_scales: Box<dyn GpuBuffer<B>>,
    unpooled_rope_coordinates: Option<B::GlobalGpuBuffer>,
    accept: <B::Kernels as Kernels<B>>::IndexerCacheUpdateKernel,
}

impl<B: Backend> IndexerCache<B> {
    pub fn new(
        config: &SparseAttentionIndexerConfig,
        rope_kind: RoPEKind,
        max_elements: u32,
        context: &B::Context,
    ) -> Result<Self, StateAllocationError<B>> {
        let head_dim = config.head_dim as usize;
        let has_rope_coordinates = matches!(rope_kind, RoPEKind::ContiguousGrid | RoPEKind::InterleavedGrid);
        let bf16_bytes = DataType::BF16.size_in_bytes();
        let overflow = || StateAllocationError::InvalidCapacity("attention indexer cache size overflow");
        let unpooled_rows = (ATTENTION_SUFFIX_CAPACITY + config.compression_ratio - 1) as usize;
        let max_cached_blocks = (max_elements / config.compression_ratio) as usize;
        let block_rows = max_cached_blocks.checked_add(ATTENTION_SUFFIX_CAPACITY as usize).ok_or_else(overflow)?;
        let unpooled_bytes =
            unpooled_rows.checked_mul(head_dim).and_then(|n| n.checked_mul(bf16_bytes)).ok_or_else(overflow)?;
        let code_bytes = block_rows.checked_mul(head_dim).ok_or_else(overflow)?;
        let scale_bytes = block_rows.checked_mul(bf16_bytes).ok_or_else(overflow)?;
        let allocate = |bytes| context.create_buffer_gpu(bytes).map_err(StateAllocationError::Backend);
        let allocate_sparse = |bytes| allocate_sparse_or_dense(context, bytes).map_err(StateAllocationError::Backend);
        Ok(Self {
            head_dim,
            compression_ratio: config.compression_ratio,
            max_cached_blocks,
            unpooled_keys: allocate(unpooled_bytes)?,
            block_codes: allocate_sparse(code_bytes)?,
            block_scales: allocate_sparse(scale_bytes)?,
            unpooled_rope_coordinates: has_rope_coordinates
                .then(|| allocate(unpooled_rows * 3 * size_of::<u32>()))
                .transpose()?,
            accept: <B::Kernels as Kernels<B>>::IndexerCacheUpdateKernel::new(
                context,
                config.head_dim,
                config.compression_ratio,
                has_rope_coordinates,
            )
            .map_err(StateAllocationError::Backend)?,
        })
    }

    pub fn prepare(
        &mut self,
        prefix_length: u32,
        suffix_length: u32,
    ) -> Result<(), StateAllocationError<B>> {
        let total_elements = prefix_length
            .checked_add(suffix_length)
            .ok_or(StateAllocationError::InvalidCapacity("attention indexer cache size overflow"))?;
        let cached_blocks = ((total_elements / self.compression_ratio) as usize).min(self.max_cached_blocks);
        let required_rows = if cached_blocks > 0 {
            ATTENTION_SUFFIX_CAPACITY as usize + cached_blocks
        } else {
            suffix_length as usize
        };
        map_sparse(self.block_codes.as_mut(), required_rows * self.head_dim)?;
        map_sparse(self.block_scales.as_mut(), required_rows * DataType::BF16.size_in_bytes())
    }

    pub(crate) fn transfer(
        &mut self,
        transfer: &mut StateTransfer<B>,
    ) -> Result<(), StateError<B>> {
        let layout = KVLayout::new(self.head_dim as u32, 1, 1, 0);
        transfer.kv(
            self.block_codes.as_mut(),
            layout,
            KVPlane::KeyCodes,
            None,
            self.compression_ratio,
            ATTENTION_SUFFIX_CAPACITY,
        )?;
        transfer.kv(
            self.block_scales.as_mut(),
            layout,
            KVPlane::Scales,
            None,
            self.compression_ratio,
            ATTENTION_SUFFIX_CAPACITY,
        )?;
        let tail = (transfer.end % self.compression_ratio) as usize;
        transfer.snapshot(&mut self.unpooled_keys, tail * self.head_dim * DataType::BF16.size_in_bytes())?;
        if let Some(coordinates) = &mut self.unpooled_rope_coordinates {
            transfer.snapshot(coordinates, tail * 3 * size_of::<u32>())?;
        }
        Ok(())
    }
    pub fn encode_accept(
        &mut self,
        prefix: u32,
        accepted: &[u32],
        command_buffer: &mut B::Encoder,
    ) {
        if !accepted.is_empty() {
            self.accept.encode(
                self.block_codes.as_mut(),
                self.block_scales.as_mut(),
                &mut self.unpooled_keys,
                accepted,
                accepted.len() as u32,
                prefix,
                ATTENTION_SUFFIX_CAPACITY,
                self.unpooled_rope_coordinates.as_mut(),
                command_buffer,
            );
        }
    }
}
