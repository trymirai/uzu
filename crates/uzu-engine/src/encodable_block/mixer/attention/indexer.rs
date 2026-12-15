use crate::{
    backends::common::{
        Backend, BufferMut, BufferRef, CommandBuffer, CommandBufferEncoding, Context, Kernels,
        gpu_types::{
            qkv_norm::{QKVL2Op, QKVNormParams},
            rope::RoPEKind,
        },
        kernel::{
            AttentionKernel, AttentionPrepareKernel, IndexerCacheUpdateKernel,
            attention::{BlockRanking, KeyBlocks},
            indexer::IndexerKernel,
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
        mixer::attention::{ATTENTION_SUFFIX_CAPACITY, AttentionNewError, KVCacheState, rope::RoPE},
    },
    safetensors::ParameterTree,
};

pub struct Indexer<B: Backend> {
    pub config: SparseAttentionIndexerConfig,
    norm_params: QKVNormParams,
    query_norm_scales: Option<B::GlobalGpuBuffer>,
    key_norm_scales: Option<B::GlobalGpuBuffer>,
    prepare: [[<B::Kernels as Kernels>::AttentionPrepareKernel; 2]; 2],
    kernel: <B::Kernels as Kernels>::IndexerKernel,
}

impl<B: Backend> Indexer<B> {
    pub async fn new(
        config: SparseAttentionIndexerConfig,
        rope: &RoPE<B>,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, AttentionNewError<B>> {
        if !<B::Kernels as Kernels>::IndexerKernel::is_supported(context) {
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
            <B::Kernels as Kernels>::AttentionPrepareKernel::new(
                context,
                DataType::BF16,
                config.head_dim,
                rope.kind(),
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
            )
            .map_err(AttentionNewError::Backend)
        };
        Ok(Self {
            prepare: [[prepare(false, false)?, prepare(false, true)?], [prepare(true, false)?, prepare(true, true)?]],
            kernel: <B::Kernels as Kernels>::IndexerKernel::new(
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

    /// Whether the attention kernel ranks the blocks itself, which leaves the ranking to it.
    pub fn ranked_by_attention(
        &self,
        attention: &impl AttentionKernel<Backend = B>,
        topology: &BatchTopology<B>,
        cache: KVCacheState,
    ) -> bool {
        self.requires_block_ranking(topology, cache)
            && attention.covers_sparse_layer(
                self.config.num_heads,
                self.config.head_dim,
                topology.size(),
                self.candidates(topology, cache),
            )
    }

    fn requires_block_ranking(
        &self,
        topology: &BatchTopology<B>,
        cache: KVCacheState,
    ) -> bool {
        (cache.prefix_len() + topology.size()) / self.config.compression_ratio
            > self.config.token_budget / self.config.compression_ratio
    }

    fn candidates(
        &self,
        topology: &BatchTopology<B>,
        cache: KVCacheState,
    ) -> u32 {
        if topology.nodes().is_none() {
            (cache.prefix_len() + topology.size()) / self.config.compression_ratio
        } else {
            cache.prefix_len() / self.config.compression_ratio + topology.size()
        }
    }

    /// `projected` starts at the indexer Q/K heads. `ranked_by_attention` leaves the ranking to the attention kernel.
    pub fn encode(
        &self,
        keys: &mut IndexerCache<B>,
        projected: impl BufferRef<Backend = B>,
        projected_row_stride: u32,
        rope: &RoPE<B>,
        topology: &BatchTopology<B>,
        cache: KVCacheState,
        ranked_by_attention: bool,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<Option<KeyBlocks<B::ScratchBuffer>>, B::Error> {
        let prefix = cache.prefix_len();
        let rope = rope.arguments(topology.kind(), cache);
        let block_budget = self.config.token_budget / self.config.compression_ratio;
        let suffix = topology.size();
        assert!(suffix <= ATTENTION_SUFFIX_CAPACITY);
        let requires_block_ranking = self.requires_block_ranking(topology, cache);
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
        if ranked_by_attention {
            return Ok(Some(KeyBlocks {
                query_blocks,
                blocks_per_query: block_budget,
            }));
        }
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
            Some(&mut keys.block_codes),
            Some(&mut keys.block_scales),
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
            Some(rope.dim),
            Some(rope.scale),
            Some(rope.position_offset),
            rope.grid,
            0,
            projected_row_stride,
            suffix,
            query_rows,
            Some(prefix),
            topology.nodes(),
            keys.unpooled_rope_coordinates.as_mut(),
            command_buffer,
        );
        if !requires_block_ranking {
            return Ok(None);
        }
        let (query_codes, query_scales) = query_codes.zip(query_scales).expect("block ranking requires query buffers");
        self.kernel.select_blocks(
            &query_codes,
            &query_scales,
            &keys.block_codes,
            &keys.block_scales,
            suffix,
            prefix,
            ATTENTION_SUFFIX_CAPACITY,
            self.candidates(topology, cache),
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

    /// The ranking left to the attention kernel, which writes the selection into `selected`.
    pub fn ranking<'a>(
        &'a self,
        selected: &'a mut KeyBlocks<B::ScratchBuffer>,
        keys: &'a mut IndexerCache<B>,
        topology: &BatchTopology<B>,
        cache: KVCacheState,
    ) -> BlockRanking<'a, B> {
        BlockRanking {
            norm_params: self.norm_params,
            norm_scales: [self.query_norm_scales.as_ref(), self.key_norm_scales.as_ref()],
            key_codes: &mut keys.block_codes,
            key_scales: &mut keys.block_scales,
            raw_keys: &mut keys.unpooled_keys,
            raw_rope_coordinates: keys.unpooled_rope_coordinates.as_mut(),
            cached_block_row: ATTENTION_SUFFIX_CAPACITY,
            candidates: self.candidates(topology, cache),
            selected: KeyBlocks {
                query_blocks: &mut selected.query_blocks,
                blocks_per_query: selected.blocks_per_query,
            },
        }
    }
}

pub struct IndexerCache<B: Backend> {
    unpooled_keys: B::GlobalGpuBuffer,
    block_codes: B::GlobalGpuBuffer,
    block_scales: B::GlobalGpuBuffer,
    unpooled_rope_coordinates: Option<B::GlobalGpuBuffer>,
    accept: <B::Kernels as Kernels>::IndexerCacheUpdateKernel,
}

impl<B: Backend> IndexerCache<B> {
    pub fn new(
        config: &SparseAttentionIndexerConfig,
        rope_kind: RoPEKind,
        max_elements: u32,
        context: &B::Context,
    ) -> Result<Self, B::Error> {
        let head_dim = config.head_dim as usize;
        let has_rope_coordinates = matches!(rope_kind, RoPEKind::ContiguousGrid | RoPEKind::InterleavedGrid);
        let unpooled_rows = (ATTENTION_SUFFIX_CAPACITY + config.compression_ratio - 1) as usize;
        let block_rows = (max_elements / config.compression_ratio + ATTENTION_SUFFIX_CAPACITY) as usize;
        Ok(Self {
            unpooled_keys: context.create_buffer_gpu(unpooled_rows * head_dim * DataType::BF16.size_in_bytes())?,
            block_codes: context.create_buffer_gpu(block_rows * head_dim)?,
            block_scales: context.create_buffer_gpu(block_rows * DataType::BF16.size_in_bytes())?,
            unpooled_rope_coordinates: has_rope_coordinates
                .then(|| context.create_buffer_gpu(unpooled_rows * 3 * size_of::<u32>()))
                .transpose()?,
            accept: <B::Kernels as Kernels>::IndexerCacheUpdateKernel::new(
                context,
                config.head_dim,
                config.compression_ratio,
                has_rope_coordinates,
            )?,
        })
    }

    pub fn encode_accept(
        &mut self,
        prefix: u32,
        accepted: &[u32],
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) {
        if !accepted.is_empty() {
            self.accept.encode(
                &mut self.block_codes,
                &mut self.block_scales,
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
