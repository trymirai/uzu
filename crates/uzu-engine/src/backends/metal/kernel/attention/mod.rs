mod policy;

use std::{
    collections::{HashMap, hash_map::Entry},
    sync::Arc,
};

use parking_lot::Mutex;

use crate::{
    backends::{
        common::{
            Backend, BufferMut, BufferRef, CommandBufferEncoding, CpuBuffer,
            kernel::{
                AttentionArguments, AttentionInput, AttentionKernel, AttentionKernelConfig,
                attention::SparseLayerArguments, kv_layout::KVLayout,
            },
        },
        metal::{
            Metal,
            buffer::MetalBufferExt,
            command_buffer::MetalCommandBufferEncoding,
            context::MetalContext,
            error::MetalError,
            gpu_types::{
                attention::{
                    AttnParams, COUNTER_STRIDE, SELECT_BUCKETS, SELECT_CHUNK_COLUMNS, SELECT_CHUNK_WORDS,
                    SparseLayerParams,
                },
                kv_layout,
            },
            kernel::{
                AttentionMatrixCombineMetalKernel, AttentionMatrixMetalKernel, AttentionSparseLayerMetalKernel,
                AttentionVectorMetalKernel,
                indexer::{max_selectors, score_tiling},
            },
        },
    },
    data_type::DataType,
    encodable_block::mixer::attention::KVCacheState,
};

pub struct AttentionMetalKernel {
    config: AttentionKernelConfig,
    use_mxu: bool,
    tiles: Vec<KernelTile>,
    vector: Vec<[AttentionVectorMetalKernel; 2]>,
    combine: AttentionMatrixCombineMetalKernel,
    sparse: Option<SparseKernels>,
    gpu_cores: u32,
}

struct MaskKernels {
    split: AttentionMatrixMetalKernel,
    output: Option<AttentionMatrixMetalKernel>,
}

struct KernelTile {
    rows: u32,
    simdgroups: u32,
    mask_free_split: Option<AttentionMatrixMetalKernel>,
    masked: MaskKernels,
    trie: MaskKernels,
}

impl KernelTile {
    fn kernels(
        &self,
        is_trie: bool,
    ) -> &MaskKernels {
        if is_trie {
            &self.trie
        } else {
            &self.masked
        }
    }
}

struct SparseKernels {
    rows: u32,
    compression_ratio: u32,
    skip_padding: bool,
    narrow_tile: bool,
    cores: [AttentionMatrixMetalKernel; 2],
    has_layer: bool,
    /// AttentionSparseLayer pipelines by (is_trie, partial_first, inputs_in_flight, narrow_score), built on first use.
    layers: Mutex<HashMap<(bool, bool, bool, bool), Arc<AttentionSparseLayerMetalKernel>>>,
}

// The only indexer shape AttentionSparseLayer is built for.
const SPARSE_LAYER_INDEX_HEADS: u32 = 4;
const SPARSE_LAYER_INDEX_HEAD_DIM: u32 = 128;
// Prepare rows (one simdgroup each) per AttentionSparseLayer prepare task.
const SPARSE_LAYER_PREPARE_ROWS: u32 = 4;

impl AttentionMetalKernel {
    /// Prepare, indexer prepare and score tasks; the indexer prepare and the attention prepare run one simdgroup per
    /// (token, head).
    fn sparse_layer_tasks(
        &self,
        rows: u32,
        candidates: u32,
        (rows_per_group, blocks_per_group): (u32, u32),
    ) -> [u32; 3] {
        let prepare_heads = self.config.num_q_heads + 2 * self.config.num_groups;
        [
            (rows * (SPARSE_LAYER_INDEX_HEADS + 1)).div_ceil(SPARSE_LAYER_PREPARE_ROWS),
            rows.div_ceil(rows_per_group) * candidates.div_ceil(blocks_per_group),
            (rows * prepare_heads).div_ceil(SPARSE_LAYER_PREPARE_ROWS),
        ]
    }

    /// (rows per group, blocks per group) of a score task. Four row groups select their rows in parallel, and 64
    /// blocks instead of 128 halve each task's histogram work; either costs tasks.
    fn sparse_layer_score_tiling(
        &self,
        rows: u32,
        candidates: u32,
    ) -> (u32, u32) {
        let quarter_rows = rows.div_ceil(4);
        [(quarter_rows, 64), (quarter_rows, 128)]
            .into_iter()
            .find(|&tiling| {
                self.sparse_layer_tasks(rows, candidates, tiling).iter().sum::<u32>()
                    <= policy::SPARSE_LAYER_SCORE_TILED_PER_CORE * self.gpu_cores
            })
            .unwrap_or_else(|| score_tiling(true, rows, true))
    }

    fn params(
        &self,
        suffix_length: u32,
        cache: KVCacheState,
    ) -> AttnParams {
        let AttentionKernelConfig {
            head_dim,
            num_groups,
            num_q_heads,
            ..
        } = self.config;
        let kv_length = cache.prefix_len() + suffix_length;
        let grouped_rows = num_q_heads / num_groups * suffix_length;
        AttnParams {
            q_strides: [0, grouped_rows * head_dim, head_dim],
            k_strides: [0, head_dim, num_groups * head_dim],
            v_strides: [0, head_dim, num_groups * head_dim],
            o_strides: [0, head_dim, num_q_heads * head_dim],
            gqa_factor: num_q_heads / num_groups,
            scale: self.config.scale.unwrap_or(1.0 / (head_dim as f32).sqrt()),
            q_len: suffix_length,
            k_len: kv_length,
            q_off: cache.prefix_len(),
            nk: kv_length.div_ceil(kv_layout::TILE_KEYS),
        }
    }

    fn new_with_mxu(
        context: &MetalContext,
        config: &AttentionKernelConfig,
        use_mxu: bool,
    ) -> Result<Self, MetalError> {
        let slices = (config.head_dim
            / if use_mxu {
                kv_layout::SLICE_DIMS
            } else {
                128
            })
        .max(1);
        let tile_rows = |simdgroups| {
            simdgroups
                * if use_mxu {
                    kv_layout::TILE_QUERIES
                } else {
                    8
                }
                / slices
        };
        let mut tiles = Vec::new();
        for simdgroups in [1, 2, 4, 6, 8] {
            // Non-MXU: the one-simdgroup tile spills; two simdgroups cover its rows.
            if simdgroups % slices != 0 || (!use_mxu && simdgroups == 1) {
                continue;
            }
            let kernel = |mask_free, is_trie, is_split: bool| {
                AttentionMatrixMetalKernel::new(
                    context,
                    DataType::BF16,
                    config.head_dim,
                    use_mxu,
                    simdgroups,
                    false,
                    config.is_causal,
                    config.is_kv_cache_ring,
                    config.sliding_window_size.is_some(),
                    mask_free,
                    is_trie,
                    is_split,
                    !is_split && config.gate_row_stride.is_some(),
                    !is_split && config.has_sinks,
                    config.num_groups,
                    None,
                    None,
                    None,
                )
            };
            // Simd output: bf16 only, no head slicing (costs M2 occupancy).
            let writes_output = use_mxu || (slices == 1 && config.data_type == DataType::BF16);
            let kernels = |is_trie| -> Result<MaskKernels, MetalError> {
                Ok(MaskKernels {
                    split: kernel(false, is_trie, true)?,
                    output: writes_output.then(|| kernel(false, is_trie, false)).transpose()?,
                })
            };
            let plain_causal = use_mxu && !config.is_kv_cache_ring && config.sliding_window_size.is_none();
            tiles.push(KernelTile {
                simdgroups,
                rows: tile_rows(simdgroups),
                masked: kernels(false)?,
                trie: kernels(true)?,
                mask_free_split: plain_causal.then(|| kernel(true, false, true)).transpose()?,
            });
        }
        let mut vector = Vec::new();
        if !use_mxu {
            for (queries, split_kv) in [(1, false), (1, true), (2, true)] {
                let kernel = |is_trie| {
                    AttentionVectorMetalKernel::new(
                        context,
                        if split_kv {
                            DataType::BF16
                        } else {
                            config.data_type
                        },
                        config.head_dim,
                        queries,
                        split_kv,
                        config.is_causal,
                        config.is_kv_cache_ring,
                        config.sliding_window_size.is_some(),
                        is_trie,
                        !split_kv && config.gate_row_stride.is_some(),
                        !split_kv && config.has_sinks,
                        config.num_groups,
                    )
                };
                vector.push([kernel(false)?, kernel(true)?]);
            }
        }
        Ok(Self {
            config: *config,
            use_mxu,
            gpu_cores: context.gpu_core_count.max(1),
            tiles,
            vector,
            combine: AttentionMatrixCombineMetalKernel::new(
                context,
                config.data_type,
                config.head_dim,
                config.gate_row_stride.is_some(),
                config.has_sinks,
            )?,
            sparse: config
                .sparse_compression_ratio
                .map(|compression_ratio| {
                    if config.is_kv_cache_ring || config.sliding_window_size.is_some() || !config.is_causal {
                        return Err(MetalError::CannotCreateFunction(
                            "sparse attention is causal without window or ring".to_string(),
                        ));
                    }
                    if compression_ratio == 0 || !compression_ratio.is_multiple_of(kv_layout::LANE_KEYS) {
                        return Err(MetalError::CannotCreateFunction(format!(
                            "sparse blocks of {compression_ratio} keys must fill whole lane groups of {} keys",
                            kv_layout::LANE_KEYS
                        )));
                    }
                    let simdgroups = config.head_dim / kv_layout::SLICE_DIMS;
                    let rows = tile_rows(simdgroups);
                    if config.num_q_heads / config.num_groups > rows {
                        return Err(MetalError::CannotCreateFunction(format!(
                            "sparse attention covers at most {rows} GQA rows"
                        )));
                    }
                    // Non-MXU: a band of 8 rows per 8 GQA rows, a 64-channel head slice per simdgroup.
                    let (simdgroups, rows) = if use_mxu {
                        (simdgroups, rows)
                    } else {
                        let bands = (config.num_q_heads / config.num_groups).div_ceil(8);
                        (simdgroups * bands, 8 * bands)
                    };
                    // GQA rows fit in half the tile.
                    let skip_padding = use_mxu && config.num_q_heads / config.num_groups <= rows / 2;
                    // The 8 GQA rows fill the 8-row MXU tile of Apple11+.
                    let narrow_tile = skip_padding && context.supports_mxu_narrow_tile_sizes;
                    let kernel = |is_trie| {
                        AttentionMatrixMetalKernel::new(
                            context,
                            DataType::BF16,
                            config.head_dim,
                            use_mxu,
                            simdgroups,
                            true,
                            false,
                            false,
                            false,
                            false,
                            is_trie,
                            true,
                            false,
                            false,
                            config.num_groups,
                            Some(compression_ratio),
                            Some(skip_padding),
                            Some(narrow_tile),
                        )
                    };
                    Ok(SparseKernels {
                        // Combine reads the GQA rows only; the padding half is not stored.
                        rows: if skip_padding {
                            rows / 2
                        } else {
                            rows
                        },
                        compression_ratio,
                        skip_padding,
                        narrow_tile,
                        cores: [kernel(false)?, kernel(true)?],
                        has_layer: use_mxu
                            && skip_padding
                            && config.head_dim == 256
                            && config.data_type == DataType::BF16
                            && !config.is_kv_cache_ring
                            && config.sliding_window_size.is_none(),
                        layers: Mutex::default(),
                    })
                })
                .transpose()?,
        })
    }
}

impl AttentionKernel for AttentionMetalKernel {
    type Backend = Metal;
    type Error = MetalError;

    fn kv_layout(&self) -> KVLayout {
        let layout = if self.use_mxu {
            kv_layout::KVLayout::MxuTiled
        } else {
            kv_layout::KVLayout::RowMajor
        };
        KVLayout::new(self.config.head_dim, self.config.num_groups, kv_layout::TILE_KEYS, layout as u32)
    }

    fn covers_sparse_layer(
        &self,
        index_heads: u32,
        index_head_dim: u32,
        suffix_length: u32,
        candidates: u32,
    ) -> bool {
        self.sparse.as_ref().is_some_and(|sparse| sparse.has_layer)
            && (index_heads, index_head_dim) == (SPARSE_LAYER_INDEX_HEADS, SPARSE_LAYER_INDEX_HEAD_DIM)
            && policy::sparse_layer_beats_staged(self.gpu_cores, suffix_length, candidates)
    }

    fn encode_sparse_layer(
        &self,
        arguments: SparseLayerArguments<'_, Metal>,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<<Metal as Backend>::ScratchBuffer, MetalError> {
        let command_buffer = &mut *command_buffer.debug_group("attention core");
        let SparseLayerArguments {
            suffix_length: rows,
            trie,
            cache,
            sinks,
            ranking,
            qkvg,
            row_stride,
            norm_params,
            norm_scales,
            rope_kind,
            rope,
            query_codes,
            query_scales,
            k_codes,
            k_scales,
            v_codes,
            v_scales,
        } = arguments;
        let config = &self.config;
        let (head_dim, num_groups) = (config.head_dim, config.num_groups);
        let sparse = self.sparse.as_ref().expect("covers_sparse_layer is false");
        // The matmul's arrivals count only if it wrote all of qkvg; otherwise the layer follows a barrier.
        let qkvg_range = {
            let (buffer, range) = qkvg.parts();
            buffer.gpu_address_subrange(range)
        };
        let mut published = command_buffer
            .published_completion
            .take()
            .and_then(|(completion, written)| (written == qkvg_range).then_some(completion));
        assert!(
            k_codes.size().max(v_codes.size()) as u64 <= u64::from(u32::MAX),
            "the MXU core addresses its K and V cache with 32-bit byte offsets"
        );
        let params = self.params(rows, cache);
        let cores = self.gpu_cores;
        let blocks_per_query = ranking.selected.blocks_per_query;
        assert!(
            (blocks_per_query * sparse.compression_ratio).is_multiple_of(kv_layout::TILE_KEYS),
            "the lead tile of a split must hold selected keys only"
        );
        let num_splits =
            policy::sparse_layer_splits(cores, rows * num_groups, blocks_per_query, sparse.compression_ratio);
        let partial_first = policy::sparse_layer_scores_partial_first(
            num_splits,
            head_dim,
            blocks_per_query * sparse.compression_ratio,
        );
        let candidates = ranking.candidates;
        let (rows_per_group, blocks_per_group) = self.sparse_layer_score_tiling(rows, candidates);
        // A score task of at most 8 rows fills the 8-row MXU tile of Apple11+.
        let narrow_score = command_buffer.context().supports_mxu_narrow_tile_sizes && rows_per_group.min(rows) <= 8;
        debug_assert!(rows_per_group.min(rows) <= 16, "a score task is one 16-row fragment at most");
        // One AttentionMetalKernel serves one layer, so the rest of the layer shape is fixed per kernel.
        let mut layers = sparse.layers.lock();
        // Both trie variants are built together, so a step without speculation never compiles a pipeline mid-request.
        for is_trie in [trie.is_none(), trie.is_some()] {
            if let Entry::Vacant(entry) = layers.entry((is_trie, partial_first, published.is_some(), narrow_score)) {
                entry.insert(Arc::new(AttentionSparseLayerMetalKernel::new(
                    command_buffer.context(),
                    SPARSE_LAYER_INDEX_HEADS,
                    SPARSE_LAYER_INDEX_HEAD_DIM,
                    head_dim,
                    is_trie,
                    partial_first,
                    sparse.compression_ratio,
                    sparse.skip_padding,
                    sparse.narrow_tile,
                    narrow_score,
                    num_groups,
                    config.gate_row_stride.is_some(),
                    config.has_sinks,
                    rope_kind,
                    self.kv_layout().backend_opaque_layout,
                    norm_scales[0].is_some(),
                    norm_scales[1].is_some(),
                    norm_scales[2].is_some(),
                    published.is_some(),
                    ranking.norm_scales[0].is_some(),
                    ranking.norm_scales[1].is_some(),
                )?));
            }
        }
        let layer = layers[&(trie.is_some(), partial_first, published.is_some(), narrow_score)].clone();
        drop(layers);
        let padded_rows = sparse.rows * rows;
        let partial_rows = num_groups * padded_rows * num_splits;
        let mut output =
            command_buffer.allocate_scratch_for_shape(&[rows, config.num_q_heads, head_dim], config.data_type)?;

        let row_groups = rows.div_ceil(rows_per_group);
        // Workspace: scores (at its start), indexer query codes and scales, partial values, maxima and denominators.
        let mut workspace_bytes = 0;
        let mut reserve = |bytes: u32| {
            let offset = workspace_bytes;
            workspace_bytes = (workspace_bytes + bytes).next_multiple_of(16);
            offset
        };
        let index_query_rows = rows * SPARSE_LAYER_INDEX_HEADS;
        let scores_offset = reserve(rows * candidates * size_of::<half::f16>() as u32);
        let index_query_codes_offset = reserve(index_query_rows * SPARSE_LAYER_INDEX_HEAD_DIM);
        let index_query_scales_offset = reserve(index_query_rows * DataType::BF16.size_in_bytes() as u32);
        let partial_values_offset = reserve(partial_rows * head_dim * DataType::BF16.size_in_bytes() as u32);
        let partial_maxima_offset = reserve(partial_rows * size_of::<f32>() as u32);
        let partial_denominators_offset = reserve(partial_rows * size_of::<f32>() as u32);
        // The columns of a row start up to 7 halves before its first score (alignment), so the chunks cover those too.
        let select_chunks = if candidates > SELECT_CHUNK_COLUMNS {
            (candidates + 7).div_ceil(SELECT_CHUNK_COLUMNS)
        } else {
            0
        };
        let select_chunks_offset = reserve(rows * select_chunks * SELECT_CHUNK_WORDS * size_of::<u32>() as u32);
        let mut workspace = command_buffer.allocate_scratch(workspace_bytes as usize)?;

        let [index_prepare_tasks, score_tasks, prepare_tasks] =
            self.sparse_layer_tasks(rows, candidates, (rows_per_group, blocks_per_group));
        let schedule = policy::sparse_layer_schedule(
            policy::SPARSE_LAYER_RESIDENT_PER_CORE * cores,
            index_prepare_tasks,
            score_tasks,
            prepare_tasks,
            rows * select_chunks,
            rows,
            num_groups * num_splits,
            num_groups * params.gqa_factor,
        );
        let tasks = schedule.chunks(3).map(|segment| segment[2]).sum::<u32>();
        let counter_words = (3 + row_groups + 2 * rows + rows * num_groups) as usize * COUNTER_STRIDE as usize
            + rows as usize * SELECT_BUCKETS as usize;
        let mut counters = command_buffer.allocate_constant(counter_words * size_of::<u32>())?;
        counters.as_slice_mut::<u32>().fill(0);
        if let Some(completion) = &published {
            command_buffer.forget_writes(qkvg);
            command_buffer.forget_writes(&*ranking.selected.query_blocks);
            command_buffer.forget_writes(completion);
        }
        let rope = rope.as_ref();
        let layer_params = SparseLayerParams {
            gate_row_stride: config.gate_row_stride.unwrap_or(0),
            gate_input_offset: row_stride - config.num_q_heads * head_dim,
            index_input_offset: (config.num_q_heads + 2 * num_groups) * head_dim,
            prefix_tokens: params.q_off,
            scores_offset,
            cached_block_row: ranking.cached_block_row,
            rows_per_group,
            blocks_per_group,
            candidate_blocks: candidates,
            blocks_per_query,
            max_selectors: max_selectors(cores, row_groups),
            select_chunks,
            num_splits,
            padded_rows,
            prepare_tasks,
            input_row_stride: row_stride,
            rope_dim: rope.map_or(0, |rope| rope.dim),
            rope_scale: rope.map_or(0.0, |rope| rope.scale),
            rope_position_offset: rope.map_or(0, |rope| rope.position_offset),
            index_prepare_tasks,
            index_query_codes_offset,
            index_query_scales_offset,
            partial_values_offset,
            partial_maxima_offset,
            partial_denominators_offset,
            select_chunks_offset,
        };
        layer.encode(
            ranking.key_codes,
            ranking.key_scales,
            ranking.raw_keys,
            ranking.raw_rope_coordinates,
            ranking.norm_scales[0],
            ranking.norm_scales[1],
            ranking.norm_params,
            ranking.selected.query_blocks,
            &mut workspace,
            qkvg,
            query_codes,
            query_scales,
            k_codes,
            k_scales,
            v_codes,
            v_scales,
            rope.map(|rope| rope.inverse_frequencies),
            norm_scales[0],
            norm_scales[1],
            norm_scales[2],
            norm_params,
            rope.and_then(|rope| rope.grid),
            trie,
            &mut output,
            sinks,
            params,
            layer_params,
            &schedule,
            tasks,
            &mut counters,
            published.as_mut(),
            command_buffer,
        );
        command_buffer.waiting_dispatch = published.is_some();
        Ok(output)
    }

    fn new(
        context: &MetalContext,
        config: AttentionKernelConfig,
    ) -> Result<Self, MetalError> {
        Self::new_with_mxu(context, &config, context.supports_mxu && config.data_type == DataType::BF16)
    }

    fn encode(
        &self,
        input: AttentionInput<
            impl BufferRef<Backend = Metal>,
            impl BufferRef<Backend = Metal>,
            impl BufferRef<Backend = Metal>,
        >,
        arguments: AttentionArguments<
            '_,
            Metal,
            impl BufferRef<Backend = Metal>,
            impl BufferRef<Backend = Metal>,
            impl BufferRef<Backend = Metal>,
        >,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<<Metal as Backend>::ScratchBuffer, MetalError> {
        let command_buffer = &mut *command_buffer.debug_group("attention core");
        let AttentionArguments {
            suffix_length,
            trie,
            key_blocks,
            cache,
            gate,
            sinks,
        } = arguments;
        let config = &self.config;
        let (head_dim, num_q_heads, num_groups) = (config.head_dim, config.num_q_heads, config.num_groups);
        let prefix_len = cache.prefix_len();
        let kv_length = prefix_len + suffix_length;

        assert!(
            cache
                .ring_params()
                .is_none_or(|ring| ring.ring_length == prefix_len && ring.ring_offset < prefix_len.max(1)),
            "attention assumes a full ring"
        );
        let gqa_factor = num_q_heads / num_groups;
        assert!(
            !self.use_mxu || input.k_codes.size().max(input.v_codes.size()) as u64 <= u64::from(u32::MAX),
            "the MXU core addresses its K and V cache with 32-bit byte offsets"
        );
        let grouped_rows = gqa_factor * suffix_length;
        let params = self.params(suffix_length, cache);
        let sparse = match (key_blocks, &self.sparse) {
            (None, _) => None,
            (Some(key_blocks), Some(sparse)) => {
                Some((key_blocks, &sparse.cores[usize::from(trie.is_some())], sparse.rows, sparse.compression_ratio))
            },
            _ => panic!("key_blocks must match AttentionKernelConfig::sparse_compression_ratio"),
        };
        let direct = sparse.is_none() && !self.use_mxu && kv_length <= kv_layout::TILE_KEYS;
        let vector_queries = if grouped_rows.is_multiple_of(2) {
            2
        } else {
            1
        };
        let tile = (self.use_mxu || (!direct && grouped_rows > 4)).then(|| {
            self.tiles
                .iter()
                .min_by_key(|tile| policy::tile_order(tile.rows, grouped_rows, suffix_length, self.use_mxu))
                .unwrap()
        });
        // Sparse: every query is padded to one tile of rows.
        let padded_rows = if let Some((.., rows, _)) = &sparse {
            rows * suffix_length
        } else {
            tile.map_or(grouped_rows, |tile| grouped_rows.next_multiple_of(tile.rows))
        };
        let split_rows = num_groups * padded_rows;
        let num_splits = if direct {
            1
        } else if let Some((key_blocks, .., compression_ratio)) = &sparse {
            policy::sparse_splits(
                self.gpu_cores,
                suffix_length * num_groups,
                key_blocks.blocks_per_query,
                *compression_ratio,
            )
        } else {
            let threadgroups =
                tile.map_or(split_rows.div_ceil(4 * vector_queries), |tile| num_groups * (padded_rows / tile.rows));
            let useful_simdgroups =
                tile.map(|tile| (tile.simdgroups * grouped_rows.min(tile.rows)).div_ceil(tile.rows));
            policy::splits(
                &params,
                head_dim,
                split_rows,
                command_buffer.context().gpu_core_count.max(1),
                threadgroups,
                useful_simdgroups,
                self.use_mxu,
                config.sliding_window_size,
            )
        };

        let output_kernel = tile.and_then(|tile| tile.kernels(trie.is_some()).output.as_ref());
        let is_split = !direct && (sparse.is_some() || num_splits > 1 || output_kernel.is_none());
        let rows = split_rows * num_splits;
        let data_type = if direct {
            config.data_type
        } else {
            DataType::BF16
        };
        let mut values = command_buffer.allocate_scratch_for_shape(&[rows, head_dim], data_type)?;
        let mut statistics = if direct {
            None
        } else {
            Some((
                command_buffer.allocate_scratch_for_shape(&[rows], DataType::F32)?,
                command_buffer.allocate_scratch_for_shape(&[rows], DataType::F32)?,
            ))
        };
        let mut output = (!direct)
            .then(|| {
                command_buffer.allocate_scratch_for_shape(&[suffix_length, num_q_heads, head_dim], config.data_type)
            })
            .transpose()?;
        if let Some((key_blocks, core, ..)) = sparse {
            let (maxima, sums) = statistics.as_mut().unwrap();
            core.encode(
                input.query_codes,
                input.query_scales,
                input.k_codes,
                input.k_scales,
                input.v_codes,
                input.v_scales,
                trie,
                cache.ring_params(),
                config.sliding_window_size,
                Some(&mut values),
                Some(maxima),
                Some(sums),
                None::<&mut <Metal as Backend>::ScratchBuffer>,
                None::<&<Metal as Backend>::GlobalGpuBuffer>,
                None,
                None::<&<Metal as Backend>::GlobalGpuBuffer>,
                params,
                suffix_length,
                num_splits,
                0,
                num_splits,
                suffix_length,
                Some(key_blocks.query_blocks),
                Some(key_blocks.blocks_per_query),
                command_buffer,
            );
        } else if let Some(tile) = tile {
            let query_tiles = padded_rows / tile.rows;
            let prefix = tile.mask_free_split.as_ref().filter(|_| is_split);
            let prefix_splits = prefix.map_or(0, |_| {
                (0..num_splits)
                    .take_while(|split| ((split + 1) * params.nk / num_splits) * kv_layout::TILE_KEYS <= params.q_off)
                    .count() as u32
            });
            for (kernel, trie, split_base, split_count) in [
                (prefix.unwrap_or(&tile.masked.split), None, 0, prefix_splits),
                (
                    output_kernel.filter(|_| !is_split).unwrap_or(&tile.kernels(trie.is_some()).split),
                    trie,
                    prefix_splits,
                    num_splits - prefix_splits,
                ),
            ] {
                if split_count == 0 {
                    continue;
                }
                let range = |row_bytes: usize| {
                    let bytes = split_rows as usize * row_bytes;
                    split_base as usize * bytes..(split_base + split_count) as usize * bytes
                };
                let (maxima, sums) = statistics.as_mut().unwrap();
                kernel.encode(
                    input.query_codes,
                    input.query_scales,
                    input.k_codes,
                    input.k_scales,
                    input.v_codes,
                    input.v_scales,
                    trie,
                    cache.ring_params(),
                    config.sliding_window_size,
                    is_split.then_some(
                        (&mut values).subrange_mut(range(head_dim as usize * DataType::BF16.size_in_bytes())),
                    ),
                    is_split.then_some(maxima.subrange_mut(range(DataType::F32.size_in_bytes()))),
                    is_split.then_some(sums.subrange_mut(range(DataType::F32.size_in_bytes()))),
                    output.as_mut().filter(|_| !is_split),
                    gate.filter(|_| !is_split),
                    config.gate_row_stride.filter(|_| !is_split),
                    sinks.filter(|_| !is_split),
                    params,
                    query_tiles,
                    num_splits,
                    split_base,
                    split_count,
                    suffix_length,
                    None::<&<Metal as Backend>::ConstantBuffer>,
                    None,
                    command_buffer,
                );
            }
        } else {
            let variant = if direct {
                0
            } else {
                vector_queries as usize
            };
            let (maxima, sums) = statistics.as_mut().map_or((None, None), |(maxima, sums)| (Some(maxima), Some(sums)));
            self.vector[variant][usize::from(trie.is_some())].encode(
                input.query_codes,
                input.query_scales,
                input.k_codes,
                input.k_scales,
                input.v_codes,
                input.v_scales,
                &mut values,
                maxima,
                sums,
                trie,
                cache.ring_params(),
                config.sliding_window_size,
                gate.filter(|_| direct),
                sinks.filter(|_| direct),
                config.gate_row_stride.filter(|_| direct),
                params,
                split_rows,
                num_splits,
                command_buffer,
            );
        }

        let Some((maxima, sums)) = statistics.filter(|_| is_split) else {
            return Ok(output.unwrap_or(values));
        };
        let mut output = output.unwrap();
        self.combine.encode(
            &values,
            &maxima,
            &sums,
            &mut output,
            gate,
            sinks,
            params,
            grouped_rows,
            padded_rows,
            num_groups,
            num_splits,
            config.gate_row_stride,
            command_buffer,
        );
        Ok(output)
    }
}

#[cfg(test)]
#[path = "../../../../../unit/backends/metal/kernel/attention/mod.rs"]
mod tests;
