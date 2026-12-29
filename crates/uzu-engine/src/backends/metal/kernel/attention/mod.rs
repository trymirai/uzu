mod policy;

use std::{range::Range, sync::OnceLock};

use crate::{
    backends::{
        common::{
            Backend, BufferMut, BufferRef, CommandBufferEncoding, GpuBuffer,
            kernel::{
                AttentionArguments, AttentionInput, AttentionKernel, AttentionKernelConfig, attention::DemotedCodes,
                kv_layout::KVLayout,
            },
        },
        metal::{
            Metal,
            command_buffer::MetalCommandBufferEncoding,
            context::MetalContext,
            error::MetalError,
            gpu_types::{
                attention::{AttnParams, KeyTiles},
                kv_layout,
            },
            kernel::{
                AttentionMatrixCombineMetalKernel, AttentionMatrixMetalKernel, AttentionVectorMetalKernel,
                KVDemoteMetalKernel,
            },
        },
    },
    data_type::DataType,
};

pub struct AttentionMetalKernel {
    config: AttentionKernelConfig,
    use_mxu: bool,
    tiles: Vec<KernelTile>,
    vector: Vec<[AttentionVectorMetalKernel; 2]>,
    /// By query count, minus one.
    mixed_vector: [MixedKernels<AttentionVectorMetalKernel>; 2],
    demote: [OnceLock<KVDemoteMetalKernel>; 2],
    combine: AttentionMatrixCombineMetalKernel,
    sparse: Option<KernelTile>,
    /// Sparse kernels for caches with demoted rows, by whether they write partials and by trie mode.
    mixed_sparse: [[OnceLock<AttentionMatrixMetalKernel>; 2]; 2],
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TrieMode {
    Disabled = 0,
    Enabled = 1,
}

struct MatrixKernels {
    split: [AttentionMatrixMetalKernel; 2],
    output: Option<[AttentionMatrixMetalKernel; 2]>,
}

struct KernelTile {
    rows: u32,
    simdgroups: u32,
    mask_free_split: Option<AttentionMatrixMetalKernel>,
    kernels: MatrixKernels,
    mixed: MixedKernels<AttentionMatrixMetalKernel>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CodeFormat {
    /// The whole cache is INT8.
    Int8,
    /// The INT8 tiles of a cache with demoted rows.
    Int8Tiles,
    /// The INT4 tiles. Every query sees all of them, so they need neither a trie nor masks.
    Int4Tiles,
    /// Both formats in one pass, only for sparse kernels: every query picks its own keys.
    Mixed,
}

impl CodeFormat {
    fn has_key_tiles(self) -> bool {
        self != Self::Int8
    }

    fn is_int4(self) -> bool {
        self == Self::Int4Tiles
    }
}

/// Kernels that only caches with demoted rows use, compiled on first use.
struct MixedKernels<K> {
    int8: [OnceLock<K>; 2],
    int4: OnceLock<K>,
}

impl<K> Default for MixedKernels<K> {
    fn default() -> Self {
        Self {
            int8: Default::default(),
            int4: OnceLock::new(),
        }
    }
}

impl<K> MixedKernels<K> {
    fn get(
        &self,
        format: CodeFormat,
        trie_mode: TrieMode,
        new: impl FnOnce() -> Result<K, MetalError>,
    ) -> Result<&K, MetalError> {
        let kernel = match format {
            CodeFormat::Int8 | CodeFormat::Mixed => unreachable!("not a kernel of tiles in one format"),
            CodeFormat::Int8Tiles => &self.int8[trie_mode as usize],
            CodeFormat::Int4Tiles => &self.int4,
        };
        get_or_try_init(kernel, new)
    }
}

fn get_or_try_init<K>(
    cell: &OnceLock<K>,
    new: impl FnOnce() -> Result<K, MetalError>,
) -> Result<&K, MetalError> {
    if let Some(kernel) = cell.get() {
        return Ok(kernel);
    }
    let kernel = new()?;
    Ok(cell.get_or_init(|| kernel))
}

fn new_matrix_kernel(
    context: &MetalContext,
    config: &AttentionKernelConfig,
    use_mxu: bool,
    simdgroups: u32,
    sparse: Option<(u32, bool)>,
    mask_free: bool,
    trie_mode: TrieMode,
    is_split: bool,
    format: CodeFormat,
) -> Result<AttentionMatrixMetalKernel, MetalError> {
    let is_sparse = sparse.is_some();
    AttentionMatrixMetalKernel::new(
        context,
        DataType::BF16,
        config.head_dim,
        use_mxu,
        simdgroups,
        is_sparse,
        !is_sparse && config.is_causal && !format.is_int4(),
        !is_sparse && config.is_kv_cache_ring,
        !is_sparse && config.sliding_window_size.is_some(),
        mask_free,
        trie_mode == TrieMode::Enabled,
        is_split,
        !is_split && config.gate_row_stride.is_some(),
        !is_split && config.has_sinks,
        config.token_logit_bias.is_some(),
        format.has_key_tiles(),
        format.is_int4(),
        config.num_groups,
        sparse.map(|(compression_ratio, _)| compression_ratio),
        sparse.map(|(_, skip_padding)| skip_padding),
    )
}

/// The compression ratio and whether sparse kernels with tiles of `rows` can skip the padding row of a lane.
fn sparse_options(
    config: &AttentionKernelConfig,
    use_mxu: bool,
    rows: u32,
) -> Option<(u32, bool)> {
    let skip_padding = use_mxu && config.num_q_heads / config.num_groups <= rows / 2;
    config.sparse_compression_ratio.map(|compression_ratio| (compression_ratio, skip_padding))
}

fn new_vector_kernel(
    context: &MetalContext,
    config: &AttentionKernelConfig,
    queries: u32,
    split_kv: bool,
    trie_mode: TrieMode,
    format: CodeFormat,
) -> Result<AttentionVectorMetalKernel, MetalError> {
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
        config.is_causal && !format.is_int4(),
        config.is_kv_cache_ring,
        config.sliding_window_size.is_some(),
        trie_mode == TrieMode::Enabled,
        !split_kv && config.gate_row_stride.is_some(),
        !split_kv && config.has_sinks,
        config.token_logit_bias.is_some(),
        format.has_key_tiles(),
        format.is_int4(),
        config.num_groups,
    )
}

impl AttentionMetalKernel {
    fn new_with_mxu(
        context: &MetalContext,
        config: &AttentionKernelConfig,
        use_mxu: bool,
    ) -> Result<Self, MetalError> {
        let has_token_logit_bias = config.token_logit_bias.is_some();
        assert!(
            !has_token_logit_bias || config.sparse_compression_ratio.is_none(),
            "token logit bias with sparse attention"
        );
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
        let matrix_kernel = |simdgroups, sparse, mask_free, trie_mode, is_split| {
            new_matrix_kernel(
                context,
                config,
                use_mxu,
                simdgroups,
                sparse,
                mask_free,
                trie_mode,
                is_split,
                CodeFormat::Int8,
            )
        };
        let matrix_kernels = |simdgroups, sparse: Option<(u32, bool)>| -> Result<MatrixKernels, MetalError> {
            let pair = |is_split| -> Result<_, MetalError> {
                Ok([
                    matrix_kernel(simdgroups, sparse, false, TrieMode::Disabled, is_split)?,
                    matrix_kernel(simdgroups, sparse, false, TrieMode::Enabled, is_split)?,
                ])
            };
            // Simd output: bf16 only, no dense head slicing (costs M2 occupancy).
            let writes_output = config.data_type == DataType::BF16 && (use_mxu || sparse.is_some() || slices == 1);
            Ok(MatrixKernels {
                split: pair(true)?,
                output: writes_output.then(|| pair(false)).transpose()?,
            })
        };
        let mut tiles = Vec::new();
        for simdgroups in [1, 2, 4, 6, 8] {
            // Non-MXU: the one-simdgroup tile spills; two simdgroups cover its rows.
            if simdgroups % slices != 0 || (!use_mxu && simdgroups == 1) {
                continue;
            }
            let plain_causal = use_mxu && !config.is_kv_cache_ring && config.sliding_window_size.is_none();
            tiles.push(KernelTile {
                simdgroups,
                rows: tile_rows(simdgroups),
                kernels: matrix_kernels(simdgroups, None)?,
                mask_free_split: plain_causal
                    .then(|| matrix_kernel(simdgroups, None, true, TrieMode::Disabled, true))
                    .transpose()?,
                mixed: MixedKernels::default(),
            });
        }
        let mut vector = Vec::new();
        if !use_mxu {
            for (queries, split_kv) in [(1, false), (1, true), (2, true)] {
                let kernel =
                    |trie_mode| new_vector_kernel(context, config, queries, split_kv, trie_mode, CodeFormat::Int8);
                vector.push([kernel(TrieMode::Disabled)?, kernel(TrieMode::Enabled)?]);
            }
        }
        Ok(Self {
            config: *config,
            use_mxu,
            tiles,
            vector,
            mixed_vector: Default::default(),
            demote: Default::default(),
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
                    Ok(KernelTile {
                        rows,
                        simdgroups,
                        mask_free_split: None,
                        mixed: MixedKernels::default(),
                        kernels: matrix_kernels(simdgroups, sparse_options(config, use_mxu, rows))?,
                    })
                })
                .transpose()?,
            mixed_sparse: Default::default(),
        })
    }
}

impl AttentionMetalKernel {
    fn params(
        &self,
        prefix_length: u32,
        suffix_length: u32,
    ) -> AttnParams {
        let (head_dim, num_q_heads, num_groups) =
            (self.config.head_dim, self.config.num_q_heads, self.config.num_groups);
        let gqa_factor = num_q_heads / num_groups;
        let kv_length = prefix_length + suffix_length;
        AttnParams {
            q_strides: [0, gqa_factor * suffix_length * head_dim, head_dim],
            k_strides: [0, head_dim, num_groups * head_dim],
            v_strides: [0, head_dim, num_groups * head_dim],
            o_strides: [0, head_dim, num_q_heads * head_dim],
            gqa_factor,
            scale: self.config.scale.unwrap_or(1.0 / (head_dim as f32).sqrt()),
            q_len: suffix_length,
            k_len: kv_length,
            q_off: prefix_length,
            nk: kv_length.div_ceil(kv_layout::TILE_KEYS),
        }
    }

    /// Attention in one pass. Only sparse kernels can read demoted rows this way.
    fn encode_pass(
        &self,
        input: AttentionInput<impl BufferRef<Metal>, impl BufferRef<Metal>, impl BufferRef<Metal>>,
        demoted: Option<DemotedCodes<'_, Metal>>,
        arguments: AttentionArguments<
            impl BufferRef<Metal>,
            impl BufferRef<Metal>,
            impl BufferRef<Metal>,
            impl BufferRef<Metal>,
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
            relative_logits,
        } = arguments;
        assert_eq!(
            relative_logits.is_some(),
            self.config.token_logit_bias.is_some(),
            "relative_logits must match AttentionKernelConfig::token_logit_bias"
        );
        let relative_extent = self.config.token_logit_bias.map(|bias| bias.relative_extent);
        let sink_row_stride = sinks.map(|_| self.config.token_logit_bias.map_or(0, |bias| bias.sink_row_stride));
        let config = &self.config;
        assert!(demoted.is_none() || key_blocks.is_some(), "one pass over demoted rows needs a sparse kernel");
        assert!(
            demoted.is_none() || (cache.prefix_len() + suffix_length) * config.num_groups < 1 << 30,
            "sparse kernels tag the row indices of INT4 rows in bit 30"
        );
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
        self.check_code_bytes(input.k_codes.size().max(input.v_codes.size()));
        let grouped_rows = gqa_factor * suffix_length;
        let params = self.params(prefix_len, suffix_length);
        let short_context = kv_length <= kv_layout::TILE_KEYS;
        let matrix = if key_blocks.is_some() {
            let tile =
                self.sparse.as_ref().expect("key_blocks must match AttentionKernelConfig::sparse_compression_ratio");
            Some((tile, suffix_length))
        } else if self.use_mxu || (!short_context && grouped_rows > 4) {
            self.matrix_tile(grouped_rows, suffix_length)
        } else {
            None
        };
        let direct_vector = matrix.is_none() && !self.use_mxu && short_context;
        let vector_queries = if grouped_rows.is_multiple_of(2) {
            2
        } else {
            1
        };
        let padded_rows = matrix.map_or(grouped_rows, |(tile, query_tiles)| query_tiles * tile.rows);
        let split_rows = num_groups * padded_rows;
        let gpu_cores = command_buffer.context().gpu_core_count.max(1);
        let num_splits = if direct_vector {
            1
        } else if let Some(key_blocks) = &key_blocks {
            policy::sparse_splits(
                gpu_cores,
                suffix_length * num_groups,
                key_blocks.blocks_per_query,
                config.sparse_compression_ratio.unwrap(),
            )
        } else {
            let threadgroups = matrix.map_or(split_rows.div_ceil(4 * vector_queries), |(_, tiles)| num_groups * tiles);
            let useful_simdgroups =
                matrix.map(|(tile, _)| (tile.simdgroups * grouped_rows.min(tile.rows)).div_ceil(tile.rows));
            policy::splits(
                &params,
                head_dim,
                split_rows,
                gpu_cores,
                threadgroups,
                useful_simdgroups,
                self.use_mxu,
                config.sliding_window_size,
            )
        };

        let trie_mode = trie.map_or(TrieMode::Disabled, |_| TrieMode::Enabled);
        let trie_index = trie_mode as usize;
        let matrix_output = matrix
            .filter(|_| num_splits == 1)
            .and_then(|(tile, _)| tile.kernels.output.as_ref())
            .map(|kernels| &kernels[trie_index]);
        let mixed_kernel = match (&demoted, matrix) {
            (Some(_), Some((tile, _))) => {
                let is_split = matrix_output.is_none();
                Some(get_or_try_init(&self.mixed_sparse[usize::from(is_split)][trie_index], || {
                    new_matrix_kernel(
                        command_buffer.context(),
                        config,
                        self.use_mxu,
                        tile.simdgroups,
                        sparse_options(config, self.use_mxu, tile.rows),
                        false,
                        trie_mode,
                        is_split,
                        CodeFormat::Mixed,
                    )
                })?)
            },
            _ => None,
        };
        let direct_output = direct_vector || matrix_output.is_some();
        let (output_gate, output_gate_stride, output_sinks, output_sink_row_stride) = if direct_output {
            (gate, config.gate_row_stride, sinks, sink_row_stride)
        } else {
            (None, None, None, None)
        };
        let mut partials = if direct_output {
            None
        } else {
            let rows = split_rows * num_splits;
            Some((
                command_buffer.allocate_scratch_for_shape(&[rows, head_dim], DataType::BF16)?,
                command_buffer.allocate_scratch_for_shape(&[rows], DataType::F32)?,
                command_buffer.allocate_scratch_for_shape(&[rows], DataType::F32)?,
            ))
        };
        let mut output =
            command_buffer.allocate_scratch_for_shape(&[suffix_length, num_q_heads, head_dim], config.data_type)?;
        if let Some((tile, query_tiles)) = matrix {
            let kernel = mixed_kernel.or(matrix_output).unwrap_or(&tile.kernels.split[trie_index]);
            let prefix = tile
                .mask_free_split
                .as_ref()
                .filter(|_| !direct_output && (trie.is_none() || relative_logits.is_none()));
            let prefix_splits = prefix.map_or(0, |_| {
                (0..num_splits)
                    .take_while(|split| ((split + 1) * params.nk / num_splits) * kv_layout::TILE_KEYS <= params.q_off)
                    .count() as u32
            });
            // Start the small masked tail first so it doesn't finish last.
            for (kernel, trie, split_base, split_count) in [
                (kernel, trie, prefix_splits, num_splits - prefix_splits),
                (prefix.unwrap_or(kernel), None, 0, prefix_splits),
            ] {
                if split_count == 0 {
                    continue;
                }
                let range = |row_bytes: usize| {
                    let bytes = split_rows as usize * row_bytes;
                    split_base as usize * bytes..(split_base + split_count) as usize * bytes
                };
                let (values, maxima, sums) = partials.as_mut().map_or((None, None, None), |(values, maxima, sums)| {
                    (
                        Some(values.subrange_mut(range(head_dim as usize * DataType::BF16.size_in_bytes()))),
                        Some(maxima.subrange_mut(range(DataType::F32.size_in_bytes()))),
                        Some(sums.subrange_mut(range(DataType::F32.size_in_bytes()))),
                    )
                });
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
                    values,
                    maxima,
                    sums,
                    direct_output.then_some(&mut output),
                    output_gate,
                    output_gate_stride,
                    output_sinks,
                    output_sink_row_stride,
                    relative_logits,
                    relative_extent,
                    params,
                    query_tiles,
                    num_splits,
                    split_base,
                    split_count,
                    suffix_length,
                    demoted.as_ref().map(|demoted| &demoted.placement.int4_bits),
                    demoted.as_ref().map(|demoted| KeyTiles {
                        listed_count: demoted.placement.int4_bit_count,
                        tail_offset: 0,
                    }),
                    key_blocks.as_ref().map(|blocks| blocks.query_blocks),
                    key_blocks.as_ref().map(|blocks| blocks.blocks_per_query),
                    demoted.as_ref().map(|demoted| demoted.k_codes),
                    demoted.as_ref().map(|demoted| demoted.v_codes),
                    command_buffer,
                );
            }
        } else {
            let variant = if direct_vector {
                0
            } else {
                vector_queries as usize
            };
            let (destination, maxima, sums) = partials
                .as_mut()
                .map_or((&mut output, None, None), |(values, maxima, sums)| (values, Some(maxima), Some(sums)));
            self.vector[variant][trie_index].encode(
                input.query_codes,
                input.query_scales,
                input.k_codes,
                input.k_scales,
                input.v_codes,
                input.v_scales,
                destination,
                maxima,
                sums,
                trie,
                cache.ring_params(),
                config.sliding_window_size,
                output_gate,
                output_sinks,
                output_gate_stride,
                output_sink_row_stride,
                relative_logits,
                relative_extent,
                params,
                split_rows,
                num_splits,
                None::<&<Metal as Backend>::GlobalGpuBuffer>,
                None,
                command_buffer,
            );
        }

        if let Some((values, maxima, sums)) = partials {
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
                sink_row_stride,
                command_buffer,
            );
        }
        Ok(output)
    }

    fn check_code_bytes(
        &self,
        bytes: usize,
    ) {
        assert!(
            !self.use_mxu || u32::try_from(bytes).is_ok(),
            "the MXU core addresses its K and V cache with 32-bit byte offsets"
        );
    }

    /// The kernel for `grouped_rows` and how many of its tiles cover them.
    fn matrix_tile(
        &self,
        grouped_rows: u32,
        suffix_length: u32,
    ) -> Option<(&KernelTile, u32)> {
        self.tiles
            .iter()
            .min_by_key(|tile| policy::tile_order(tile.rows, grouped_rows, suffix_length, self.use_mxu))
            .map(|tile| (tile, grouped_rows.div_ceil(tile.rows)))
    }
}

impl AttentionKernel<Metal> for AttentionMetalKernel {
    type Error = MetalError;

    fn kv_layout(&self) -> KVLayout {
        let layout = if self.use_mxu {
            kv_layout::KVLayout::MxuTiled
        } else {
            kv_layout::KVLayout::RowMajor
        };
        KVLayout::new(self.config.head_dim, self.config.num_groups, kv_layout::TILE_KEYS, layout as u32)
    }

    fn new(
        context: &MetalContext,
        config: AttentionKernelConfig,
    ) -> Result<Self, MetalError> {
        Self::new_with_mxu(context, &config, context.supports_mxu && config.data_type == DataType::BF16)
    }

    fn encode(
        &self,
        input: AttentionInput<impl BufferRef<Metal>, impl BufferRef<Metal>, impl BufferRef<Metal>>,
        arguments: AttentionArguments<
            impl BufferRef<Metal>,
            impl BufferRef<Metal>,
            impl BufferRef<Metal>,
            impl BufferRef<Metal>,
        >,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<<Metal as Backend>::ScratchBuffer, MetalError> {
        self.encode_pass(input, None, arguments, command_buffer)
    }

    fn demotion_tile_keys(&self) -> Option<u32> {
        let supported = self.config.is_causal
            && !self.config.is_kv_cache_ring
            && self.config.sliding_window_size.is_none()
            && self.config.token_logit_bias.is_none()
            && self.config.head_dim <= 256
            && policy::mixed_prefill_fits(self.config.num_q_heads, self.config.head_dim);
        supported.then_some(kv_layout::TILE_KEYS)
    }

    fn encode_mixed(
        &self,
        input: AttentionInput<impl BufferRef<Metal>, &dyn GpuBuffer<Metal>, &dyn GpuBuffer<Metal>>,
        demoted: DemotedCodes<'_, Metal>,
        arguments: AttentionArguments<
            impl BufferRef<Metal>,
            impl BufferRef<Metal>,
            impl BufferRef<Metal>,
            impl BufferRef<Metal>,
        >,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<<Metal as Backend>::ScratchBuffer, MetalError> {
        assert!(self.demotion_tile_keys().is_some(), "unsupported attention with demoted rows");
        assert!(
            demoted.placement.frozen_keys() <= arguments.cache.prefix_len(),
            "demoted rows outside of the committed prefix"
        );
        if arguments.key_blocks.is_some() {
            return self.encode_pass(input, Some(demoted), arguments, command_buffer);
        }
        self.check_code_bytes(input.k_codes.size().max(input.v_codes.size()));
        let command_buffer = &mut *command_buffer.debug_group("mixed attention core");
        let config = &self.config;
        let (head_dim, num_groups) = (config.head_dim, config.num_groups);
        let placement = demoted.placement;
        let suffix_length = arguments.suffix_length;
        let params = self.params(arguments.cache.prefix_len(), suffix_length);

        let grouped_rows = params.gqa_factor * suffix_length;
        let matrix =
            (self.use_mxu || grouped_rows > 4).then(|| self.matrix_tile(grouped_rows, suffix_length)).flatten();
        let vector_queries = if grouped_rows.is_multiple_of(2) {
            2
        } else {
            1
        };
        let padded_rows = matrix.map_or(grouped_rows, |(tile, query_tiles)| query_tiles * tile.rows);
        let split_rows = num_groups * padded_rows;
        let total_splits = policy::splits(
            &params,
            head_dim,
            split_rows,
            command_buffer.context().gpu_core_count.max(1),
            matrix.map_or(split_rows.div_ceil(4 * vector_queries), |(_, tiles)| num_groups * tiles),
            matrix.map(|(tile, _)| (tile.simdgroups * grouped_rows.min(tile.rows)).div_ceil(tile.rows)),
            self.use_mxu,
            None,
        );
        let int4_count = placement.int4_count;
        let format_tiles = [params.nk - int4_count, int4_count];
        let [int8_splits, int4_splits] = policy::format_splits(total_splits, format_tiles, suffix_length, self.use_mxu);
        let num_splits = int8_splits + int4_splits;

        let partial_rows = split_rows * num_splits;
        let mut values = command_buffer.allocate_scratch_for_shape(&[partial_rows, head_dim], DataType::BF16)?;
        let mut maxima = command_buffer.allocate_scratch_for_shape(&[partial_rows], DataType::F32)?;
        let mut sums = command_buffer.allocate_scratch_for_shape(&[partial_rows], DataType::F32)?;
        let mut output = command_buffer
            .allocate_scratch_for_shape(&[suffix_length, config.num_q_heads, head_dim], config.data_type)?;

        let int4_offset = int8_splits as usize * split_rows as usize;
        let context = command_buffer.context.clone();
        let mut dispatch = |format: CodeFormat,
                            [k_codes, v_codes]: [&dyn GpuBuffer<Metal>; 2],
                            listed_tiles: &<Metal as Backend>::GlobalGpuBuffer,
                            tiles: KeyTiles,
                            splits: u32,
                            first_row: usize|
         -> Result<(), MetalError> {
            let trie = arguments.trie.filter(|_| !format.is_int4());
            let trie_mode = if trie.is_some() {
                TrieMode::Enabled
            } else {
                TrieMode::Disabled
            };
            let rows = split_rows as usize * splits as usize;
            let range = |row_bytes: usize| first_row * row_bytes..(first_row + rows) * row_bytes;
            let mut values = (&mut values).subrange_mut(range(head_dim as usize * DataType::BF16.size_in_bytes()));
            let maxima = (&mut maxima).subrange_mut(range(DataType::F32.size_in_bytes()));
            let sums = (&mut sums).subrange_mut(range(DataType::F32.size_in_bytes()));
            if let Some((tile, query_tiles)) = matrix {
                let kernel = tile.mixed.get(format, trie_mode, || {
                    new_matrix_kernel(
                        &context,
                        config,
                        self.use_mxu,
                        tile.simdgroups,
                        None,
                        self.use_mxu && format.is_int4(),
                        trie_mode,
                        true,
                        format,
                    )
                })?;
                kernel.encode(
                    input.query_codes,
                    input.query_scales,
                    k_codes,
                    input.k_scales,
                    v_codes,
                    input.v_scales,
                    trie,
                    None,
                    None,
                    Some(values),
                    Some(maxima),
                    Some(sums),
                    None::<&mut <Metal as Backend>::ScratchBuffer>,
                    None::<&<Metal as Backend>::ScratchBuffer>,
                    None,
                    None::<&<Metal as Backend>::ScratchBuffer>,
                    None,
                    None::<&<Metal as Backend>::ScratchBuffer>,
                    None,
                    params,
                    query_tiles,
                    splits,
                    0,
                    splits,
                    suffix_length,
                    Some(listed_tiles),
                    Some(tiles),
                    None::<&<Metal as Backend>::ScratchBuffer>,
                    None,
                    None::<&dyn GpuBuffer<Metal>>,
                    None::<&dyn GpuBuffer<Metal>>,
                    command_buffer,
                );
            } else {
                let kernel = self.mixed_vector[vector_queries as usize - 1].get(format, trie_mode, || {
                    new_vector_kernel(&context, config, vector_queries, true, trie_mode, format)
                })?;
                kernel.encode(
                    input.query_codes,
                    input.query_scales,
                    k_codes,
                    input.k_scales,
                    v_codes,
                    input.v_scales,
                    values.reborrow(),
                    Some(maxima),
                    Some(sums),
                    trie,
                    None,
                    None,
                    None::<&<Metal as Backend>::ScratchBuffer>,
                    None::<&<Metal as Backend>::ScratchBuffer>,
                    None,
                    None,
                    None::<&<Metal as Backend>::ScratchBuffer>,
                    None,
                    params,
                    split_rows,
                    splits,
                    Some(listed_tiles),
                    Some(tiles),
                    command_buffer,
                );
            }
            Ok(())
        };
        dispatch(
            CodeFormat::Int8Tiles,
            [input.k_codes, input.v_codes],
            &placement.int8_tiles,
            KeyTiles {
                listed_count: placement.int8_count,
                tail_offset: int4_count,
            },
            int8_splits,
            0,
        )?;
        dispatch(
            CodeFormat::Int4Tiles,
            [demoted.k_codes, demoted.v_codes],
            &placement.int4_tiles,
            KeyTiles {
                listed_count: int4_count,
                tail_offset: 0,
            },
            int4_splits,
            int4_offset,
        )?;

        self.combine.encode(
            &values,
            &maxima,
            &sums,
            &mut output,
            arguments.gate,
            arguments.sinks,
            params,
            grouped_rows,
            padded_rows,
            num_groups,
            num_splits,
            config.gate_row_stride,
            // One row of sinks for all queries: `demotion_tile_keys` rules out a token logit bias.
            arguments.sinks.map(|_| 0),
            command_buffer,
        );
        Ok(output)
    }

    fn encode_demote(
        &self,
        int8: [&dyn GpuBuffer<Metal>; 2],
        int4: [&mut dyn GpuBuffer<Metal>; 2],
        tiles: Range<u32>,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MetalError> {
        let context = command_buffer.context.clone();
        let tile_vectors =
            kv_layout::TILE_KEYS * self.config.num_groups * self.config.head_dim / size_of::<[u32; 4]>() as u32;
        for (is_value, (int8, int4)) in int8.into_iter().zip(int4).enumerate() {
            let kernel = get_or_try_init(&self.demote[is_value], || {
                KVDemoteMetalKernel::new(&context, is_value == 1, self.use_mxu)
            })?;
            kernel.encode(
                int8,
                int4,
                tiles.start * tile_vectors,
                (tiles.end - tiles.start) * tile_vectors,
                command_buffer,
            );
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "../../../../../unit/backends/metal/kernel/attention/mod.rs"]
mod tests;
