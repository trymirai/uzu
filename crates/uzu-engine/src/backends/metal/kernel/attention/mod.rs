mod policy;

use crate::{
    backends::{
        common::{
            Backend, BufferMut, BufferRef, CommandBufferEncoding,
            kernel::{
                AttentionArguments, AttentionInput, AttentionKernel, AttentionKernelConfig,
                kv_layout::{KVLayout, KVPlane},
            },
        },
        metal::{
            Metal,
            command_buffer::MetalCommandBufferEncoding,
            context::MetalContext,
            error::MetalError,
            gpu_types::{attention::AttnParams, kv_layout},
            kernel::{
                AttentionMatrixCombineMetalKernel, AttentionMatrixMetalKernel, AttentionVectorMetalKernel,
                StateCopyKVMetalKernel,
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
    combine: AttentionMatrixCombineMetalKernel,
    sparse: Option<KernelTile>,
}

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
        let matrix_kernel = |simdgroups, sparse: Option<(u32, bool)>, mask_free, trie_mode, is_split: bool| {
            let is_sparse = sparse.is_some();
            AttentionMatrixMetalKernel::new(
                context,
                DataType::BF16,
                config.head_dim,
                use_mxu,
                simdgroups,
                is_sparse,
                !is_sparse && config.is_causal,
                !is_sparse && config.is_kv_cache_ring,
                !is_sparse && config.sliding_window_size.is_some(),
                mask_free,
                matches!(trie_mode, TrieMode::Enabled),
                is_split,
                !is_split && config.gate_row_stride.is_some(),
                !is_split && config.has_sinks,
                has_token_logit_bias,
                config.num_groups,
                sparse.map(|(compression_ratio, _)| compression_ratio),
                sparse.map(|(_, skip_padding)| skip_padding),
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
                        has_token_logit_bias,
                        config.num_groups,
                    )
                };
                vector.push([kernel(false)?, kernel(true)?]);
            }
        }
        Ok(Self {
            config: *config,
            use_mxu,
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
                    let skip_padding = use_mxu && config.num_q_heads / config.num_groups <= rows / 2;
                    Ok(KernelTile {
                        rows,
                        simdgroups,
                        mask_free_split: None,
                        kernels: matrix_kernels(simdgroups, Some((compression_ratio, skip_padding)))?,
                    })
                })
                .transpose()?,
        })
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

    fn copy_kv_rows(
        src: impl BufferRef<Metal>,
        dst: impl BufferMut<Metal>,
        layout: KVLayout,
        plane: KVPlane,
        first: u32,
        count: u32,
        restore: bool,
        command: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MetalError> {
        let kernel = StateCopyKVMetalKernel::new(command.context())?;
        kernel.encode(
            src,
            dst,
            first,
            count,
            layout.head_dim,
            layout.num_kv_heads,
            layout.backend_opaque_layout,
            matches!(plane, KVPlane::Scales) as u32,
            matches!(plane, KVPlane::ValueCodes) as u32,
            restore as u32,
            command,
        );
        Ok(())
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
        let params = AttnParams {
            q_strides: [0, grouped_rows * head_dim, head_dim],
            k_strides: [0, head_dim, num_groups * head_dim],
            v_strides: [0, head_dim, num_groups * head_dim],
            o_strides: [0, head_dim, num_q_heads * head_dim],
            gqa_factor,
            scale: config.scale.unwrap_or(1.0 / (head_dim as f32).sqrt()),
            q_len: suffix_length,
            k_len: kv_length,
            q_off: prefix_len,
            nk: kv_length.div_ceil(kv_layout::TILE_KEYS),
        };
        let short_context = kv_length <= kv_layout::TILE_KEYS;
        let matrix = if key_blocks.is_some() {
            let tile =
                self.sparse.as_ref().expect("key_blocks must match AttentionKernelConfig::sparse_compression_ratio");
            Some((tile, suffix_length))
        } else if self.use_mxu || (!short_context && grouped_rows > 4) {
            self.tiles
                .iter()
                .min_by_key(|tile| policy::tile_order(tile.rows, grouped_rows, suffix_length, self.use_mxu))
                .map(|tile| (tile, grouped_rows.div_ceil(tile.rows)))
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

        let trie_index = trie.map_or(TrieMode::Disabled, |_| TrieMode::Enabled) as usize;
        let matrix_output = matrix
            .filter(|_| num_splits == 1)
            .and_then(|(tile, _)| tile.kernels.output.as_ref())
            .map(|kernels| &kernels[trie_index]);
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
            let kernel = matrix_output.unwrap_or(&tile.kernels.split[trie_index]);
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
                    key_blocks.as_ref().map(|blocks| blocks.query_blocks),
                    key_blocks.as_ref().map(|blocks| blocks.blocks_per_query),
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
}

#[cfg(test)]
#[path = "../../../../../unit/backends/metal/kernel/attention/mod.rs"]
mod tests;
