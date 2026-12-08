use crate::{
    backends::{
        common::{
            Backend, BufferRef, CommandBufferEncoding,
            kernel::{AttentionArguments, AttentionInput, AttentionKernel, AttentionKernelConfig, kv_layout::KVLayout},
        },
        vulkan::{
            Error, VkCommandBufferEncoding, VkContext, Vulkan,
            gpu_types::constants::{ATTENTION_GEMM_BLOCK_KEYS, ATTENTION_GEMM_QUERIES, ATTENTION_TWO_PASS_SIMDGROUPS},
            kernel::{AttentionGemmVulkanKernel, AttentionTwoPass1VulkanKernel, AttentionTwoPass2VulkanKernel},
        },
    },
    data_type::DataType,
};

const TWO_PASS_MAX_SUFFIX: u32 = 8;
const SPLIT_MAX_SUFFIX: u32 = 64;

pub struct VkAttentionKernel {
    config: AttentionKernelConfig,
    compute_units: u32,
    gemm: Option<[AttentionGemmVulkanKernel; 2]>,
    two_pass: [AttentionTwoPass1VulkanKernel; 2],
    sparse: Option<SparseAttentionKernels>,
    merge: AttentionTwoPass2VulkanKernel,
}

struct SparseAttentionKernels {
    compression_ratio: u32,
    gemm: Option<[AttentionGemmVulkanKernel; 2]>,
    two_pass: [AttentionTwoPass1VulkanKernel; 2],
}

impl AttentionKernel for VkAttentionKernel {
    type Backend = Vulkan;
    type Error = Error;

    fn new(
        context: &VkContext,
        config: AttentionKernelConfig,
    ) -> Result<Self, Error> {
        let gqa_factor = config.num_q_heads / config.num_groups;
        if config.token_logit_bias.is_some() && config.has_sinks {
            return Err(Error::NotSupported);
        }
        macro_rules! by_trie {
            ($kernel:ident, $is_sparse:expr, $compression_ratio:expr) => {{
                let new = |is_trie| {
                    $kernel::new(
                        context,
                        config.head_dim,
                        config.is_kv_cache_ring,
                        config.is_causal,
                        is_trie,
                        config.sliding_window_size.is_some(),
                        config.token_logit_bias.is_some(),
                        $is_sparse,
                        $compression_ratio,
                    )
                };
                Ok::<_, Error>([new(false)?, new(true)?])
            }};
        }
        let sparse = config
            .sparse_compression_ratio
            .map(|compression_ratio| {
                if config.is_kv_cache_ring
                    || config.sliding_window_size.is_some()
                    || !config.is_causal
                    || compression_ratio == 0
                {
                    return Err(Error::NotSupported);
                }
                let gemm = ([64, 128, 256].contains(&config.head_dim) && gqa_factor <= ATTENTION_GEMM_QUERIES)
                    .then(|| by_trie!(AttentionGemmVulkanKernel, true, compression_ratio))
                    .transpose()?;
                Ok(SparseAttentionKernels {
                    compression_ratio,
                    gemm,
                    two_pass: by_trie!(AttentionTwoPass1VulkanKernel, true, compression_ratio)?,
                })
            })
            .transpose()?;
        Ok(Self {
            config,
            compute_units: context.device().physical_device.gpu_core_count.unwrap_or(16),
            gemm: [64, 128, 256]
                .contains(&config.head_dim)
                .then(|| by_trie!(AttentionGemmVulkanKernel, false, 0))
                .transpose()?,
            two_pass: by_trie!(AttentionTwoPass1VulkanKernel, false, 0)?,
            sparse,
            merge: AttentionTwoPass2VulkanKernel::new(
                context,
                config.data_type,
                config.head_dim,
                config.has_sinks || config.token_logit_bias.is_some(),
                config.gate_row_stride.is_some(),
            )?,
        })
    }

    fn kv_layout(&self) -> KVLayout {
        KVLayout::new(self.config.head_dim, self.config.num_groups, 2, 0)
    }

    fn encode(
        &self,
        input: AttentionInput<
            impl BufferRef<Backend = Vulkan>,
            impl BufferRef<Backend = Vulkan>,
            impl BufferRef<Backend = Vulkan>,
        >,
        arguments: AttentionArguments<
            '_,
            Vulkan,
            impl BufferRef<Backend = Vulkan>,
            impl BufferRef<Backend = Vulkan>,
            impl BufferRef<Backend = Vulkan>,
            impl BufferRef<Backend = Vulkan>,
        >,
        command_buffer: &mut VkCommandBufferEncoding,
    ) -> Result<<Vulkan as Backend>::ScratchBuffer, Error> {
        let config = self.config;
        let suffix_length = arguments.suffix_length;
        let sequence_length = arguments.cache.prefix_len() + suffix_length;
        let sparse = match (arguments.key_blocks, &self.sparse) {
            (None, _) => None,
            (Some(key_blocks), Some(sparse)) => Some((key_blocks, sparse)),
            (Some(_), None) => panic!("key_blocks must match AttentionKernelConfig::sparse_compression_ratio"),
        };
        let key_budget = sparse.as_ref().map_or(sequence_length, |(key_blocks, sparse)| {
            (key_blocks.blocks_per_query + 1) * sparse.compression_ratio
        });
        command_buffer.declare_work(
            4 * u64::from(config.num_q_heads)
                * u64::from(suffix_length)
                * u64::from(key_budget)
                * u64::from(config.head_dim),
        );
        let gqa_factor = config.num_q_heads / config.num_groups;
        let mut output = command_buffer
            .allocate_scratch_for_shape(&[suffix_length, config.num_q_heads, config.head_dim], config.data_type)?;
        let use_gemm = suffix_length > TWO_PASS_MAX_SUFFIX
            && match &sparse {
                Some((_, sparse)) => sparse.gemm.is_some(),
                None => self.gemm.is_some(),
            };
        let blocks = if suffix_length <= TWO_PASS_MAX_SUFFIX {
            let base = config.num_q_heads.div_ceil(ATTENTION_TWO_PASS_SIMDGROUPS) * suffix_length;
            let target = (2 * self.compute_units).div_ceil(base.max(1)).clamp(8, 64);
            key_budget.div_ceil(16).min(target).max(1)
        } else if suffix_length <= SPLIT_MAX_SUFFIX {
            let base = if use_gemm {
                if sparse.is_some() {
                    suffix_length * config.num_groups
                } else {
                    (gqa_factor * suffix_length).div_ceil(ATTENTION_GEMM_QUERIES) * config.num_groups
                }
            } else {
                config.num_q_heads.div_ceil(ATTENTION_TWO_PASS_SIMDGROUPS) * suffix_length
            };
            let target = (2 * self.compute_units).div_ceil(base.max(1)).clamp(1, 32);
            key_budget.div_ceil(ATTENTION_GEMM_BLOCK_KEYS).min(target).max(1)
        } else {
            1
        };
        let rows = config.num_q_heads * suffix_length * blocks;
        let mut partials = command_buffer.allocate_scratch_for_shape(&[rows, config.head_dim], DataType::F32)?;
        let mut sums = command_buffer.allocate_scratch_for_shape(&[rows], DataType::F32)?;
        let mut maxs = command_buffer.allocate_scratch_for_shape(&[rows], DataType::F32)?;
        let is_trie = usize::from(arguments.trie.is_some());
        let ring_params = arguments.cache.ring_params();
        assert_eq!(
            arguments.token_logit_bias.is_some(),
            config.token_logit_bias.is_some(),
            "token_logit_bias must match AttentionKernelConfig::token_logit_bias"
        );
        let relative_logits = arguments.token_logit_bias.as_ref().map(|bias| bias.relative_logits);
        let relative_extent = config.token_logit_bias.map(|bias| bias.relative_extent);
        let scale = config.scale.unwrap_or(1.0 / (config.head_dim as f32).sqrt());
        let blocks_per_query = sparse.as_ref().map(|(key_blocks, _)| key_blocks.blocks_per_query);
        let command_buffer = &mut *command_buffer.debug_group("attention core");
        macro_rules! partials {
            ($kernel:expr) => {
                $kernel.encode(
                    input.query_codes,
                    input.query_scales,
                    input.k_codes,
                    input.k_scales,
                    input.v_codes,
                    input.v_scales,
                    &mut partials,
                    &mut sums,
                    &mut maxs,
                    gqa_factor,
                    config.num_groups,
                    sequence_length,
                    ring_params,
                    scale,
                    arguments.trie,
                    config.sliding_window_size,
                    relative_logits,
                    relative_extent,
                    sparse.as_ref().map(|(key_blocks, _)| key_blocks.query_blocks),
                    blocks_per_query,
                    config.num_q_heads,
                    suffix_length,
                    blocks,
                    command_buffer,
                )
            };
        }
        match (&sparse, &self.gemm) {
            (Some((_, sparse)), _) => match &sparse.gemm {
                Some(gemm) if use_gemm => partials!(gemm[is_trie]),
                _ => partials!(sparse.two_pass[is_trie]),
            },
            (None, Some(gemm)) if use_gemm => partials!(gemm[is_trie]),
            (None, _) => partials!(self.two_pass[is_trie]),
        }
        macro_rules! merge {
            ($sinks:expr, $sink_row_stride:expr) => {
                self.merge.encode(
                    &partials,
                    &sums,
                    &maxs,
                    &mut output,
                    $sinks,
                    arguments.gate,
                    config.num_q_heads,
                    suffix_length,
                    config.gate_row_stride,
                    $sink_row_stride,
                    blocks,
                    command_buffer,
                )
            };
        }
        // Per-head sinks repeat for every query.
        match (&arguments.token_logit_bias, config.token_logit_bias) {
            (Some(bias), Some(bias_config)) => merge!(Some(bias.sinks), bias_config.sink_row_stride),
            _ => merge!(arguments.sinks, 0),
        }
        Ok(output)
    }
}
