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
    merge: AttentionTwoPass2VulkanKernel,
}

impl AttentionKernel for VkAttentionKernel {
    type Backend = Vulkan;
    type Error = Error;

    fn new(
        context: &VkContext,
        config: AttentionKernelConfig,
    ) -> Result<Self, Error> {
        if config.sparse_compression_ratio.is_some() {
            return Err(Error::NotSupported);
        }
        macro_rules! by_trie {
            ($kernel:ident) => {{
                let new = |is_trie| {
                    $kernel::new(
                        context,
                        config.head_dim,
                        config.is_kv_cache_ring,
                        config.is_causal,
                        is_trie,
                        config.sliding_window_size.is_some(),
                    )
                };
                Ok::<_, Error>([new(false)?, new(true)?])
            }};
        }
        Ok(Self {
            config,
            compute_units: context.device().physical_device.gpu_core_count.unwrap_or(16),
            gemm: [64, 128, 256].contains(&config.head_dim).then(|| by_trie!(AttentionGemmVulkanKernel)).transpose()?,
            two_pass: by_trie!(AttentionTwoPass1VulkanKernel)?,
            merge: AttentionTwoPass2VulkanKernel::new(
                context,
                config.data_type,
                config.head_dim,
                config.has_sinks,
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
        >,
        command_buffer: &mut VkCommandBufferEncoding,
    ) -> Result<<Vulkan as Backend>::ScratchBuffer, Error> {
        let config = self.config;
        let suffix_length = arguments.suffix_length;
        let sequence_length = arguments.cache.prefix_len() + suffix_length;
        command_buffer.declare_work(
            4 * u64::from(config.num_q_heads)
                * u64::from(suffix_length)
                * u64::from(sequence_length)
                * u64::from(config.head_dim),
        );
        let gqa_factor = config.num_q_heads / config.num_groups;
        let mut output = command_buffer
            .allocate_scratch_for_shape(&[suffix_length, config.num_q_heads, config.head_dim], config.data_type)?;
        let use_gemm = self.gemm.is_some() && suffix_length > TWO_PASS_MAX_SUFFIX;
        let blocks = if suffix_length <= TWO_PASS_MAX_SUFFIX {
            let base = config.num_q_heads.div_ceil(ATTENTION_TWO_PASS_SIMDGROUPS) * suffix_length;
            let target = (2 * self.compute_units).div_ceil(base.max(1)).clamp(8, 64);
            sequence_length.div_ceil(16).min(target).max(1)
        } else if suffix_length <= SPLIT_MAX_SUFFIX {
            let base = if use_gemm {
                (gqa_factor * suffix_length).div_ceil(ATTENTION_GEMM_QUERIES) * config.num_groups
            } else {
                config.num_q_heads.div_ceil(ATTENTION_TWO_PASS_SIMDGROUPS) * suffix_length
            };
            let target = (2 * self.compute_units).div_ceil(base.max(1)).clamp(1, 32);
            sequence_length.div_ceil(ATTENTION_GEMM_BLOCK_KEYS).min(target).max(1)
        } else {
            1
        };
        let rows = config.num_q_heads * suffix_length * blocks;
        let mut partials = command_buffer.allocate_scratch_for_shape(&[rows, config.head_dim], DataType::F32)?;
        let mut sums = command_buffer.allocate_scratch_for_shape(&[rows], DataType::F32)?;
        let mut maxs = command_buffer.allocate_scratch_for_shape(&[rows], DataType::F32)?;
        let is_trie = usize::from(arguments.trie.is_some());
        let ring_params = arguments.cache.ring_params();
        let scale = config.scale.unwrap_or(1.0 / (config.head_dim as f32).sqrt());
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
                    config.num_q_heads,
                    suffix_length,
                    blocks,
                    command_buffer,
                )
            };
        }
        match &self.gemm {
            Some(gemm) if use_gemm => partials!(gemm[is_trie]),
            _ => partials!(self.two_pass[is_trie]),
        }
        self.merge.encode(
            &partials,
            &sums,
            &maxs,
            &mut output,
            arguments.sinks,
            arguments.gate,
            config.num_q_heads,
            suffix_length,
            config.gate_row_stride,
            blocks,
            command_buffer,
        );
        Ok(output)
    }
}
