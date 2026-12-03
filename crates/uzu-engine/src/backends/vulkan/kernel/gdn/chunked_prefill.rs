use crate::{
    backends::{
        common::{
            CommandBufferEncoding,
            kernel::{
                DeltaNetPrefillPrepKernel,
                delta_net_chunked_prefill::{DeltaNetChunkedPrefill, DeltaNetChunkedPrefillArgs},
            },
        },
        vulkan::{
            Error, VkCommandBufferEncoding, VkContext, Vulkan,
            gpu_types::constants::{DELTA_NET_CHUNKED_CHUNK, DELTA_NET_CHUNKED_MAX_GROUPS, DELTA_NET_HEAD_K_DIM},
            kernel::{
                DeltaNetChunkedOutputAndStateVulkanKernel, DeltaNetChunkedPrecomputeVulkanKernel,
                DeltaNetPrefillPrepVulkanKernel,
            },
        },
    },
    data_type::DataType,
};

const MIN_SUFFIX_LEN: u32 = 256;
const INNER_DATA_TYPE: DataType = DataType::F32;

pub struct VkDeltaNetChunkedPrefill {
    prep: DeltaNetPrefillPrepVulkanKernel,
    precompute: DeltaNetChunkedPrecomputeVulkanKernel,
    output_and_state: DeltaNetChunkedOutputAndStateVulkanKernel,
}

impl DeltaNetChunkedPrefill for VkDeltaNetChunkedPrefill {
    type Backend = Vulkan;

    fn new(
        context: &VkContext,
        outer_data_type: DataType,
        head_dim: u32,
        groups_per_head: u32,
    ) -> Result<Option<Self>, Error> {
        if !matches!(outer_data_type, DataType::F32 | DataType::BF16)
            || head_dim != DELTA_NET_HEAD_K_DIM
            || groups_per_head > DELTA_NET_CHUNKED_MAX_GROUPS
        {
            return Ok(None);
        }
        Ok(Some(Self {
            prep: DeltaNetPrefillPrepKernel::new(context, outer_data_type, INNER_DATA_TYPE, head_dim, true)?,
            precompute: DeltaNetChunkedPrecomputeVulkanKernel::new(context)?,
            output_and_state: DeltaNetChunkedOutputAndStateVulkanKernel::new(context, outer_data_type)?,
        }))
    }

    fn should_use(
        &self,
        suffix_len: u32,
    ) -> bool {
        suffix_len >= MIN_SUFFIX_LEN
    }

    fn encode(
        &self,
        args: DeltaNetChunkedPrefillArgs<'_, Vulkan>,
        command_buffer: &mut VkCommandBufferEncoding,
    ) -> Result<(), Error> {
        let suffix_len = args.suffix_len;
        let num_chunks = suffix_len.div_ceil(DELTA_NET_CHUNKED_CHUNK);
        let mut q_norm = command_buffer.allocate_scratch_for_shape(&[suffix_len, args.key_dim], INNER_DATA_TYPE)?;
        let mut k_norm = command_buffer.allocate_scratch_for_shape(&[suffix_len, args.key_dim], INNER_DATA_TYPE)?;
        let mut beta = command_buffer.allocate_scratch_for_shape(&[suffix_len, args.num_heads], INNER_DATA_TYPE)?;
        let mut log_decay =
            command_buffer.allocate_scratch_for_shape(&[suffix_len, args.num_heads], INNER_DATA_TYPE)?;
        let mut g = command_buffer.allocate_scratch_for_shape(&[args.num_heads, suffix_len], INNER_DATA_TYPE)?;
        let mut qk = command_buffer.allocate_scratch_for_shape(
            &[num_chunks, args.num_heads, DELTA_NET_CHUNKED_CHUNK, DELTA_NET_CHUNKED_CHUNK],
            INNER_DATA_TYPE,
        )?;
        let mut t_mat = command_buffer.allocate_scratch_for_shape(
            &[num_chunks, args.num_heads, DELTA_NET_CHUNKED_CHUNK, DELTA_NET_CHUNKED_CHUNK],
            INNER_DATA_TYPE,
        )?;

        self.prep.encode(
            args.in_projected,
            args.a_log,
            args.dt_bias,
            &mut q_norm,
            &mut k_norm,
            &mut beta,
            &mut log_decay,
            args.num_heads,
            args.num_groups,
            args.key_dim,
            args.value_dim,
            suffix_len,
            command_buffer,
        );
        self.precompute.encode(
            &q_norm,
            &k_norm,
            &log_decay,
            &beta,
            &mut g,
            &mut qk,
            &mut t_mat,
            args.num_heads,
            args.num_groups,
            args.key_dim,
            suffix_len,
            command_buffer,
        );
        self.output_and_state.encode(
            &q_norm,
            &k_norm,
            args.in_projected,
            &qk,
            &t_mat,
            &g,
            &beta,
            args.ssm_state,
            args.delta_output,
            args.num_heads,
            args.num_groups,
            args.value_head_dim,
            args.key_dim,
            args.value_dim,
            suffix_len,
            command_buffer,
        );
        Ok(())
    }
}
