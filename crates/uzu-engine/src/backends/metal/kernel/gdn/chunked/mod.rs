use crate::{
    backends::{
        common::{
            Backend, CommandBufferEncoding,
            kernel::delta_net_chunked_prefill::{DeltaNetChunkedPrefill, DeltaNetChunkedPrefillArgs},
        },
        metal::{
            Metal,
            command_buffer::MetalCommandBufferEncoding,
            context::MetalContext,
            kernel::{DeltaNetChunkedOutputAndStateMetalKernel, DeltaNetChunkedPrecomputeMetalKernel},
        },
    },
    data_type::DataType,
};

const MXU_MIN_T: u32 = 96;
const CHUNK_SIZE: u32 = 64;
const VT: u32 = 32;
const INNER_DATA_TYPE: DataType = DataType::F32;

pub struct MetalDeltaNetChunkedPrefill {
    min_t: u32,
    precompute: DeltaNetChunkedPrecomputeMetalKernel,
    output_and_state: DeltaNetChunkedOutputAndStateMetalKernel,
}

impl DeltaNetChunkedPrefill<Metal> for MetalDeltaNetChunkedPrefill {
    fn new(
        context: &MetalContext,
        outer_data_type: DataType,
        head_dim: u32,
        groups_per_head: u32,
    ) -> Result<Option<Self>, <Metal as Backend>::Error> {
        if outer_data_type == DataType::F16 {
            return Ok(None);
        }

        if !context.supports_mxu {
            return Ok(None);
        }

        // The precompute kernel assigns one grouped v-head to each of its four simdgroups.
        if groups_per_head > 4 {
            return Ok(None);
        }

        let scratch_data_type = if outer_data_type == DataType::BF16 {
            DataType::BF16
        } else {
            INNER_DATA_TYPE
        };

        Ok(Some(Self {
            min_t: MXU_MIN_T,
            precompute: DeltaNetChunkedPrecomputeMetalKernel::new(context, outer_data_type, head_dim, CHUNK_SIZE)?,
            output_and_state: DeltaNetChunkedOutputAndStateMetalKernel::new(
                context,
                outer_data_type,
                outer_data_type,
                scratch_data_type,
                head_dim,
                VT,
                true,
            )?,
        }))
    }

    fn should_use(
        &self,
        suffix_len: u32,
    ) -> bool {
        suffix_len >= self.min_t
    }

    fn encode(
        &self,
        args: DeltaNetChunkedPrefillArgs<'_, Metal>,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<(), <Metal as Backend>::Error> {
        let suffix_len = args.suffix_len;
        let num_chunks = suffix_len.div_ceil(CHUNK_SIZE);

        let mut token_scales =
            command_buffer.allocate_scratch_for_shape(&[args.num_heads, suffix_len, 4], INNER_DATA_TYPE)?;
        let mut qk = command_buffer
            .allocate_scratch_for_shape(&[num_chunks, args.num_heads, CHUNK_SIZE, CHUNK_SIZE], INNER_DATA_TYPE)?;
        let mut t_mat = command_buffer
            .allocate_scratch_for_shape(&[num_chunks, args.num_heads, CHUNK_SIZE, CHUNK_SIZE], DataType::BF16)?;

        self.precompute.encode(
            args.in_projected,
            args.a_log,
            args.dt_bias,
            &mut token_scales,
            &mut qk,
            &mut t_mat,
            args.num_heads,
            args.num_groups,
            args.key_dim,
            args.value_dim,
            suffix_len,
            command_buffer,
        );
        self.output_and_state.encode(
            args.in_projected,
            &token_scales,
            &qk,
            &t_mat,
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
