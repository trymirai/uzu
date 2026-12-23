use crate::{
    backends::{
        common::{
            BufferMut, BufferRef, CommandBufferEncoding,
            kernel::unified_sampling::{UnifiedSampling, UnifiedSamplingKernels},
        },
        metal::{
            Metal,
            command_buffer::MetalCommandBufferEncoding,
            error::MetalError,
            gpu_types::sampling::{MAX_THREADGROUPS_PER_ROW, ROW_SYNC_SCRATCH_WORDS},
        },
    },
    data_type::DataType,
};

pub struct MetalUnifiedSampling(UnifiedSamplingKernels<Metal>);

impl UnifiedSampling<Metal> for MetalUnifiedSampling {
    fn new(data_type: DataType) -> Self {
        Self(UnifiedSamplingKernels::new(data_type))
    }

    fn encode(
        &self,
        logits: impl BufferRef<Metal>,
        output: impl BufferMut<Metal>,
        seeds: Option<impl BufferRef<Metal>>,
        bitmask: Option<impl BufferRef<Metal>>,
        temperature: Option<f32>,
        top_k: Option<u32>,
        top_p: Option<f32>,
        min_p: Option<f32>,
        vocab_size: u32,
        rows: u32,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MetalError> {
        let context = &command_buffer.context;
        // Split only on M3+ to avoid cross-workgroup stalls on M1/M2.
        let splits = context.supports_dynamic_caching
            && top_k.is_none()
            && top_p.is_none()
            && min_p.is_none()
            && rows <= context.gpu_core_count;
        // Four per core came from sweeping split counts on 10-, 20- and 40-core GPUs.
        let threadgroups_per_row =
            (4 * context.gpu_core_count / rows.max(1)).next_power_of_two().min(MAX_THREADGROUPS_PER_ROW);

        let mut sync_scratch = splits
            .then(|| {
                command_buffer
                    .allocate_constant_from_slice(&vec![0u32; rows as usize * ROW_SYNC_SCRATCH_WORDS as usize])
            })
            .transpose()?;

        self.0.encode_split(
            logits,
            output,
            seeds,
            bitmask,
            temperature,
            top_k,
            top_p,
            min_p,
            vocab_size,
            rows,
            sync_scratch.as_mut().map(|scratch| (threadgroups_per_row, scratch)),
            command_buffer,
        )
    }
}
