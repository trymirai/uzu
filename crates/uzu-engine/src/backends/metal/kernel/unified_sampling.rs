use crate::{
    backends::{
        common::{
            BufferMut, BufferRef, CommandBufferEncoding,
            kernel::unified_sampling::{UnifiedSampling, UnifiedSamplingKernels},
        },
        metal::{
            Metal,
            command_buffer::MetalCommandBufferEncoding,
            context::MetalContext,
            error::MetalError,
            gpu_types::sampling::{ROW_SYNC_SCRATCH_WORDS, THREADGROUPS_PER_SPLIT_ROW},
        },
    },
    data_type::DataType,
};

pub struct MetalUnifiedSampling(UnifiedSamplingKernels<Metal>);

impl UnifiedSampling<Metal> for MetalUnifiedSampling {
    fn new(
        _context: &MetalContext,
        data_type: DataType,
    ) -> Result<Self, MetalError> {
        Ok(Self(UnifiedSamplingKernels::new(data_type)))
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
        //TODO: split filtered ones
        let splits = context.supports_dynamic_caching
            && seeds.is_some()
            && top_k.is_none()
            && top_p.is_none()
            && min_p.is_none()
            && rows <= context.gpu_core_count / 2;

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
            sync_scratch.as_mut().map(|scratch| (THREADGROUPS_PER_SPLIT_ROW, scratch)),
            command_buffer,
        )
    }
}
