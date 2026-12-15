use crate::{
    backends::{
        common::{
            BufferMut, BufferRef,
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

impl UnifiedSampling for MetalUnifiedSampling {
    type Backend = Metal;

    fn new(
        _context: &MetalContext,
        data_type: DataType,
    ) -> Result<Self, MetalError> {
        Ok(Self(UnifiedSamplingKernels::new(data_type)))
    }

    fn encode(
        &self,
        logits: impl BufferRef<Backend = Metal>,
        output: impl BufferMut<Backend = Metal>,
        seeds: Option<impl BufferRef<Backend = Metal>>,
        bitmask: Option<impl BufferRef<Backend = Metal>>,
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
        let threadgroups_per_row = if context.supports_dynamic_caching
            && seeds.is_some()
            && top_k.is_none()
            && top_p.is_none()
            && min_p.is_none()
            && rows <= context.gpu_core_count / 2
        {
            THREADGROUPS_PER_SPLIT_ROW
        } else {
            1
        };
        self.0.encode(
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
            threadgroups_per_row,
            ROW_SYNC_SCRATCH_WORDS,
            command_buffer,
        )
    }
}
