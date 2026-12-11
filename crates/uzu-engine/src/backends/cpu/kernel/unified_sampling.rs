use crate::{
    backends::{
        common::{
            BufferMut, BufferRef,
            kernel::unified_sampling::{UnifiedSampling, UnifiedSamplingKernels},
        },
        cpu::{Cpu, command_buffer::CpuCommandBufferEncoding, context::CpuContext, error::CpuError},
    },
    data_type::DataType,
};

pub struct CpuUnifiedSampling(UnifiedSamplingKernels<Cpu>);

impl UnifiedSampling for CpuUnifiedSampling {
    type Backend = Cpu;

    fn new(
        _context: &CpuContext,
        data_type: DataType,
    ) -> Result<Self, CpuError> {
        Ok(Self(UnifiedSamplingKernels::new(data_type)))
    }

    fn encode(
        &self,
        logits: impl BufferRef<Backend = Cpu>,
        output: impl BufferMut<Backend = Cpu>,
        seeds: Option<impl BufferRef<Backend = Cpu>>,
        bitmask: Option<impl BufferRef<Backend = Cpu>>,
        temperature: Option<f32>,
        top_k: Option<u32>,
        top_p: Option<f32>,
        min_p: Option<f32>,
        vocab_size: u32,
        rows: u32,
        command_buffer: &mut CpuCommandBufferEncoding,
    ) -> Result<(), CpuError> {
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
            1,
            0,
            command_buffer,
        )
    }
}
