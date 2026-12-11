use crate::{
    backends::{
        common::{
            BufferMut, BufferRef,
            kernel::unified_sampling::{UnifiedSampling, UnifiedSamplingKernels},
        },
        vulkan::{Error, VkCommandBufferEncoding, VkContext, Vulkan, command_buffer::UNREPORTED_CORES},
    },
    data_type::DataType,
};

pub struct VkUnifiedSampling(UnifiedSamplingKernels<Vulkan>);

impl UnifiedSampling for VkUnifiedSampling {
    type Backend = Vulkan;

    fn new(
        _context: &VkContext,
        data_type: DataType,
    ) -> Result<Self, Error> {
        Ok(Self(UnifiedSamplingKernels::new(data_type)))
    }

    fn encode(
        &self,
        logits: impl BufferRef<Backend = Vulkan>,
        output: impl BufferMut<Backend = Vulkan>,
        seeds: Option<impl BufferRef<Backend = Vulkan>>,
        bitmask: Option<impl BufferRef<Backend = Vulkan>>,
        temperature: Option<f32>,
        top_k: Option<u32>,
        top_p: Option<f32>,
        min_p: Option<f32>,
        vocab_size: u32,
        rows: u32,
        command_buffer: &mut VkCommandBufferEncoding,
    ) -> Result<(), Error> {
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
            command_buffer.context().device().physical_device.gpu_core_count.unwrap_or(UNREPORTED_CORES),
            command_buffer,
        )
    }
}
