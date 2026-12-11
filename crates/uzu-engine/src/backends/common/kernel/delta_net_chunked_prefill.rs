#[cfg(any(backend = "webgpu", backend = "cpu"))]
use crate::backends::common::kernel::Unsupported;
use crate::{
    backends::common::{Backend, CommandBuffer, GpuBuffer},
    data_type::DataType,
};

pub struct DeltaNetChunkedPrefillArgs<'a, B: Backend> {
    pub in_projected: &'a B::ScratchBuffer,
    pub a_log: &'a B::GlobalGpuBuffer,
    pub dt_bias: &'a B::GlobalGpuBuffer,
    pub ssm_state: &'a mut dyn GpuBuffer<B>,
    pub delta_output: &'a mut B::ScratchBuffer,
    pub num_heads: u32,
    pub num_groups: u32,
    pub value_head_dim: u32,
    pub key_dim: u32,
    pub value_dim: u32,
    pub suffix_len: u32,
}

pub trait DeltaNetChunkedPrefill<B: Backend>: Sized + Send + Sync {
    fn new(
        context: &B::Context,
        outer_data_type: DataType,
        head_dim: u32,
        groups_per_head: u32,
    ) -> Result<Option<Self>, B::Error>;

    fn should_use(
        &self,
        suffix_len: u32,
    ) -> bool;

    fn encode(
        &self,
        args: DeltaNetChunkedPrefillArgs<'_, B>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer<B>>::Encoding,
    ) -> Result<(), B::Error>;
}

#[cfg(any(backend = "webgpu", backend = "cpu"))]
impl<B: Backend> DeltaNetChunkedPrefill<B> for Unsupported<B> {
    fn new(
        _context: &B::Context,
        _outer_data_type: DataType,
        _head_dim: u32,
        _groups_per_head: u32,
    ) -> Result<Option<Self>, B::Error> {
        Ok(None)
    }

    fn should_use(
        &self,
        _suffix_len: u32,
    ) -> bool {
        match self.never {}
    }

    fn encode(
        &self,
        _args: DeltaNetChunkedPrefillArgs<'_, B>,
        _command_buffer: &mut <B::CommandBuffer as CommandBuffer<B>>::Encoding,
    ) -> Result<(), B::Error> {
        match self.never {}
    }
}
