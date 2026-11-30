use crate::backends::common::Backend;

pub mod ancestor_attention;
pub mod indexer_cache_update;
pub mod kv_cache_update;
pub mod prepare;
pub mod stacked;

mod compute;
mod mask;
mod rope;

use crate::backends::{
    common::{
        BufferRef,
        kernel::{AttentionArguments, AttentionInput, AttentionKernel, AttentionKernelConfig, kv_layout::KVLayout},
    },
    cpu::{Cpu, command_buffer::CpuCommandBufferEncoding, context::CpuContext, error::CpuError},
};

pub struct AttentionCpuKernel {
    config: AttentionKernelConfig,
}

impl AttentionKernel<Cpu> for AttentionCpuKernel {
    type Error = CpuError;

    fn new(
        _context: &CpuContext,
        config: AttentionKernelConfig,
    ) -> Result<Self, CpuError> {
        if config.sparse_compression_ratio.is_some() {
            return Err(CpuError::NotSupported);
        }
        if config.token_logit_bias.is_some() && config.has_sinks {
            return Err(CpuError::NotSupported);
        }
        Ok(Self {
            config,
        })
    }

    fn kv_layout(&self) -> KVLayout {
        KVLayout::new(self.config.head_dim, self.config.num_groups, 1, 0)
    }

    fn encode(
        &self,
        input: AttentionInput<impl BufferRef<Cpu>, impl BufferRef<Cpu>, impl BufferRef<Cpu>>,
        arguments: AttentionArguments<
            '_,
            Cpu,
            impl BufferRef<Cpu>,
            impl BufferRef<Cpu>,
            impl BufferRef<Cpu>,
            impl BufferRef<Cpu>,
        >,
        command_buffer: &mut CpuCommandBufferEncoding,
    ) -> Result<<Cpu as Backend>::ScratchBuffer, CpuError> {
        compute::encode(input, arguments, self.config, command_buffer)
    }
}
