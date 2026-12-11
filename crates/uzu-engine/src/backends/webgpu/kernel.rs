use crate::{
    backends::{
        common::{
            Backend, BufferMut, BufferRef, CommandBufferEncoding, Kernels,
            gpu_types::moe::{MoeExpertFormat, MoeRoutingMode, MoeWeights},
            kernel::{
                AttentionArguments, AttentionInput, AttentionKernel, AttentionKernelConfig, Unsupported,
                kv_layout::KVLayout,
                matmul::{MatmulArguments, MatmulKernel},
                moe::{MoeExpertActivation, MoeKernel},
                radix_top_k_small::RadixTopKSmall,
                unified_sampling::UnifiedSampling,
            },
        },
        webgpu::{
            WebGPU, buffer::binding_parts, command_buffer::WebGPUCommandBufferEncoding, context::WebGPUContext,
            error::WebGPUError,
        },
    },
    data_type::DataType,
};

include!(concat!(env!("OUT_DIR"), "/webgpu.rs"));

impl Kernels for WebGPUKernels {
    type Backend = WebGPU;

    autogen_kernels!();
    type AttentionKernel = Unsupported<WebGPU>;
    type IndexerKernel = Unsupported<WebGPU>;
    type DeltaNetChunkedPrefill = Unsupported<WebGPU>;
    type DeltaNetTreeVerify = Unsupported<WebGPU>;
    type MatmulKernel = Unsupported<WebGPU>;
    type MoeKernel = Unsupported<WebGPU>;
    type RadixTopKSmall = Unsupported<WebGPU>;
    type UnifiedSampling = Unsupported<WebGPU>;
}

impl AttentionKernel for Unsupported<WebGPU> {
    type Backend = WebGPU;
    type Error = WebGPUError;

    fn kv_layout(&self) -> KVLayout {
        unreachable!()
    }

    fn new(
        _context: &WebGPUContext,
        _config: AttentionKernelConfig,
    ) -> Result<Self, WebGPUError> {
        Err(WebGPUError::NotSupported)
    }

    fn encode(
        &self,
        _input: AttentionInput<
            impl BufferRef<Backend = WebGPU>,
            impl BufferRef<Backend = WebGPU>,
            impl BufferRef<Backend = WebGPU>,
        >,
        _arguments: AttentionArguments<
            '_,
            WebGPU,
            impl BufferRef<Backend = WebGPU>,
            impl BufferRef<Backend = WebGPU>,
            impl BufferRef<Backend = WebGPU>,
        >,
        _command_buffer: &mut WebGPUCommandBufferEncoding,
    ) -> Result<<WebGPU as Backend>::ScratchBuffer, WebGPUError> {
        Err(WebGPUError::NotSupported)
    }
}

impl MatmulKernel for Unsupported<WebGPU> {
    type Backend = WebGPU;
    type Error = WebGPUError;
    type WeightsLayout = ();

    fn new(
        _context: &WebGPUContext,
        _weights_data_type: DataType,
        _input_data_type: DataType,
        _output_data_type: DataType,
    ) -> Result<Self, WebGPUError> {
        Err(WebGPUError::NotSupported)
    }

    fn encode(
        &mut self,
        _arguments: MatmulArguments<
            '_,
            WebGPU,
            impl BufferRef<Backend = WebGPU>,
            impl BufferRef<Backend = WebGPU>,
            impl BufferMut<Backend = WebGPU>,
            impl BufferRef<Backend = WebGPU>,
        >,
        _command_buffer: &mut WebGPUCommandBufferEncoding,
    ) -> Result<(), WebGPUError> {
        Err(WebGPUError::NotSupported)
    }
}

impl MoeKernel for Unsupported<WebGPU> {
    type Backend = WebGPU;

    fn new(
        _context: &WebGPUContext,
        _model_dim: u32,
        _hidden_dim: u32,
        _num_shared_experts: u32,
        _num_routed_total_experts: u32,
        _num_routed_active_experts: u32,
        _has_shared_gate: bool,
        _has_router_bias: bool,
        _routing_mode: MoeRoutingMode,
        _weight_scale: f32,
        _activation: MoeExpertActivation,
        _expert_format: MoeExpertFormat,
    ) -> Result<Self, WebGPUError> {
        Err(WebGPUError::NotSupported)
    }

    fn encode(
        &self,
        _input: &<WebGPU as Backend>::ScratchBuffer,
        _weights: MoeWeights<'_, WebGPU>,
        _output: &mut <WebGPU as Backend>::ScratchBuffer,
        _batch_dim: u32,
        _command_buffer: &mut WebGPUCommandBufferEncoding,
    ) -> Result<(), WebGPUError> {
        unreachable!()
    }
}

impl RadixTopKSmall for Unsupported<WebGPU> {
    type Backend = WebGPU;

    fn new(_context: &WebGPUContext) -> Result<Self, WebGPUError> {
        Err(WebGPUError::NotSupported)
    }

    fn encode(
        &self,
        _input: impl BufferRef<Backend = WebGPU>,
        _output_ids: impl BufferMut<Backend = WebGPU>,
        _output_scores: impl BufferMut<Backend = WebGPU>,
        _rows: u32,
        _columns: u32,
        _k: u32,
        _sorted: bool,
        _command_buffer: &mut WebGPUCommandBufferEncoding,
    ) -> Result<(), WebGPUError> {
        Err(WebGPUError::NotSupported)
    }
}

impl UnifiedSampling for Unsupported<WebGPU> {
    type Backend = WebGPU;

    fn new(
        _context: &WebGPUContext,
        _data_type: DataType,
    ) -> Result<Self, WebGPUError> {
        Err(WebGPUError::NotSupported)
    }

    fn encode(
        &self,
        _logits: impl BufferRef<Backend = WebGPU>,
        _output: impl BufferMut<Backend = WebGPU>,
        _seeds: Option<impl BufferRef<Backend = WebGPU>>,
        _bitmask: Option<impl BufferRef<Backend = WebGPU>>,
        _temperature: Option<f32>,
        _top_k: Option<u32>,
        _top_p: Option<f32>,
        _min_p: Option<f32>,
        _vocab_size: u32,
        _rows: u32,
        _command_buffer: &mut WebGPUCommandBufferEncoding,
    ) -> Result<(), WebGPUError> {
        Err(WebGPUError::NotSupported)
    }
}

#[cfg(test)]
#[path = "../../../unit/backends/webgpu/kernel/mod.rs"]
mod tests;
