use crate::{
    backends::{
        common::{
            Backend, BufferMut, BufferRef, CommandBufferEncoding, Kernels,
            gpu_types::{
                gated_residual::GatedResidualReadWeights,
                moe::{MoeExpertFormat, MoeRoutingMode, MoeWeights},
            },
            kernel::{
                AttentionArguments, AttentionInput, AttentionKernel, AttentionKernelConfig, Unsupported,
                gated_residual::GatedResidualReadKernel,
                kv_layout::KVLayout,
                matmul::{MatmulArguments, MatmulKernel},
                moe::{MoeExpertActivation, MoeKernel},
                radix_top_k_small::RadixTopKSmall,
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
    type GatedResidualReadKernel = Unsupported<WebGPU>;
    type MoeKernel = Unsupported<WebGPU>;
    type RadixTopKSmall = Unsupported<WebGPU>;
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

impl GatedResidualReadKernel for Unsupported<WebGPU> {
    type Backend = WebGPU;

    fn supported(
        _context: &WebGPUContext,
        _model_dim: u32,
        _stream_count: u32,
        _low_rank_dim: u32,
    ) -> Result<bool, WebGPUError> {
        Ok(false)
    }

    fn new(
        _context: &WebGPUContext,
        _model_dim: u32,
        _stream_count: u32,
        _low_rank_dim: u32,
        _has_injection: bool,
        _has_mix_rht: bool,
        _epsilon: f32,
        _scale_offset: f32,
    ) -> Result<Self, WebGPUError> {
        Err(WebGPUError::NotSupported)
    }

    fn encode(
        &self,
        _stream: impl BufferRef<Backend = WebGPU>,
        _weights: GatedResidualReadWeights<'_, WebGPU>,
        _mixed_output: impl BufferMut<Backend = WebGPU>,
        _injection_output: Option<impl BufferMut<Backend = WebGPU>>,
        _row_offset: u32,
        _row_count: u32,
        _command_buffer: &mut WebGPUCommandBufferEncoding,
    ) -> Result<(), WebGPUError> {
        unreachable!()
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

#[cfg(test)]
#[path = "../../../unit/backends/webgpu/kernel/mod.rs"]
mod tests;
