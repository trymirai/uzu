use crate::{
    backends::{
        common::{
            Backend, BufferMut, BufferRef, CommandBufferEncoding, Kernels,
            gpu_types::{
                gated_residual::{GatedResidualReadWeights, GatedResidualWeightsFormat},
                moe::{MoeRoutingMode, MoeWeights},
            },
            kernel::{
                AttentionArguments, AttentionInput, AttentionKernel, AttentionKernelConfig, Unsupported,
                gated_residual::{GatedResidualPendingWrite, GatedResidualReadKernel},
                kv_layout::KVLayout,
                matmul::{MatmulArguments, MatmulKernel},
                moe::{MoeExpertActivation, MoeExpertConfig, MoeKernel},
                radix_top_k_small::RadixTopKSmall,
                unified_sampling::UnifiedSamplingKernels,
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

impl Kernels<WebGPU> for WebGPUKernels {
    autogen_kernels!();
    type AttentionKernel = Unsupported<WebGPU>;
    type IndexerKernel = Unsupported<WebGPU>;
    type DeltaNetChunkedPrefill = Unsupported<WebGPU>;
    type DeltaNetTreeVerify = Unsupported<WebGPU>;
    type MatmulKernel = Unsupported<WebGPU>;
    type GatedResidualReadKernel = Unsupported<WebGPU>;
    type MoeKernel = Unsupported<WebGPU>;
    type RadixTopKSmall = Unsupported<WebGPU>;
    type UnifiedSampling = UnifiedSamplingKernels<WebGPU>;
}

impl AttentionKernel<WebGPU> for Unsupported<WebGPU> {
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
        _input: AttentionInput<impl BufferRef<WebGPU>, impl BufferRef<WebGPU>, impl BufferRef<WebGPU>>,
        _arguments: AttentionArguments<
            impl BufferRef<WebGPU>,
            impl BufferRef<WebGPU>,
            impl BufferRef<WebGPU>,
            impl BufferRef<WebGPU>,
        >,
        _command_buffer: &mut WebGPUCommandBufferEncoding,
    ) -> Result<<WebGPU as Backend>::ScratchBuffer, WebGPUError> {
        Err(WebGPUError::NotSupported)
    }
}

impl MatmulKernel<WebGPU> for Unsupported<WebGPU> {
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
        &self,
        _arguments: MatmulArguments<
            '_,
            WebGPU,
            impl BufferRef<WebGPU>,
            impl BufferRef<WebGPU>,
            impl BufferMut<WebGPU>,
            impl BufferRef<WebGPU>,
        >,
        _command_buffer: &mut WebGPUCommandBufferEncoding,
    ) -> Result<(), WebGPUError> {
        Err(WebGPUError::NotSupported)
    }
}

impl MoeKernel<WebGPU> for Unsupported<WebGPU> {
    fn new(
        _context: &WebGPUContext,
        _model_dim: u32,
        _hidden_dim: u32,
        _shared_experts: &[MoeExpertConfig],
        _routed_experts: &[MoeExpertConfig],
        _num_routed_active_experts: u32,
        _has_shared_gate: bool,
        _has_router_bias: bool,
        _routing_mode: MoeRoutingMode,
        _weight_scale: f32,
        _activation: MoeExpertActivation,
        _mass_floor: Option<f32>,
    ) -> Result<Self, WebGPUError> {
        Err(WebGPUError::NotSupported)
    }

    fn encode(
        &self,
        _input: &<WebGPU as Backend>::ScratchBuffer,
        _weights: MoeWeights<'_, WebGPU>,
        _output: &mut <WebGPU as Backend>::ScratchBuffer,
        _batch_dim: u32,
        _trie: Option<&<WebGPU as Backend>::GlobalGpuBuffer>,
        _command_buffer: &mut WebGPUCommandBufferEncoding,
    ) -> Result<(), WebGPUError> {
        unreachable!()
    }
}

impl GatedResidualReadKernel<WebGPU> for Unsupported<WebGPU> {
    fn new(
        _context: &WebGPUContext,
        _model_dim: u32,
        _stream_count: u32,
        _low_rank_dim: u32,
        _norm_epsilon: f32,
        _norm_scale_offset: f32,
        _has_write_gate: bool,
        _has_output_rht: bool,
        _weights_format: GatedResidualWeightsFormat,
    ) -> Result<Self, WebGPUError> {
        Err(WebGPUError::NotSupported)
    }

    fn encode(
        &self,
        _stream: impl BufferMut<WebGPU>,
        _pending_write: Option<GatedResidualPendingWrite<impl BufferRef<WebGPU>, impl BufferRef<WebGPU>>>,
        _batch_dim: u32,
        _weights: GatedResidualReadWeights<'_, WebGPU>,
        _output: &mut <WebGPU as Backend>::ScratchBuffer,
        _write_gates: Option<&mut <WebGPU as Backend>::ScratchBuffer>,
        _command_buffer: &mut WebGPUCommandBufferEncoding,
    ) -> Result<(), WebGPUError> {
        unreachable!()
    }
}

impl RadixTopKSmall<WebGPU> for Unsupported<WebGPU> {
    fn new(_context: &WebGPUContext) -> Result<Self, WebGPUError> {
        Err(WebGPUError::NotSupported)
    }

    fn encode(
        &self,
        _input: impl BufferRef<WebGPU>,
        _output_ids: impl BufferMut<WebGPU>,
        _output_scores: impl BufferMut<WebGPU>,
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
