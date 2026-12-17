use metal::{
    MTLComputePipelineDescriptor, MTLComputePipelineState, MTLDeviceExt, MTLForwardProgressUsage,
    MTLFunctionConstantValues, MTLLibrary, MTLLibraryExt, MTLPipelineOption,
};
use objc2::{rc::Retained, runtime::ProtocolObject};

use crate::backends::metal::{error::MetalError, metal_extensions::DeviceExt};

/// Extensions for Library to create compute pipeline states
pub trait LibraryPipelineExtensions {
    /// Creates a compute pipeline state for a named function in the library.
    /// Optionally accepts function constants and persistent-kernel pipeline flags.
    fn compute_pipeline_state(
        &self,
        function_name: &str,
        constants: Option<&MTLFunctionConstantValues>,
        label: Option<&str>,
        persistent: bool,
    ) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, MetalError>;
}

impl LibraryPipelineExtensions for ProtocolObject<dyn MTLLibrary> {
    fn compute_pipeline_state(
        &self,
        function_name: &str,
        constants: Option<&MTLFunctionConstantValues>,
        label: Option<&str>,
        persistent: bool,
    ) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, MetalError> {
        let device = self.device();

        let function = match constants {
            Some(const_values) => self
                .new_function_with_constant_values(function_name, const_values)
                .map_err(|error| MetalError::CannotCreateFunction(format!("{function_name}: {error}")))?,
            None => self
                .new_function(function_name)
                .ok_or_else(|| MetalError::CannotCreateFunction(function_name.to_owned()))?,
        };

        let descriptor = MTLComputePipelineDescriptor::new();
        descriptor.set_compute_function(Some(&function));
        descriptor.set_label(label);
        if persistent && device.supports_simdgroup_parallel_forward_progress() {
            descriptor.set_forward_progress_usage(MTLForwardProgressUsage::SIMD_GROUP_PARALLEL);
            descriptor.set_optimize_for_persistent_kernel(true);
        }

        device
            .new_compute_pipeline_state_with_descriptor_options(&descriptor, MTLPipelineOption::NONE)
            .map(|(pipeline, _)| pipeline)
            .map_err(|nserror| MetalError::CannotCreatePipelineState {
                function_name: function_name.to_owned(),
                error: nserror.to_string(),
            })
    }
}
