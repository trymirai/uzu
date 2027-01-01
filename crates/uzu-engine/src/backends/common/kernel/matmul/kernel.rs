use std::error::Error;

use crate::{
    backends::common::{
        Backend, BufferMut, BufferRef,
        kernel::{
            ActivationQuantization,
            matmul::{
                arguments::MatmulArguments,
                routing::{ActivationFormat, MatmulShape, WeightFormat},
            },
        },
    },
    data_type::DataType,
};

pub trait MatmulKernel<B: Backend>: Sized + Send + Sync {
    type Error: Error + Send + 'static;
    type WeightsLayout: Copy + Default + PartialEq + Send + Sync;

    fn new(
        context: &B::Context,
        weights_data_type: DataType,
        input_data_type: DataType,
        output_data_type: DataType,
    ) -> Result<Self, Self::Error>;

    /// Whether `encode` has a kernel for these weights at every batch size. Loaders reject the others.
    fn supports_weights(
        &self,
        _weights: WeightFormat,
        _input_dim: u32,
    ) -> bool {
        true
    }

    fn encode(
        &self,
        arguments: MatmulArguments<'_, B, impl BufferRef<B>, impl BufferRef<B>, impl BufferMut<B>, impl BufferRef<B>>,
        command_buffer: &mut B::Encoder,
    ) -> Result<(), Self::Error>;

    fn select_activation_quantization(
        &self,
        _candidate: &MatmulShape,
        _context: &B::Context,
    ) -> Option<ActivationQuantization> {
        None
    }

    fn activation_preparation(
        &self,
        _shape: &MatmulShape,
        _weights_layout: Self::WeightsLayout,
        _context: &B::Context,
    ) -> ActivationFormat {
        ActivationFormat::Bf16
    }

    fn select_activation_format(
        &self,
        _bf16_shape: &MatmulShape,
        _weights_layout: Self::WeightsLayout,
        _prepared: ActivationFormat,
        _context: &B::Context,
    ) -> ActivationFormat {
        ActivationFormat::Bf16
    }

    fn optimize_weights_layout(
        &self,
        a8_shape: &MatmulShape,
        _weights: &mut B::GlobalGpuBuffer,
        _context: &B::Context,
    ) -> Result<(Self::WeightsLayout, bool), B::Error> {
        let signed_codes = matches!(a8_shape.b, WeightFormat::Affine(q) if q.signed_codes);
        Ok((Default::default(), signed_codes))
    }
}
