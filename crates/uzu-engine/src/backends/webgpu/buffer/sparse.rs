use std::convert::Infallible;

use crate::backends::{
    common::{Buffer, GpuBuffer, SparseBuffer},
    webgpu::{WebGPU, error::WebGPUError},
};

#[derive(Debug)]
pub struct WebGPUSparseBuffer(Infallible);

impl Buffer<WebGPU> for WebGPUSparseBuffer {
    fn size(&self) -> usize {
        match self.0 {}
    }
}

impl GpuBuffer<WebGPU> for WebGPUSparseBuffer {}

impl SparseBuffer<WebGPU> for WebGPUSparseBuffer {
    fn map(
        &mut self,
        _until: usize,
    ) -> Result<(), WebGPUError> {
        match self.0 {}
    }
}
