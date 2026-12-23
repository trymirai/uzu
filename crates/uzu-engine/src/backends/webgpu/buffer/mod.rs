use std::range::Range;

use crate::backends::{
    common::{Backend, GpuBuffer},
    webgpu::WebGPU,
};

pub mod dense;

pub fn binding_parts(
    buffer: &(impl GpuBuffer<WebGPU> + ?Sized),
    range: Range<usize>,
) -> (&wgpu::Buffer, usize, usize) {
    let buffer = buffer.as_any();
    let (buffer, offset) = if let Some(buffer) = buffer.downcast_ref::<<WebGPU as Backend>::GlobalGpuBuffer>() {
        (buffer.wgpu_buffer(), 0)
    } else if let Some(buffer) = buffer.downcast_ref::<<WebGPU as Backend>::ConstantBuffer>() {
        (buffer.page().wgpu_buffer(), buffer.range().start)
    } else if let Some(buffer) = buffer.downcast_ref::<<WebGPU as Backend>::ScratchBuffer>() {
        (buffer.page().wgpu_buffer(), buffer.range().start)
    } else {
        unreachable!()
    };
    (buffer, offset + range.start, range.iter().len())
}
