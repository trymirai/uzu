use crate::backends::common::{Backend, Buffer, GpuBuffer};

pub trait SparseBuffer<B: Backend>: GpuBuffer<B> {
    fn map(
        &mut self,
        until: usize,
    ) -> Result<(), B::Error>;
}

impl<B: Backend<SparseBuffer = !>> Buffer<B> for ! {
    fn size(&self) -> usize {
        *self
    }
}

impl<B: Backend<SparseBuffer = !>> GpuBuffer<B> for ! {}

impl<B: Backend<SparseBuffer = !>> SparseBuffer<B> for ! {
    fn map(
        &mut self,
        _until: usize,
    ) -> Result<(), B::Error> {
        *self
    }
}
