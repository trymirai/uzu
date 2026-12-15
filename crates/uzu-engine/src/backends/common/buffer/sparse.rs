use crate::backends::common::{Backend, GpuBuffer};

pub trait SparseBuffer<B: Backend>: GpuBuffer<B> {
    fn map(
        &mut self,
        until: usize,
    ) -> Result<(), B::Error>;
}
