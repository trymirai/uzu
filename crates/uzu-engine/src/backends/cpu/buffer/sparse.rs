use std::convert::Infallible;

use crate::backends::{
    common::{Backend, Buffer, GpuBuffer, SparseBuffer},
    cpu::Cpu,
};

#[derive(Debug)]
pub struct CpuSparseBuffer {
    never: Infallible,
}

impl Buffer<Cpu> for CpuSparseBuffer {
    fn size(&self) -> usize {
        match self.never {}
    }
}

impl GpuBuffer<Cpu> for CpuSparseBuffer {}

impl SparseBuffer<Cpu> for CpuSparseBuffer {
    fn map(
        &mut self,
        _until: usize,
    ) -> Result<(), <Cpu as Backend>::Error> {
        match self.never {}
    }
}
