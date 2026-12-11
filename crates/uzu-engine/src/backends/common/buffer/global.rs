use crate::backends::common::{Backend, CpuBuffer, GpuBuffer};

pub trait GlobalGpuBuffer<B: Backend>: GpuBuffer<B> {}

pub trait GlobalBufferCpuGpu<B: Backend>: CpuBuffer<B> {
    fn handoff(self) -> Result<B::GlobalGpuBuffer, B::Error>;
}
