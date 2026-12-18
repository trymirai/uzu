use crate::backends::common::HasBackend;

pub mod gated;

pub struct Stream<B: HasBackend> {
    data: B::ScratchBuffer,
    pub(in crate::nn) len: u32,
    pub(in crate::nn) model_dim: u32,
}
