#[cfg(any(backend = "webgpu", backend = "cpu"))]
use crate::backends::common::kernel::Unsupported;
use crate::{
    backends::common::{Backend, CommandBuffer},
    encodable_block::mixer::delta_net::tree_verify::{TreeVerifyEncodeArguments, TreeVerifyNewArguments},
};

pub const GDN_MAX_TREE_SIZE: u32 = 16;

pub trait DeltaNetTreeVerify<B: Backend>: Sized + Send + Sync {
    fn is_supported(context: &B::Context) -> bool;

    /// Whether `encode` writes the quantized out projection input given through its arguments.
    fn writes_out_input() -> bool;

    fn new(
        context: &B::Context,
        arguments: &TreeVerifyNewArguments,
    ) -> Result<Self, B::Error>;

    /// The caller must supply a tree size in `1..=GDN_MAX_TREE_SIZE`.
    fn encode(
        &self,
        arguments: TreeVerifyEncodeArguments<'_, B>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer<B>>::Encoding,
    ) -> Result<B::ScratchBuffer, B::Error>;
}

#[cfg(any(backend = "webgpu", backend = "cpu"))]
impl<B: Backend> DeltaNetTreeVerify<B> for Unsupported<B> {
    fn is_supported(_context: &B::Context) -> bool {
        false
    }

    fn writes_out_input() -> bool {
        false
    }

    fn new(
        _context: &B::Context,
        _arguments: &TreeVerifyNewArguments,
    ) -> Result<Self, B::Error> {
        unreachable!("unsupported DeltaNet tree verifier should not be constructed")
    }

    fn encode(
        &self,
        _arguments: TreeVerifyEncodeArguments<'_, B>,
        _command_buffer: &mut <B::CommandBuffer as CommandBuffer<B>>::Encoding,
    ) -> Result<B::ScratchBuffer, B::Error> {
        unreachable!("unsupported DeltaNet tree verifier cannot encode")
    }
}
