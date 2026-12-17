pub(super) mod allocator;
mod backend;
mod buffer;
pub mod capture_matcher;
mod command_buffer;
mod context;
mod device_capabilities;
pub mod gpu_types;
pub mod kernel;
mod timestamp_span;

pub use backend::Backend;
#[cfg(backend = "vulkan")]
pub use buffer::reference::Subbuffer;
pub use buffer::{
    Buffer, CpuBuffer, GpuBuffer,
    global::{GlobalBufferCpuGpu, GlobalGpuBuffer},
    reference::{BufferMut, BufferRef},
    sparse::SparseBuffer,
};
pub use command_buffer::{
    CommandBuffer, CommandBufferCompleted, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending,
    Encoder, Pending,
};
pub use context::Context;
pub use device_capabilities::DeviceCapabilities;
pub use kernel::Kernels;
pub use timestamp_span::{TimestampSource, TimestampSpan};

/// When nesting structs that hold, say, buffers, the most natural thing to end up with is something like
///
/// ```rust
/// struct Wrapper<B: Backend, W> {
///    base_weights: W,
///    extra_data: B::GlobalGpuBuffer,
/// };
///
/// type UseOfWrapper = Wrapper<B, BaseWeights<B>>;
/// ```
///
/// Notice the repetition? And that it wouldn't make sense to use different backends for each.
/// If you want to make callsites nicer (at the cost of a wordier definition site) you can use
/// [`HasBackend`] to instead write:
///
/// ```rust
/// use HasBackendExt;
///
/// struct Wrapper<W: HasBackend> {
///    base_weights: W,
///    extra_data: W::GlobalGpuBuffer,
/// };
///
/// type UseOfWrapper = Wrapper<BaseWeights<B>>;
/// ```
///
/// (it is [`HasBackendExt`] that aliases `W::GlobalGpuBuffer` to the fully-qualified
/// `<W::Backend as Backend>::GlobalGpuBuffer`).
// TODO: We should add a simple derive macro for this.
pub trait HasBackend: HasBackendExt {
    type Backend: Backend;
}

impl<B: Backend> HasBackend for B {
    type Backend = B;
}

/// Extension trait that adds aliases for `<T::Backend as Backend>::*` to [`HasBackend`].
pub trait HasBackendExt {
    type GlobalGpuBuffer;
}

impl<T: HasBackend> HasBackendExt for T {
    type GlobalGpuBuffer = <T::Backend as Backend>::GlobalGpuBuffer;
}
