mod error;
mod kernel;
pub mod reference;
mod trellis_tail_biting;

pub use error::MatmulCpuError;
pub use kernel::MatmulCpuKernel;
