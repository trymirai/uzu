mod error;
mod kernel;
pub mod reference;
pub mod tail_biting_trellis;

pub use error::MatmulCpuError;
pub use kernel::MatmulCpuKernel;
