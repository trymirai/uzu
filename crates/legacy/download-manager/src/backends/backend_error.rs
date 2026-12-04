use crate::locks::LockError;

#[derive(Debug, thiserror::Error)]
pub enum BackendError {
    #[error("downloaded file is {actual} bytes but registry declared {expected}")]
    Size {
        expected: u64,
        actual: u64,
    },
    #[error("insufficient disk space: {available_bytes} bytes available, {required_bytes} bytes required")]
    InsufficientDiskSpace {
        available_bytes: u64,
        required_bytes: u64,
    },
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Lock(#[from] LockError),
}
