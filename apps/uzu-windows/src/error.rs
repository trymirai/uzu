#[cfg(windows)]
use windows_core::Error as WinError;

#[derive(Debug, thiserror::Error)]
pub enum WindowsAppError {
    #[error(transparent)]
    Core(#[from] uzu_app_core::AppCoreError),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[cfg(windows)]
    #[error(transparent)]
    Win32(#[from] WinError),
}

pub type WindowsAppResult<T> = Result<T, WindowsAppError>;
