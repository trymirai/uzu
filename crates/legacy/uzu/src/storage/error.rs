use shoji::types::model::ModelIdentifier;

#[mirai_bindings::export(Error)]
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum StorageError {
    #[error("Managed model storage is disabled")]
    Disabled {},
    #[error("Model is not downloadable: {identifier}")]
    UnsupportedModel {
        identifier: ModelIdentifier,
    },
    #[error("Model is not downloaded: {identifier}")]
    NotDownloaded {
        identifier: ModelIdentifier,
    },
    #[error("Unable to list the files of {identifier}: {message}")]
    UnableToListFiles {
        identifier: ModelIdentifier,
        message: String,
    },
    #[error("Download failed: {message}")]
    DownloadFailed {
        message: String,
    },
    #[error("Storage error: {message}")]
    Io {
        message: String,
    },
    #[error("Stopped before finishing")]
    Stopped {},
    #[error("The cache at {path} is in format {found}; this version of uzu works with format {supported}")]
    UnsupportedFormat {
        path: String,
        found: String,
        supported: u32,
    },
    #[error("Content-addressed storage needs hard links, which this platform does not have")]
    UnsupportedMode {},
}

impl From<std::io::Error> for StorageError {
    fn from(error: std::io::Error) -> Self {
        Self::Io {
            message: error.to_string(),
        }
    }
}

impl From<download_manager::DownloadError> for StorageError {
    fn from(error: download_manager::DownloadError) -> Self {
        Self::DownloadFailed {
            message: error.to_string(),
        }
    }
}
