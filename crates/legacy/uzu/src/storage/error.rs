use shoji::types::model::ModelIdentifier;

#[bindings::export(Error)]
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
