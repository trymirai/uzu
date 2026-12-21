use std::sync::Arc;

use shoji::types::model::Model;

use crate::{
    engine::{DownloaderStream, EngineError},
    storage::{DownloadState, Storage},
};

/// Controls the copy of one downloadable model on this device.
#[mirai_bindings::export(Class)]
#[derive(Clone)]
pub struct Downloader {
    model: Model,
    storage: Arc<Storage>,
}

impl Downloader {
    pub(crate) fn new(
        model: Model,
        storage: Arc<Storage>,
    ) -> Self {
        Self {
            model,
            storage,
        }
    }
}

#[mirai_bindings::export(Implementation)]
impl Downloader {
    #[mirai_bindings::export(Method(Getter))]
    pub async fn state(&self) -> Result<DownloadState, EngineError> {
        Ok(self.storage.state(&self.model).await?)
    }

    /// Starts the download, or continues it from where it stopped, and returns while it runs.
    #[mirai_bindings::export(Method)]
    pub async fn start(&self) -> Result<(), EngineError> {
        Ok(self.storage.start(&self.model).await?)
    }

    /// Downloads the model and returns once it is ready to use.
    #[mirai_bindings::export(Method)]
    pub async fn download(&self) -> Result<(), EngineError> {
        Ok(self.storage.download(&self.model).await?)
    }

    /// Stops the download or deletion in progress. Downloaded data is kept.
    #[mirai_bindings::export(Method)]
    pub async fn stop(&self) -> Result<(), EngineError> {
        Ok(self.storage.stop(&self.model).await?)
    }

    /// Removes the model from this device, waiting for sessions and other engines using it to let go.
    #[mirai_bindings::export(Method)]
    pub async fn delete(&self) -> Result<(), EngineError> {
        Ok(self.storage.delete(&self.model).await?)
    }

    /// Reads the model's files and compares them with the hashes they were listed with, which
    /// nothing does otherwise. Files that do not match are removed and their paths returned:
    /// the model is then no longer downloaded, and a download fetches those files again.
    #[mirai_bindings::export(Method)]
    pub async fn verify(&self) -> Result<Vec<String>, EngineError> {
        Ok(self.storage.verify(&self.model).await?)
    }

    /// The states the model goes through until the work in progress on it ends.
    #[mirai_bindings::export(Method)]
    pub async fn progress(&self) -> Result<DownloaderStream, EngineError> {
        Ok(DownloaderStream::new(self.storage.watch(&self.model).await?))
    }
}
