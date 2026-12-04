mod storage_view;

use std::sync::Arc;

use anyhow::Result;
use clap::ValueEnum;
pub use storage_view::StorageView;
use uzu::{
    engine::{Engine, EngineConfig},
    storage::DownloadManagerType,
};

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum DownloadManagerCliType {
    Universal,
}

impl Default for DownloadManagerCliType {
    fn default() -> Self {
        DownloadManagerType::default().into()
    }
}

impl From<DownloadManagerType> for DownloadManagerCliType {
    fn from(download_manager_type: DownloadManagerType) -> Self {
        match download_manager_type {
            DownloadManagerType::Universal => Self::Universal,
        }
    }
}

impl From<DownloadManagerCliType> for DownloadManagerType {
    fn from(download_manager_type: DownloadManagerCliType) -> Self {
        match download_manager_type {
            DownloadManagerCliType::Universal => Self::Universal,
        }
    }
}

pub async fn run(download_manager: DownloadManagerCliType) -> Result<()> {
    dotenvy::dotenv().ok();
    let config = EngineConfig::from_env().with_download_manager_type(download_manager.into());
    let engine = Arc::new(Engine::new(config).await?);
    storage_view::run_storage_tui(engine).await
}
