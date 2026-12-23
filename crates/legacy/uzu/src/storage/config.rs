use std::path::PathBuf;

use download_manager::{BearerToken, DownloadManagerType};

use super::StorageMode;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Config {
    /// The directory that holds everything the storage keeps.
    pub base_path: PathBuf,
    pub mode: StorageMode,
    pub download_manager_type: DownloadManagerType,
    pub huggingface_url: String,
    pub huggingface_api_key: Option<BearerToken>,
    pub modelscope_url: String,
}
