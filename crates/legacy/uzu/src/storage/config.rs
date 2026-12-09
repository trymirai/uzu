use std::path::PathBuf;

use download_manager::{BearerToken, DownloadManagerType};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Config {
    /// The directory that holds `models/`.
    pub base_path: PathBuf,
    pub download_manager_type: DownloadManagerType,
    pub huggingface_url: String,
    pub huggingface_api_key: Option<BearerToken>,
}
