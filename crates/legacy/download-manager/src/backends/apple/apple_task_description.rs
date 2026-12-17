use objc2_foundation::NSURLSessionDownloadTask;
use serde::{Deserialize, Serialize};

use crate::{DownloadId, backends::apple::boot_session, file_download::DownloadConfig};

#[derive(Serialize, Deserialize, Debug)]
pub struct AppleTaskDescription {
    #[serde(default)]
    pub download_id: DownloadId,
    pub source_url: String,
    /// The run of the operating system the task was started in.
    #[serde(default)]
    pub boot_session: Option<String>,
}

impl From<&DownloadConfig> for AppleTaskDescription {
    fn from(config: &DownloadConfig) -> Self {
        Self {
            download_id: config.download_id,
            source_url: config.source_url.clone(),
            boot_session: boot_session().map(str::to_string),
        }
    }
}

impl AppleTaskDescription {
    pub fn of(task: &NSURLSessionDownloadTask) -> Option<Self> {
        serde_json::from_str(&task.taskDescription()?.to_string()).ok()
    }
}
