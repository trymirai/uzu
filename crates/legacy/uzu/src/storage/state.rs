use serde::{Deserialize, Serialize};

#[bindings::export(Enumeration)]
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DownloadPhase {
    NotDownloaded {},
    /// Another engine is using the checkout; the work goes on once it lets go.
    Waiting {},
    Downloading {},
    Downloaded {},
    /// The last attempt failed. What it fetched is kept and the next attempt continues from it.
    Error {
        message: String,
    },
}

#[bindings::export(Structure(Class))]
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DownloadState {
    /// The size of the model's files, once the list of them is known.
    pub total_bytes: Option<i64>,
    /// How much of the model is on disk, counting what an earlier version left that is still valid.
    pub downloaded_bytes: i64,
    pub phase: DownloadPhase,
}

impl Default for DownloadState {
    fn default() -> Self {
        Self {
            total_bytes: None,
            downloaded_bytes: 0,
            phase: DownloadPhase::NotDownloaded {},
        }
    }
}

#[bindings::export(Implementation)]
impl DownloadState {
    #[bindings::export(Method(Getter))]
    pub fn progress(&self) -> f32 {
        match self.total_bytes {
            Some(total_bytes) if total_bytes > 0 => self.downloaded_bytes as f32 / total_bytes as f32,
            _ => 0.0,
        }
    }

    #[bindings::export(Method(Getter))]
    pub fn is_in_progress(&self) -> bool {
        matches!(self.phase, DownloadPhase::Waiting {} | DownloadPhase::Downloading {})
    }

    #[bindings::export(Method(Getter))]
    pub fn is_downloaded(&self) -> bool {
        matches!(self.phase, DownloadPhase::Downloaded {})
    }

    /// Whether a download of the model was started and is not running: part of the model is on
    /// disk, and starting the download continues from it.
    #[bindings::export(Method(Getter))]
    pub fn is_paused(&self) -> bool {
        matches!(self.phase, DownloadPhase::NotDownloaded {}) && self.downloaded_bytes > 0
    }

    #[bindings::export(Method(Getter))]
    pub fn name(&self) -> String {
        match &self.phase {
            DownloadPhase::NotDownloaded {} if self.is_paused() => "Paused".to_string(),
            DownloadPhase::NotDownloaded {} => "Not Downloaded".to_string(),
            DownloadPhase::Waiting {} => "Waiting".to_string(),
            DownloadPhase::Downloading {} => "Downloading".to_string(),
            DownloadPhase::Downloaded {} => "Downloaded".to_string(),
            DownloadPhase::Error {
                ..
            } => "Error".to_string(),
        }
    }
}
