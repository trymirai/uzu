use serde::{Deserialize, Serialize};

#[mirai_bindings::export(Enumeration)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DownloadManagerType {
    /// URLSession. In an app it keeps downloading while the app is not running. It can only be
    /// continued from where it was paused: a download that ends any other way, as when the
    /// process exits, starts over. Downloads that carry a bearer token start over after a pause
    /// as well, see `AppleActiveTask::pause`.
    #[cfg(target_vendor = "apple")]
    Native,
    /// Downloads in this process, into a partial file that it flushes every few seconds and
    /// that the next download continues from, however this one ended.
    Universal,
}

impl Default for DownloadManagerType {
    /// URLSession where it can run in the background, which takes an app bundle. Anywhere else
    /// it has nothing to offer for what it loses when the process exits.
    fn default() -> Self {
        #[cfg(target_vendor = "apple")]
        if !crate::backends::AppleBackend::background_bundle_identifier().is_empty() {
            return Self::Native;
        }
        Self::Universal
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn process_without_an_app_bundle_downloads_in_process() {
        assert_eq!(DownloadManagerType::default(), DownloadManagerType::Universal);
    }
}
