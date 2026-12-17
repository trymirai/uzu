use serde::{Deserialize, Serialize};

/// How downloaded models are kept on disk.
#[mirai_bindings::export(Enumeration)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StorageMode {
    /// One checkout per repository under `models/`, brought from commit to commit in place.
    /// Engines that want different commits of a repository take turns at its checkout, and
    /// each takes the other's model away.
    InPlace,
    /// A checkout per commit under `store/`, made of links to content that the checkouts share.
    /// Engines that want different commits each keep theirs, and a file the commits have in
    /// common is on disk once. Needs a file system with hard links.
    ContentAddressed,
}

impl Default for StorageMode {
    /// In place where the cache belongs to one app, which only ever runs one version of the
    /// engine: there is nobody to share with, and not every such platform can link files.
    fn default() -> Self {
        if cfg!(any(
            target_family = "wasm",
            target_os = "android",
            all(target_vendor = "apple", not(target_os = "macos"))
        )) {
            Self::InPlace
        } else {
            Self::ContentAddressed
        }
    }
}
