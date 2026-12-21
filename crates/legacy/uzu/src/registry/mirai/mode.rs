use serde::{Deserialize, Serialize};

/// Where the catalog of the Mirai registry came from.
#[mirai_bindings::export(Enumeration)]
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RegistryMode {
    /// The registry server sent it.
    Online {},
    /// It is the copy an earlier run saved.
    Offline {
        reason: OfflineReason,
    },
}

/// Why the catalog did not come from the registry server.
#[mirai_bindings::export(Enumeration)]
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum OfflineReason {
    /// The server could not be reached, as happens without a network connection.
    Unreachable {
        message: String,
    },
    /// The server was reached and did not provide a usable catalog. This is not expected to happen.
    Failed {
        message: String,
    },
}

impl RegistryMode {
    pub fn is_offline(&self) -> bool {
        matches!(self, Self::Offline { .. })
    }
}
