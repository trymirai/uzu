use std::env;

use serde::{Deserialize, Serialize};

use crate::storage::{DownloadManagerType, StorageMode};

pub const KEY_MIRAI_API_KEY: &str = "MIRAI_API_KEY";
pub const KEY_LOCAL_PATH: &str = "LOCAL_PATH";
pub const KEY_HF_TOKEN: &str = "HF_TOKEN";
pub const KEY_OPENAI_API_KEY: &str = "OPENAI_API_KEY";
pub const KEY_ANTHROPIC_API_KEY: &str = "ANTHROPIC_API_KEY";
pub const KEY_GEMINI_API_KEY: &str = "GEMINI_API_KEY";
pub const KEY_XAI_API_KEY: &str = "XAI_API_KEY";
pub const KEY_BASETEN_API_KEY: &str = "BASETEN_API_KEY";
pub const KEY_OPENROUTER_API_KEY: &str = "OPENROUTER_API_KEY";

#[mirai_bindings::export(Structure(Class))]
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct EngineConfig {
    /// Directory for managed downloads and the saved catalog. None disables managed storage and automatic catalog discovery.
    #[serde(default = "default_base_path")]
    pub base_path: Option<String>,
    #[serde(default = "enabled")]
    pub use_mirai_registry: bool,
    #[serde(default = "enabled")]
    pub measure_energy: bool,
    pub mirai_api_key: Option<String>,
    pub local_path: Option<String>,
    pub huggingface_api_key: Option<String>,
    pub openai_api_key: Option<String>,
    pub anthropic_api_key: Option<String>,
    pub gemini_api_key: Option<String>,
    pub xai_api_key: Option<String>,
    pub baseten_api_key: Option<String>,
    pub openrouter_api_key: Option<String>,
    pub allow_ollama_usage: bool,
    pub allow_lmstudio_usage: bool,
    #[serde(default)]
    pub download_manager_type: DownloadManagerType,
    /// How managed downloads are kept under the base path.
    #[serde(default)]
    pub storage_mode: StorageMode,
}

fn enabled() -> bool {
    true
}

fn default_base_path() -> Option<String> {
    crate::storage::default_base_path().map(|path| path.to_string_lossy().into_owned())
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            base_path: default_base_path(),
            use_mirai_registry: true,
            measure_energy: true,
            mirai_api_key: None,
            local_path: None,
            huggingface_api_key: None,
            openai_api_key: None,
            anthropic_api_key: None,
            gemini_api_key: None,
            xai_api_key: None,
            baseten_api_key: None,
            openrouter_api_key: None,
            allow_ollama_usage: false,
            allow_lmstudio_usage: false,
            download_manager_type: DownloadManagerType::default(),
            storage_mode: StorageMode::default(),
        }
    }
}

#[mirai_bindings::export(Implementation)]
impl EngineConfig {
    #[mirai_bindings::export(Method(Factory))]
    pub fn create() -> Self {
        Self::default()
    }

    #[mirai_bindings::export(Method(Factory))]
    pub fn from_env() -> Self {
        Self {
            mirai_api_key: env::var(KEY_MIRAI_API_KEY).ok(),
            local_path: env::var(KEY_LOCAL_PATH).ok(),
            huggingface_api_key: env::var(KEY_HF_TOKEN).ok(),
            openai_api_key: env::var(KEY_OPENAI_API_KEY).ok(),
            anthropic_api_key: env::var(KEY_ANTHROPIC_API_KEY).ok(),
            gemini_api_key: env::var(KEY_GEMINI_API_KEY).ok(),
            xai_api_key: env::var(KEY_XAI_API_KEY).ok(),
            baseten_api_key: env::var(KEY_BASETEN_API_KEY).ok(),
            openrouter_api_key: env::var(KEY_OPENROUTER_API_KEY).ok(),
            ..Self::default()
        }
    }
}

#[mirai_bindings::export(Implementation)]
impl EngineConfig {
    #[mirai_bindings::export(Method)]
    pub fn with_base_path(
        &self,
        base_path: Option<String>,
    ) -> Self {
        Self {
            base_path,
            ..self.clone()
        }
    }

    #[mirai_bindings::export(Method)]
    pub fn with_use_mirai_registry(
        &self,
        use_mirai_registry: bool,
    ) -> Self {
        Self {
            use_mirai_registry,
            ..self.clone()
        }
    }

    #[mirai_bindings::export(Method)]
    pub fn with_measure_energy(
        &self,
        measure_energy: bool,
    ) -> Self {
        Self {
            measure_energy,
            ..self.clone()
        }
    }

    #[mirai_bindings::export(Method)]
    pub fn with_mirai_api_key(
        &self,
        mirai_api_key: String,
    ) -> Self {
        Self {
            mirai_api_key: Some(mirai_api_key),
            ..self.clone()
        }
    }

    #[mirai_bindings::export(Method)]
    pub fn with_local_path(
        &self,
        local_path: String,
    ) -> Self {
        Self {
            local_path: Some(local_path),
            ..self.clone()
        }
    }

    #[mirai_bindings::export(Method)]
    pub fn with_huggingface_api_key(
        &self,
        huggingface_api_key: String,
    ) -> Self {
        Self {
            huggingface_api_key: Some(huggingface_api_key),
            ..self.clone()
        }
    }

    #[mirai_bindings::export(Method)]
    pub fn with_openai_api_key(
        &self,
        openai_api_key: String,
    ) -> Self {
        Self {
            openai_api_key: Some(openai_api_key),
            ..self.clone()
        }
    }

    #[mirai_bindings::export(Method)]
    pub fn with_anthropic_api_key(
        &self,
        anthropic_api_key: String,
    ) -> Self {
        Self {
            anthropic_api_key: Some(anthropic_api_key),
            ..self.clone()
        }
    }

    #[mirai_bindings::export(Method)]
    pub fn with_gemini_api_key(
        &self,
        gemini_api_key: String,
    ) -> Self {
        Self {
            gemini_api_key: Some(gemini_api_key),
            ..self.clone()
        }
    }

    #[mirai_bindings::export(Method)]
    pub fn with_xai_api_key(
        &self,
        xai_api_key: String,
    ) -> Self {
        Self {
            xai_api_key: Some(xai_api_key),
            ..self.clone()
        }
    }

    #[mirai_bindings::export(Method)]
    pub fn with_baseten_api_key(
        &self,
        baseten_api_key: String,
    ) -> Self {
        Self {
            baseten_api_key: Some(baseten_api_key),
            ..self.clone()
        }
    }

    #[mirai_bindings::export(Method)]
    pub fn with_openrouter_api_key(
        &self,
        openrouter_api_key: String,
    ) -> Self {
        Self {
            openrouter_api_key: Some(openrouter_api_key),
            ..self.clone()
        }
    }

    #[mirai_bindings::export(Method)]
    pub fn with_allow_ollama_usage(
        &self,
        allow_ollama_usage: bool,
    ) -> Self {
        Self {
            allow_ollama_usage,
            ..self.clone()
        }
    }

    #[mirai_bindings::export(Method)]
    pub fn with_allow_lmstudio_usage(
        &self,
        allow_lmstudio_usage: bool,
    ) -> Self {
        Self {
            allow_lmstudio_usage,
            ..self.clone()
        }
    }

    #[mirai_bindings::export(Method)]
    pub fn with_download_manager_type(
        &self,
        download_manager_type: DownloadManagerType,
    ) -> Self {
        Self {
            download_manager_type,
            ..self.clone()
        }
    }

    #[mirai_bindings::export(Method)]
    pub fn with_storage_mode(
        &self,
        storage_mode: StorageMode,
    ) -> Self {
        Self {
            storage_mode,
            ..self.clone()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn environment_is_only_imported_explicitly() {
        let defaults = EngineConfig::default();
        let imported = EngineConfig::from_env();
        for (key, default, value) in [
            (KEY_MIRAI_API_KEY, defaults.mirai_api_key, imported.mirai_api_key),
            (KEY_LOCAL_PATH, defaults.local_path, imported.local_path),
            (KEY_HF_TOKEN, defaults.huggingface_api_key, imported.huggingface_api_key),
            (KEY_OPENAI_API_KEY, defaults.openai_api_key, imported.openai_api_key),
            (KEY_ANTHROPIC_API_KEY, defaults.anthropic_api_key, imported.anthropic_api_key),
            (KEY_GEMINI_API_KEY, defaults.gemini_api_key, imported.gemini_api_key),
            (KEY_XAI_API_KEY, defaults.xai_api_key, imported.xai_api_key),
            (KEY_BASETEN_API_KEY, defaults.baseten_api_key, imported.baseten_api_key),
            (KEY_OPENROUTER_API_KEY, defaults.openrouter_api_key, imported.openrouter_api_key),
        ] {
            assert!(default.is_none(), "{key}");
            assert!(value == env::var(key).ok(), "{key}");
        }
    }
}
