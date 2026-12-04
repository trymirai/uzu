use std::{fs, path::PathBuf};

use serde::{Deserialize, Serialize};
use shoji::types::basic::{SamplingMethod, SamplingPolicy};
use uzu_app_core::{
    AppLogger, AppPathOverrides, AppPaths, EventBus, SamplingPreferences, SettingsStore, ThinkingPreference,
};

use crate::interactive::components::Theme;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningDisplayMode {
    #[default]
    Collapsed,
    Expanded,
    Last,
    Off,
}

impl ReasoningDisplayMode {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "collapsed" | "collapse" => Some(Self::Collapsed),
            "expanded" | "expand" => Some(Self::Expanded),
            "last" => Some(Self::Last),
            "off" | "none" | "hide" => Some(Self::Off),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Collapsed => "collapsed",
            Self::Expanded => "expanded",
            Self::Last => "last",
            Self::Off => "off",
        }
    }

    pub fn toggled(self) -> Self {
        match self {
            Self::Collapsed | Self::Off => Self::Expanded,
            Self::Expanded | Self::Last => Self::Collapsed,
        }
    }
}

#[derive(Clone, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct Preferences {
    pub theme: Theme,
    pub thinking: ThinkingPreference,
    pub sampling: SamplingPreferences,
    pub selected_model_id: Option<String>,
    pub reasoning_display: ReasoningDisplayMode,
}

impl Preferences {
    pub fn load() -> Result<Self, Box<dyn std::error::Error>> {
        let paths = AppPaths::resolve(AppPathOverrides::default())?;
        let store = SettingsStore::new(paths.settings_path.clone(), AppLogger::from_paths(&paths));
        if !paths.settings_path.exists()
            && let Some(legacy_path) = Self::legacy_toml_path()
            && legacy_path.is_file()
        {
            let raw = fs::read_to_string(&legacy_path)?;
            let legacy: Self = toml::from_str(&raw)?;
            paths.ensure_directories()?;
            let events = EventBus::new();
            Self::write_into_store(&store, &events, &legacy)?;
            return Ok(legacy);
        }

        let settings = store.load()?;
        let theme = settings
            .extra
            .get("cliTheme")
            .and_then(|value| value.as_str())
            .and_then(Theme::from_name)
            .unwrap_or_default();
        let reasoning_display = settings
            .extra
            .get("cliReasoningDisplay")
            .and_then(|value| value.as_str())
            .and_then(ReasoningDisplayMode::parse)
            .unwrap_or_default();
        Ok(Self {
            theme,
            thinking: settings.cli_thinking,
            sampling: settings.cli_sampling,
            selected_model_id: settings.default_model_repo_id,
            reasoning_display,
        })
    }

    pub fn store(&self) -> Result<(), Box<dyn std::error::Error>> {
        let paths = AppPaths::resolve(AppPathOverrides::default())?;
        paths.ensure_directories()?;
        let logger = AppLogger::from_paths(&paths);
        let store = SettingsStore::new(paths.settings_path, logger);
        let events = EventBus::new();
        Self::write_into_store(&store, &events, self)
    }

    fn write_into_store(
        store: &SettingsStore,
        events: &EventBus,
        prefs: &Self,
    ) -> Result<(), Box<dyn std::error::Error>> {
        store.update(events, |settings| {
            settings.cli_thinking = prefs.thinking;
            settings.cli_sampling = prefs.sampling;
            settings.default_model_repo_id = prefs.selected_model_id.clone();
            settings.extra.insert("cliTheme".to_string(), serde_json::Value::String(prefs.theme.name.clone()));
            settings.extra.insert(
                "cliReasoningDisplay".to_string(),
                serde_json::Value::String(prefs.reasoning_display.as_str().to_string()),
            );
            Ok(())
        })?;
        Ok(())
    }

    fn legacy_toml_path() -> Option<PathBuf> {
        dirs::config_dir().map(|dir| dir.join("com.trymirai.cli").join("config.toml"))
    }
}

pub fn sampling_policy_with_temperature(
    sampling: &SamplingPreferences,
    temperature_override: Option<f64>,
) -> SamplingPolicy {
    let Some(temp) = temperature_override else {
        return sampling.policy();
    };
    if temp <= 0.0 {
        return SamplingPolicy::Custom {
            method: SamplingMethod::Greedy {},
        };
    }
    SamplingPolicy::Custom {
        method: SamplingMethod::Stochastic {
            temperature: Some(temp),
            top_k: sampling.top_k_enabled.then_some(sampling.top_k),
            top_p: sampling.top_p_enabled.then_some(sampling.top_p),
            min_p: sampling.min_p_enabled.then_some(sampling.min_p),
            repetition_penalty: sampling.repetition_penalty_enabled.then_some(sampling.repetition_penalty),
            suffix_repetition_length: sampling
                .suffix_repetition_length_enabled()
                .then_some(sampling.suffix_repetition_length),
        },
    }
}
