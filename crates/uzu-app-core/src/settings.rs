use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::Mutex,
};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    error::{AppCoreError, AppCoreResult},
    events::{AppEvent, EventBus},
    logging::AppLogger,
    paths::write_atomic,
    reasoning::ThinkingPreference,
    sampling::{ModelParams, SamplingPreferences},
    theme::{CHAT_WIDTH_MEDIUM, ThemeMode},
};

pub const MIN_AUTO_EJECT_MINUTES: u64 = 1;
pub const MAX_AUTO_EJECT_MINUTES: u64 = 240;
pub const DEFAULT_AUTO_EJECT_MINUTES: u64 = 15;
pub const ZOOM_LEVELS: [f64; 9] = [0.67, 0.75, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 1.75];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ZoomStep {
    In,
    Out,
    Reset,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AppSettings {
    #[serde(default)]
    pub theme: ThemeMode,
    #[serde(default = "default_chat_width")]
    pub chat_width: u32,
    #[serde(default = "default_zoom")]
    pub zoom: f64,
    #[serde(default)]
    pub analytics_enabled: bool,
    #[serde(default)]
    pub model_chat_naming_enabled: Option<bool>,
    #[serde(default = "default_auto_eject_enabled")]
    pub auto_eject_enabled: bool,
    #[serde(default = "default_auto_eject_minutes")]
    pub auto_eject_minutes: f64,
    #[serde(default)]
    pub global_instructions: String,
    #[serde(default)]
    pub welcome_seen: bool,
    #[serde(default)]
    pub greeting_seen: bool,
    #[serde(default = "default_greeting_last_index")]
    pub greeting_last_index: i32,
    #[serde(default)]
    pub bird_best_score: u32,
    #[serde(default)]
    pub default_model_repo_id: Option<String>,
    #[serde(default)]
    pub model_params: BTreeMap<String, ModelParams>,
    #[serde(default)]
    pub cli_thinking: ThinkingPreference,
    #[serde(default)]
    pub cli_sampling: SamplingPreferences,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

fn default_chat_width() -> u32 {
    CHAT_WIDTH_MEDIUM
}

fn default_zoom() -> f64 {
    1.0
}

fn default_auto_eject_enabled() -> bool {
    true
}

fn default_auto_eject_minutes() -> f64 {
    DEFAULT_AUTO_EJECT_MINUTES as f64
}

fn default_greeting_last_index() -> i32 {
    -1
}

impl Default for AppSettings {
    fn default() -> Self {
        Self {
            theme: ThemeMode::System,
            chat_width: default_chat_width(),
            zoom: default_zoom(),
            analytics_enabled: false,
            model_chat_naming_enabled: None,
            auto_eject_enabled: default_auto_eject_enabled(),
            auto_eject_minutes: default_auto_eject_minutes(),
            global_instructions: String::new(),
            welcome_seen: false,
            greeting_seen: false,
            greeting_last_index: default_greeting_last_index(),
            bird_best_score: 0,
            default_model_repo_id: None,
            model_params: BTreeMap::new(),
            cli_thinking: ThinkingPreference::default(),
            cli_sampling: SamplingPreferences::default(),
            extra: BTreeMap::new(),
        }
    }
}

impl AppSettings {
    pub fn clamped_auto_eject_ms(&self) -> (bool, u64) {
        let valid = self.auto_eject_minutes.is_finite() && self.auto_eject_minutes > 0.0;
        let minutes = if valid {
            self.auto_eject_minutes.round().clamp(MIN_AUTO_EJECT_MINUTES as f64, MAX_AUTO_EJECT_MINUTES as f64)
        } else {
            DEFAULT_AUTO_EJECT_MINUTES as f64
        };
        (self.auto_eject_enabled, (minutes as u64) * 60_000)
    }

    pub fn snapped_zoom(&self) -> f64 {
        if !self.zoom.is_finite() {
            return 1.0;
        }
        ZOOM_LEVELS[nearest_zoom_index(self.zoom)]
    }
}

fn nearest_zoom_index(level: f64) -> usize {
    ZOOM_LEVELS
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| (*a - level).abs().total_cmp(&(*b - level).abs()))
        .map(|(index, _)| index)
        .unwrap_or(4)
}

pub fn next_zoom_level(
    current: f64,
    step: ZoomStep,
) -> f64 {
    let idx = nearest_zoom_index(current);
    match step {
        ZoomStep::In => ZOOM_LEVELS[(idx + 1).min(ZOOM_LEVELS.len() - 1)],
        ZoomStep::Out => ZOOM_LEVELS[idx.saturating_sub(1)],
        ZoomStep::Reset => 1.0,
    }
}

#[derive(Debug)]
pub struct SettingsStore {
    path: PathBuf,
    logger: AppLogger,
    lock: Mutex<()>,
}

impl SettingsStore {
    pub fn new(
        path: PathBuf,
        logger: AppLogger,
    ) -> Self {
        Self {
            path,
            logger,
            lock: Mutex::new(()),
        }
    }

    pub fn load(&self) -> AppCoreResult<AppSettings> {
        let _guard = self.lock.lock().expect("settings lock poisoned");
        self.read_locked()
    }

    pub fn load_raw(&self) -> AppCoreResult<serde_json::Map<String, Value>> {
        let _guard = self.lock.lock().expect("settings lock poisoned");
        self.read_raw_locked()
    }

    pub fn update(
        &self,
        events: &EventBus,
        mutate: impl FnOnce(&mut AppSettings) -> AppCoreResult<()>,
    ) -> AppCoreResult<AppSettings> {
        let updated = {
            let _guard = self.lock.lock().expect("settings lock poisoned");
            let mut settings = self.read_locked()?;
            mutate(&mut settings)?;
            self.write_locked(&settings)?;
            settings
        };
        events.emit(AppEvent::SettingsUpdated);
        Ok(updated)
    }

    pub fn patch_json(
        &self,
        events: &EventBus,
        patch: serde_json::Map<String, Value>,
    ) -> AppCoreResult<AppSettings> {
        let updated = {
            let _guard = self.lock.lock().expect("settings lock poisoned");
            let mut raw = self.read_raw_locked()?;
            raw.extend(patch);
            let settings: AppSettings = serde_json::from_value(Value::Object(raw.clone()))?;
            let json = serde_json::to_vec_pretty(&Value::Object(raw))?;
            write_atomic(&self.path, &json)?;
            settings
        };
        events.emit(AppEvent::SettingsUpdated);
        Ok(updated)
    }

    pub fn set_model_params(
        &self,
        events: &EventBus,
        repo_id: &str,
        params: Option<ModelParams>,
    ) -> AppCoreResult<AppSettings> {
        self.update(events, |settings| {
            match params {
                Some(p) => {
                    settings.model_params.insert(repo_id.to_string(), p);
                },
                None => {
                    settings.model_params.remove(repo_id);
                },
            }
            Ok(())
        })
    }

    pub fn step_zoom(
        &self,
        events: &EventBus,
        step: ZoomStep,
    ) -> AppCoreResult<f64> {
        let mut next = 1.0;
        self.update(events, |settings| {
            next = next_zoom_level(settings.snapped_zoom(), step);
            settings.zoom = next;
            Ok(())
        })?;
        events.emit(AppEvent::ZoomUpdated {
            level: next,
        });
        Ok(next)
    }

    pub fn set_global_instructions_if_empty(
        &self,
        instructions: String,
    ) -> AppCoreResult<bool> {
        let _guard = self.lock.lock().expect("settings lock poisoned");
        let mut settings = self.read_locked()?;
        if !settings.global_instructions.is_empty() || instructions.is_empty() {
            return Ok(false);
        }
        settings.global_instructions = instructions;
        self.write_locked(&settings)?;
        Ok(true)
    }

    fn read_locked(&self) -> AppCoreResult<AppSettings> {
        let raw = self.read_raw_locked()?;
        match serde_json::from_value(Value::Object(raw)) {
            Ok(settings) => Ok(settings),
            Err(err) => {
                self.backup_corrupt(&self.path)?;
                Err(AppCoreError::CorruptSettings {
                    backup_path: self.path.with_extension("corrupt.json"),
                    source: err,
                })
            },
        }
    }

    fn read_raw_locked(&self) -> AppCoreResult<serde_json::Map<String, Value>> {
        let raw = match std::fs::read_to_string(&self.path) {
            Ok(raw) => raw,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(serde_json::Map::new()),
            Err(e) => return Err(e.into()),
        };
        match serde_json::from_str(&raw) {
            Ok(Value::Object(map)) => Ok(map),
            Ok(_) => {
                let err = serde_json::from_str::<serde_json::Map<String, Value>>(&raw).unwrap_err();
                self.backup_corrupt(&self.path)?;
                self.logger
                    .error("settings:corrupt", Some(serde_json::json!({ "path": self.path.display().to_string() })));
                Err(AppCoreError::CorruptSettings {
                    backup_path: self.path.with_extension("corrupt.json"),
                    source: err,
                })
            },
            Err(err) => {
                self.backup_corrupt(&self.path)?;
                self.logger
                    .error("settings:corrupt", Some(serde_json::json!({ "path": self.path.display().to_string() })));
                Err(AppCoreError::CorruptSettings {
                    backup_path: self.path.with_extension("corrupt.json"),
                    source: err,
                })
            },
        }
    }

    fn backup_corrupt(
        &self,
        path: &Path,
    ) -> AppCoreResult<()> {
        let backup = path.with_extension("corrupt.json");
        if path.exists() {
            std::fs::rename(path, backup)?;
        }
        Ok(())
    }

    fn write_locked(
        &self,
        settings: &AppSettings,
    ) -> AppCoreResult<()> {
        let bytes = serde_json::to_vec_pretty(settings)?;
        write_atomic(&self.path, &bytes)
    }
}

#[cfg(test)]
mod tests {
    use serde_json::Value;

    use crate::{events::EventBus, logging::AppLogger, paths::AppPaths, settings::SettingsStore};

    #[test]
    fn settings_preserve_unknown_keys_and_clamp_auto_eject() {
        let dir = tempfile::tempdir().unwrap();
        let paths = AppPaths::from_roots(dir.path().join("cache"), dir.path().join("data"), None);
        let logger = AppLogger::from_paths(&paths);
        let store = SettingsStore::new(paths.settings_path.clone(), logger);
        let bus = EventBus::new();

        let patched = store
            .patch_json(
                &bus,
                serde_json::json!({ "analyticsEnabled": true, "autoEjectMinutes": 0.2, "legacyFlag": 42 })
                    .as_object()
                    .unwrap()
                    .clone(),
            )
            .unwrap();
        assert!(patched.analytics_enabled);
        assert_eq!(patched.clamped_auto_eject_ms(), (true, 60_000));
        assert_eq!(patched.extra.get("legacyFlag"), Some(&Value::from(42)));

        let saved = store.load_raw().unwrap();
        assert_eq!(saved.get("legacyFlag"), Some(&Value::from(42)));
    }
}
