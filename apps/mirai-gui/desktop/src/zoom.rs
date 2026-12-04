//! Interface zoom: scales window content across the canonical core stops and
//! persists under settings ("zoom").

use std::sync::Mutex;

use tauri::{AppHandle, Emitter, Manager};
pub use uzu_app_core::ZoomStep as Step;

const SETTINGS_KEY: &str = "zoom";

#[derive(Default)]
pub struct ZoomState(Mutex<Option<f64>>);

/// The stop nearest to a level, so a hand-edited or old value still steps cleanly.
fn snap_level(level: f64) -> f64 {
    uzu_app_core::ZOOM_LEVELS
        .iter()
        .copied()
        .min_by(|a, b| (*a - level).abs().total_cmp(&(*b - level).abs()))
        .unwrap_or(1.0)
}

fn next_level(
    current: f64,
    step: Step,
) -> f64 {
    uzu_app_core::next_zoom_level(current, step)
}

/// The level the window is at now: 1.0 until something was zoomed or restored.
pub fn current(app: &AppHandle) -> f64 {
    app.state::<ZoomState>().0.lock().expect("zoom lock poisoned").unwrap_or(1.0)
}

fn apply(
    app: &AppHandle,
    level: f64,
) {
    let Some(window) = app.get_webview_window("main") else {
        return;
    };
    if let Err(error) = window.set_zoom(level) {
        crate::logger::warn("zoom:apply", Some(serde_json::json!({ "error": error.to_string() })));
    }
}

/// Opens at the saved level, if one was saved.
pub fn restore(app: &AppHandle) {
    let saved = match crate::storage::settings_load() {
        Ok(serde_json::Value::Object(settings)) => settings.get(SETTINGS_KEY).and_then(serde_json::Value::as_f64),
        _ => None,
    };
    let Some(level) = saved.filter(|level| level.is_finite()).map(snap_level) else {
        return;
    };
    *app.state::<ZoomState>().0.lock().expect("zoom lock poisoned") = Some(level);
    if level != 1.0 {
        apply(app, level);
    }
}

pub fn step(
    app: &AppHandle,
    step: Step,
) -> f64 {
    let state = app.state::<ZoomState>();
    let mut current = state.0.lock().expect("zoom lock poisoned");
    let level = next_level(current.unwrap_or(1.0), step);
    *current = Some(level);
    drop(current);

    apply(app, level);
    let mut patch = serde_json::Map::new();
    patch.insert(SETTINGS_KEY.to_string(), level.into());
    if let Err(error) = crate::storage::settings_merge(patch) {
        crate::logger::warn("zoom:save", Some(serde_json::json!({ "error": error.to_string() })));
    }
    let _ = app.emit("app:zoom", level);
    level
}

#[tauri::command]
pub fn zoom_get(app: AppHandle) -> f64 {
    current(&app)
}

/// The interface's own − / + / Reset buttons, the same as the View menu.
#[tauri::command]
pub fn zoom_step(
    app: AppHandle,
    step: Step,
) -> f64 {
    self::step(&app, step)
}

#[cfg(test)]
mod tests {
    use crate::zoom::{Step, next_level};

    #[test]
    fn steps_through_the_stops_and_stops_at_the_ends() {
        assert_eq!(next_level(1.0, Step::In), 1.1);
        assert_eq!(next_level(1.0, Step::Out), 0.9);
        assert_eq!(next_level(1.75, Step::In), 1.75);
        assert_eq!(next_level(0.67, Step::Out), 0.67);
        assert_eq!(next_level(1.5, Step::Reset), 1.0);
    }

    #[test]
    fn an_off_stop_level_snaps_to_the_nearest_stop() {
        assert_eq!(next_level(1.12, Step::In), 1.25);
        assert_eq!(next_level(0.93, Step::Out), 0.8);
    }
}
