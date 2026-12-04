use serde::Serialize;
use uzu::{
    storage::{DownloadPhase, DownloadState},
    types::{
        basic::{Image, ImageFormat, ImageTheme},
        model::{Model, ModelVendor},
    },
};
pub use uzu_app_core::ReasoningSupport;

use crate::{
    engine::engine,
    error::{AppError, AppResult},
    logger::with_engine_log,
};

pub fn reasoning_support(model: &Model) -> ReasoningSupport {
    uzu_app_core::model_reasoning_support(model)
}

// Serialized by variant name; the client matches on these strings.
#[derive(Serialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhaseKind {
    Initializing,
    NotDownloaded,
    Downloading,
    Paused,
    Downloaded,
    Locked,
    Error,
}

impl From<&DownloadPhase> for PhaseKind {
    fn from(phase: &DownloadPhase) -> Self {
        match phase {
            DownloadPhase::Initializing {} => PhaseKind::Initializing,
            DownloadPhase::NotDownloaded {} => PhaseKind::NotDownloaded,
            DownloadPhase::Downloading {} => PhaseKind::Downloading,
            DownloadPhase::Paused {} => PhaseKind::Paused,
            DownloadPhase::Downloaded {} => PhaseKind::Downloaded,
            DownloadPhase::Locked {
                ..
            } => PhaseKind::Locked,
            DownloadPhase::Error {
                ..
            } => PhaseKind::Error,
        }
    }
}

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct ModelDownloadState {
    pub total_kbytes: u64,
    pub downloaded_kbytes: u64,
    pub phase: PhaseKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    // Event sequence at the time of the snapshot; download events carry theirs.
    pub seq: u64,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EngineModel {
    pub identifier: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub repo_id: Option<String>,
    pub vendor: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vendor_icons: Option<VendorIcons>,
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub family_identifier: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub family_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub param_size: Option<i64>,
    pub reasoning: ReasoningSupport,
    pub supports_tools: bool,
    pub quantization: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quantization_bits: Option<u32>,
    pub state: ModelDownloadState,
}

// Models served from a plain directory (LOCAL_PATH) have nothing to download.
pub fn model_download_state(
    model: &Model,
    state: Option<&DownloadState>,
    seq: u64,
) -> ModelDownloadState {
    if model.is_downloadable() {
        map_download_state(state, seq)
    } else {
        ModelDownloadState {
            total_kbytes: 0,
            downloaded_kbytes: 0,
            phase: PhaseKind::Downloaded,
            error: None,
            seq,
        }
    }
}

pub fn map_download_state(
    state: Option<&DownloadState>,
    seq: u64,
) -> ModelDownloadState {
    let Some(state) = state else {
        return ModelDownloadState {
            total_kbytes: 0,
            downloaded_kbytes: 0,
            phase: PhaseKind::Initializing,
            error: None,
            seq,
        };
    };
    let error = match &state.phase {
        DownloadPhase::Error {
            message,
        } => Some(message.clone()),
        _ => None,
    };
    ModelDownloadState {
        total_kbytes: (state.total_bytes.max(0) as u64) / 1024,
        downloaded_kbytes: (state.downloaded_bytes.max(0) as u64) / 1024,
        phase: PhaseKind::from(&state.phase),
        error,
        seq,
    }
}

#[derive(Serialize)]
pub struct VendorIcons {
    pub light: String,
    pub dark: String,
}

// The registry serves each icon as SVG and PNG per theme; SVG scales cleanly.
fn icon_url(
    icons: &[Image],
    theme: ImageTheme,
) -> Option<String> {
    let of_theme = |format: ImageFormat| {
        icons.iter().find(|icon| icon.theme == theme && icon.format == format).map(|icon| icon.url.clone())
    };
    of_theme(ImageFormat::Svg).or_else(|| of_theme(ImageFormat::Png)).or_else(|| of_theme(ImageFormat::Webp))
}

fn vendor_icons(vendor: &ModelVendor) -> Option<VendorIcons> {
    let icons = &vendor.metadata.icons;
    let light = icon_url(icons, ImageTheme::Light);
    let dark = icon_url(icons, ImageTheme::Dark);
    Some(VendorIcons {
        light: light.clone().or_else(|| dark.clone())?,
        dark: dark.or(light)?,
    })
}

pub fn engine_model(
    model: &Model,
    state: ModelDownloadState,
    reasoning: ReasoningSupport,
) -> EngineModel {
    let vendor = model.family.as_ref().map(|f| &f.vendor).or_else(|| model.quantization.as_ref().map(|q| &q.vendor));
    EngineModel {
        identifier: model.identifier.clone(),
        repo_id: model.repo_ids().first().cloned(),
        vendor: vendor.map(|v| v.name()).unwrap_or_default(),
        vendor_icons: vendor.and_then(vendor_icons),
        name: model.name(),
        family_identifier: model.family.as_ref().map(|f| f.identifier.clone()),
        family_name: model.family.as_ref().map(|f| f.name()),
        param_size: model.properties.as_ref().map(|p| p.size),
        reasoning,
        supports_tools: uzu_app_core::model_supports_tools(model),
        quantization: model.quantization.as_ref().map(|q| q.method.clone()),
        quantization_bits: model.quantization.as_ref().map(|q| q.bits_per_weight),
        state,
    }
}

pub fn find_in(
    models: Vec<Model>,
    repo_id: &str,
) -> Option<Model> {
    let local: Vec<Model> = models.into_iter().filter(|m| m.is_on_device()).collect();
    local
        .iter()
        .find(|m| m.repo_ids().first().is_some_and(|id| id == repo_id))
        .or_else(|| local.iter().find(|m| m.repo_ids().iter().any(|id| id == repo_id)))
        // LOCAL_PATH models have no repo id; the client keys them by identifier.
        .or_else(|| local.iter().find(|m| m.identifier == repo_id))
        .cloned()
}

// List-based lookup on purpose: engine.model() can mis-resolve when provider
// keys are registered.
pub async fn find_chat_model(repo_id: &str) -> AppResult<Model> {
    let engine = engine().await?;
    let models = engine.models_for_chat().await?;
    find_in(models, repo_id).ok_or_else(|| AppError::msg(format!("Model not found: {repo_id}")))
}

// Cleanup enumerates by engine identifier (download_states' key), not repo_id.
// Searches every engine list, not just chat: the model cache is shared with
// other uzu-based apps, so it can hold weights this app never downloads.
pub async fn find_model_by_identifier(identifier: &str) -> Option<Model> {
    let engine = engine().await.ok()?;
    for models in
        [engine.models_for_chat().await.ok(), engine.models_for_classification().await.ok()].into_iter().flatten()
    {
        if let Some(model) = models.into_iter().find(|m| m.identifier == identifier) {
            return Some(model);
        }
    }
    None
}

pub async fn find_downloadable_model(key: &str) -> AppResult<Model> {
    let engine = engine().await?;
    let chat = engine.models_for_chat().await?;
    if let Some(model) = find_in(chat, key) {
        return Ok(model);
    }
    find_model_by_identifier(key).await.ok_or_else(|| AppError::msg(format!("Model not found: {key}")))
}

#[tauri::command]
pub async fn chat_models_get(
    app: tauri::AppHandle,
    state: tauri::State<'_, crate::downloads::DownloadsState>,
) -> AppResult<ModelCatalog> {
    let engine = engine().await?;
    crate::downloads::ensure_watcher(app, &state);
    let (models, complete) = engine.catalog_snapshot().await?;
    // Taken before the states: an event emitted while they are read then
    // carries a newer seq than this snapshot and wins on the client.
    let seq = state.event_seq();
    let states = engine.download_states().await;
    let local: Vec<Model> = models.into_iter().filter(|m| m.is_on_device() && m.is_chat_capable()).collect();
    state.remember_repo_ids(&local).await;
    let mut result = Vec::with_capacity(local.len());
    for model in &local {
        let reasoning = reasoning_support(model);
        let state = model_download_state(model, states.get(&model.identifier), seq);
        result.push(engine_model(model, state, reasoning));
    }
    Ok(ModelCatalog {
        models: result,
        complete,
        refreshing: engine.catalog_is_refreshing(),
    })
}

#[tauri::command]
pub async fn chat_models_refresh() -> AppResult<()> {
    with_engine_log(engine().await?.refresh_catalog()).await?;
    Ok(())
}

#[derive(Serialize)]
pub struct ModelCatalog {
    pub models: Vec<EngineModel>,
    pub complete: bool,
    pub refreshing: bool,
}

#[cfg(test)]
mod tests {
    use uzu::types::basic::ReasoningEffort;

    use crate::models::ReasoningSupport;

    #[test]
    fn level_mapping_without_default_keeps_the_template_default_unset() {
        let support = ReasoningSupport::Levels {
            efforts: vec![ReasoningEffort::Low, ReasoningEffort::Medium, ReasoningEffort::High],
            default_effort: None,
        };
        assert_eq!(support.effective(None), None);
        assert_eq!(support.effective(Some(ReasoningEffort::Default)), None);
        assert_eq!(support.effective(Some(ReasoningEffort::Medium)), Some(ReasoningEffort::Medium));
        assert_eq!(support.effective(Some(ReasoningEffort::Disabled)), None);
        assert_eq!(support.effective(Some(ReasoningEffort::XHigh)), None);
    }

    #[test]
    fn explicit_levels_are_retained_but_default_is_not_an_override() {
        let support = ReasoningSupport::Levels {
            efforts: vec![ReasoningEffort::Disabled, ReasoningEffort::XHigh],
            default_effort: Some(ReasoningEffort::XHigh),
        };
        assert_eq!(support.effective(None), None);
        assert_eq!(support.effective(Some(ReasoningEffort::Default)), None);
        assert_eq!(support.effective(Some(ReasoningEffort::Disabled)), Some(ReasoningEffort::Disabled));
        assert_eq!(support.effective(Some(ReasoningEffort::XHigh)), Some(ReasoningEffort::XHigh));
    }

    #[test]
    fn toggles_and_fixed_reasoning_modes_only_apply_supported_overrides() {
        let toggle = ReasoningSupport::Toggle {
            default_effort: ReasoningEffort::Default,
        };
        assert_eq!(toggle.effective(None), None);
        assert_eq!(toggle.effective(Some(ReasoningEffort::Default)), None);
        assert_eq!(toggle.effective(Some(ReasoningEffort::High)), None);
        assert_eq!(toggle.effective(Some(ReasoningEffort::Disabled)), Some(ReasoningEffort::Disabled));
        for fixed in [ReasoningSupport::Unsupported, ReasoningSupport::AlwaysOn] {
            assert_eq!(fixed.effective(None), None);
            assert_eq!(fixed.effective(Some(ReasoningEffort::Default)), None);
            assert_eq!(fixed.effective(Some(ReasoningEffort::Disabled)), None);
        }
    }
}
