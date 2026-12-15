use serde::Serialize;
use uzu::{
    engine::{EncodingSupport, ReasoningSupport},
    storage::{DownloadPhase, DownloadState},
    types::{
        basic::{Image, ImageFormat, ImageTheme},
        model::{Model, ModelVendor},
    },
};

use crate::{
    engine::engine,
    error::{AppError, AppResult},
    logger::{self, with_engine_log},
};

fn encoding_support(model: &Model) -> Option<EncodingSupport> {
    match EncodingSupport::for_model(model) {
        Ok(support) => support,
        Err(error) => {
            logger::warn(
                "models:encoding:parse-error",
                Some(serde_json::json!({ "identifier": model.identifier, "error": error.to_string() })),
            );
            None
        },
    }
}

pub fn reasoning_support(model: &Model) -> ReasoningSupport {
    encoding_support(model).map_or(ReasoningSupport::Unsupported, |support| support.reasoning)
}

/// The engine's download state of a model, as the client receives it.
#[derive(Serialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ModelDownloadState {
    pub phase: Phase,
    /// Absent until the engine knows the model's files.
    pub total_bytes: Option<i64>,
    pub downloaded_bytes: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    // Orders this state against every other the client receives for the model, from snapshots
    // and events alike.
    pub seq: u64,
}

#[derive(Serialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum Phase {
    NotDownloaded,
    Waiting,
    Downloading,
    Downloaded,
    Error,
}

impl From<&DownloadPhase> for Phase {
    fn from(phase: &DownloadPhase) -> Self {
        match phase {
            DownloadPhase::NotDownloaded {} => Phase::NotDownloaded,
            DownloadPhase::Waiting {} => Phase::Waiting,
            DownloadPhase::Downloading {} => Phase::Downloading,
            DownloadPhase::Downloaded {} => Phase::Downloaded,
            DownloadPhase::Error {
                ..
            } => Phase::Error,
        }
    }
}

impl ModelDownloadState {
    pub fn new(
        state: &DownloadState,
        seq: u64,
    ) -> Self {
        Self {
            phase: Phase::from(&state.phase),
            total_bytes: state.total_bytes,
            downloaded_bytes: state.downloaded_bytes,
            error: match &state.phase {
                DownloadPhase::Error {
                    message,
                } => Some(message.clone()),
                _ => None,
            },
            seq,
        }
    }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EngineModel {
    /// The repository of a downloadable model; the directory name of one served from LOCAL_PATH.
    pub identifier: String,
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
    pub supports_vision: bool,
    pub quantization: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quantization_bits: Option<u32>,
    pub state: ModelDownloadState,
}

/// The state of a model in the catalog. One served from a plain directory has nothing to
/// download and is there for as long as it is listed.
fn model_download_state(
    model: &Model,
    state: Option<&DownloadState>,
    seq: u64,
) -> ModelDownloadState {
    let present = DownloadState {
        total_bytes: None,
        downloaded_bytes: 0,
        phase: DownloadPhase::Downloaded {},
    };
    let state = match (model.is_downloadable(), state) {
        (true, Some(state)) => state.clone(),
        (true, None) => DownloadState::default(),
        (false, _) => present,
    };
    ModelDownloadState::new(&state, seq)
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
        vendor: vendor.map(|v| v.name()).unwrap_or_default(),
        vendor_icons: vendor.and_then(vendor_icons),
        name: model.name(),
        family_identifier: model.family.as_ref().map(|f| f.identifier.clone()),
        family_name: model.family.as_ref().map(|f| f.name()),
        param_size: model.properties.as_ref().map(|p| p.size),
        reasoning,
        supports_tools: encoding_support(model).is_some_and(|support| support.tools),
        supports_vision: model.is_vision_capable(),
        quantization: model.quantization.as_ref().map(|q| q.method.clone()),
        quantization_bits: model.quantization.as_ref().map(|q| q.bits_per_weight),
        state,
    }
}

pub fn find_in(
    models: Vec<Model>,
    identifier: &str,
) -> Option<Model> {
    models.into_iter().find(|m| m.is_on_device() && m.identifier == identifier)
}

pub async fn find_chat_model(identifier: &str) -> AppResult<Model> {
    let engine = engine().await?;
    let models = engine.models_for_chat().await?;
    find_in(models, identifier).ok_or_else(|| AppError::msg(format!("Model not found: {identifier}")))
}

// Searches every kind of model, not just chat: the model cache is shared with
// other uzu-based apps, so it can hold weights this app never downloads.
pub async fn find_downloadable_model(identifier: &str) -> AppResult<Model> {
    let engine = engine().await?;
    let models = engine.models_downloadable().await?;
    models
        .into_iter()
        .find(|m| m.identifier == identifier)
        .ok_or_else(|| AppError::msg(format!("Model not found: {identifier}")))
}

/// The chat models the engine lists and where each stands. Fails while the engine has no
/// catalog; calling again makes it try for one again.
#[tauri::command]
pub async fn chat_models_get(
    app: tauri::AppHandle,
    state: tauri::State<'_, crate::downloads::DownloadsState>,
) -> AppResult<Vec<EngineModel>> {
    let engine = engine().await?;
    crate::downloads::ensure_watcher(app, &state);
    let models = with_engine_log(engine.models()).await?;
    // Taken before the states: an event emitted while they are read then
    // carries a newer seq than this snapshot and wins on the client.
    let seq = state.event_seq();
    let states = with_engine_log(engine.download_states()).await?;
    Ok(models
        .iter()
        .filter(|model| model.is_on_device() && model.is_chat_capable())
        .map(|model| {
            let state = model_download_state(model, states.get(&model.identifier), seq);
            engine_model(model, state, reasoning_support(model))
        })
        .collect())
}
