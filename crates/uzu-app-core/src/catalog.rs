use std::{
    collections::{HashMap, HashSet},
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};

use futures::StreamExt;
use serde::{Deserialize, Serialize};
use shoji::types::model::Model;
use tokio::sync::Mutex as AsyncMutex;
use uzu::{
    engine::{Engine, ModelScope, ReasoningSupport},
    storage::{DownloadPhase, DownloadState},
};

use crate::{
    error::{AppCoreError, AppCoreResult},
    events::{AppEvent, DownloadEventSnapshot, DownloadPhaseKind, EventBus},
    family_view::{ModelFamilyGroup, family_key_for_model, split_model_name},
    logging::AppLogger,
    paths::write_atomic,
    reasoning::{model_reasoning_support, model_supports_tools, model_supports_vision},
    telemetry::{TelemetryClient, TelemetryEvent},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum DownloadCommand {
    Resume,
    Pause,
    Delete,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CatalogModelEntry {
    pub identifier: String,
    pub repo_id: String,
    pub name: String,
    pub short_name: String,
    pub variant_badge: Option<String>,
    pub family_id: String,
    pub family_name: String,
    pub vendor: String,
    pub size_bytes: Option<u64>,
    pub param_size: Option<i64>,
    pub quantization: Option<String>,
    pub quantization_bits: Option<u32>,
    pub is_on_device: bool,
    pub is_remote: bool,
    pub is_downloadable: bool,
    pub reasoning: ReasoningSupport,
    pub supports_tools: bool,
    pub supports_vision: bool,
    pub download_phase: DownloadPhaseKind,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub download_error: Option<String>,
    pub is_ready: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CatalogSnapshotView {
    pub seq: u64,
    pub storage_seq: u64,
    pub complete: bool,
    pub models: Vec<CatalogModelEntry>,
    pub families: Vec<ModelFamilyGroup>,
}

pub fn phase_kind(phase: &DownloadPhase) -> DownloadPhaseKind {
    match phase {
        DownloadPhase::NotDownloaded {} => DownloadPhaseKind::NotDownloaded,
        DownloadPhase::Initializing {} => DownloadPhaseKind::Initializing,
        DownloadPhase::Downloading {} => DownloadPhaseKind::Downloading,
        DownloadPhase::Paused {} => DownloadPhaseKind::Paused,
        DownloadPhase::Downloaded {} => DownloadPhaseKind::Downloaded,
        DownloadPhase::Locked {
            ..
        } => DownloadPhaseKind::Locked,
        DownloadPhase::Error {
            ..
        } => DownloadPhaseKind::Error,
    }
}

pub fn primary_repo_id(model: &Model) -> String {
    model.repo_ids().into_iter().next().unwrap_or_else(|| model.identifier.clone())
}

pub fn download_error_message(phase: &DownloadPhase) -> Option<String> {
    match phase {
        DownloadPhase::Error {
            message,
        } => Some(message.clone()),
        _ => None,
    }
}

pub struct CatalogManager {
    readiness_path: PathBuf,
    readiness: Mutex<Option<HashMap<String, bool>>>,
    repo_by_identifier: AsyncMutex<HashMap<String, String>>,
    last_phase: AsyncMutex<HashMap<String, DownloadPhaseKind>>,
    watcher_started: AtomicBool,
    event_seq: AtomicU64,
}

impl CatalogManager {
    pub fn new(readiness_path: PathBuf) -> Self {
        Self {
            readiness_path,
            readiness: Mutex::new(None),
            repo_by_identifier: AsyncMutex::new(HashMap::new()),
            last_phase: AsyncMutex::new(HashMap::new()),
            watcher_started: AtomicBool::new(false),
            event_seq: AtomicU64::new(0),
        }
    }

    pub fn current_event_seq(&self) -> u64 {
        self.event_seq.load(Ordering::SeqCst)
    }

    pub fn set_readiness_intent(
        &self,
        key: &str,
        value: bool,
        logger: &AppLogger,
    ) {
        let mut guard = self.readiness.lock().expect("readiness lock poisoned");
        let map = guard.get_or_insert_with(|| read_readiness_file(&self.readiness_path));
        map.insert(key.to_string(), value);
        if let Ok(json) = serde_json::to_vec_pretty(map)
            && let Err(error) = write_atomic(&self.readiness_path, &json)
        {
            logger.warn(
                "downloads:readiness-write-failed",
                Some(serde_json::json!({ "key": key, "value": value, "error": error.to_string() })),
            );
        }
    }

    pub fn forget_download_intent(
        &self,
        model: &Model,
        logger: &AppLogger,
    ) {
        for repo_id in model.repo_ids() {
            self.set_readiness_intent(&repo_id, false, logger);
        }
    }

    fn wanted_intents(&self) -> HashSet<String> {
        let mut guard = self.readiness.lock().expect("readiness lock poisoned");
        let map = guard.get_or_insert_with(|| read_readiness_file(&self.readiness_path));
        map.iter().filter_map(|(k, v)| v.then_some(k.clone())).collect()
    }

    fn wants_intent(
        &self,
        key: &str,
    ) -> bool {
        let mut guard = self.readiness.lock().expect("readiness lock poisoned");
        let map = guard.get_or_insert_with(|| read_readiness_file(&self.readiness_path));
        map.get(key).copied().unwrap_or(false)
    }

    pub async fn remember_repo_ids(
        &self,
        models: &[Model],
    ) {
        let mut map = self.repo_by_identifier.lock().await;
        for model in models {
            map.insert(model.identifier.clone(), primary_repo_id(model));
        }
    }

    async fn resolve_repo_key(
        &self,
        identifier: &str,
        engine: &Engine,
    ) -> String {
        if let Some(key) = self.repo_by_identifier.lock().await.get(identifier).cloned() {
            return key;
        }
        let found = engine
            .catalog_snapshot()
            .await
            .ok()
            .and_then(|(models, _)| models.into_iter().find(|m| m.identifier == identifier))
            .map(|m| primary_repo_id(&m))
            .unwrap_or_else(|| identifier.to_string());
        self.repo_by_identifier.lock().await.insert(identifier.to_string(), found.clone());
        found
    }

    pub fn ensure_watcher(
        self: &Arc<Self>,
        engine: Engine,
        events: Arc<EventBus>,
        telemetry: Arc<TelemetryClient>,
        logger: AppLogger,
    ) {
        if self.watcher_started.swap(true, Ordering::SeqCst) {
            return;
        }
        let catalog_mgr = Arc::clone(self);
        tokio::spawn(async move {
            let mut storage = engine.storage_subscribe();
            let mut catalog = engine.catalog_subscribe();
            events.emit(AppEvent::CatalogUpdated);
            loop {
                let item = tokio::select! {
                    update = catalog.next() => {
                        if update.is_none() {
                            break;
                        }
                        events.emit(AppEvent::CatalogUpdated);
                        continue;
                    },
                    item = storage.next() => {
                        let Some(item) = item else {
                            break;
                        };
                        item
                    },
                };
                let Ok((identifier, download_state)) = item else {
                    events.emit(AppEvent::CatalogUpdated);
                    continue;
                };
                let next_phase = phase_kind(&download_state.phase);
                let prev_phase = catalog_mgr.last_phase.lock().await.insert(identifier.clone(), next_phase);
                let repo_id = catalog_mgr.resolve_repo_key(&identifier, &engine).await;
                if next_phase == DownloadPhaseKind::Downloading && prev_phase != Some(DownloadPhaseKind::Downloading) {
                    telemetry.report(|| TelemetryEvent::DownloadStarted {
                        model_id: identifier.clone(),
                    });
                }
                if next_phase == DownloadPhaseKind::Downloaded && prev_phase != Some(DownloadPhaseKind::Downloaded) {
                    telemetry.report(|| TelemetryEvent::DownloadFinished {
                        model_id: identifier.clone(),
                    });
                }
                let seq = catalog_mgr.event_seq.fetch_add(1, Ordering::SeqCst) + 1;
                let snapshot = DownloadEventSnapshot {
                    seq,
                    repo_id,
                    identifier,
                    phase: next_phase,
                    downloaded_bytes: download_state.downloaded_bytes.max(0) as u64,
                    total_bytes: download_state.total_bytes.max(0) as u64,
                    error_message: download_error_message(&download_state.phase),
                };
                events.emit(AppEvent::DownloadUpdated(snapshot));
            }
            logger.warn("downloads:watcher-stopped", None);
            catalog_mgr.watcher_started.store(false, Ordering::SeqCst);
        });
    }

    pub fn spawn_auto_resume(
        self: &Arc<Self>,
        engine: Engine,
        logger: AppLogger,
    ) {
        let catalog_mgr = Arc::clone(self);
        tokio::spawn(async move {
            let mut wanted = catalog_mgr.wanted_intents();
            if wanted.is_empty() {
                return;
            }
            let mut catalog_updates = engine.catalog_subscribe();
            let mut storage_updates = engine.storage_subscribe();
            loop {
                let Ok((models, complete)) = engine.catalog_snapshot().await else {
                    return;
                };
                let mut waiting_for_storage = false;
                for key in wanted.clone() {
                    if !catalog_mgr.wants_intent(&key) {
                        wanted.remove(&key);
                        continue;
                    }
                    let Some(model) =
                        models.iter().filter(|m| m.is_on_device()).find(|m| m.repo_ids().contains(&key)).cloned()
                    else {
                        if complete {
                            wanted.remove(&key);
                        }
                        continue;
                    };
                    let Some(state) = engine.download_state(&model).await else {
                        continue;
                    };
                    match state.phase {
                        DownloadPhase::Initializing {} => waiting_for_storage = true,
                        DownloadPhase::Paused {} => {
                            let _ = engine.downloader(&model).resume().await;
                            wanted.remove(&key);
                        },
                        DownloadPhase::Downloaded {}
                        | DownloadPhase::NotDownloaded {}
                        | DownloadPhase::Error {
                            ..
                        } => {
                            catalog_mgr.forget_download_intent(&model, &logger);
                            wanted.remove(&key);
                        },
                        DownloadPhase::Downloading {}
                        | DownloadPhase::Locked {
                            ..
                        } => {
                            wanted.remove(&key);
                        },
                    }
                }
                if wanted.is_empty() || (complete && !waiting_for_storage) {
                    break;
                }
                tokio::select! {
                    item = catalog_updates.next() => {
                        if item.is_none() {
                            break;
                        }
                    },
                    item = storage_updates.next() => {
                        if item.is_none() {
                            break;
                        }
                    },
                }
            }
        });
    }

    pub async fn snapshot(
        &self,
        engine: &Engine,
        scope: ModelScope,
    ) -> AppCoreResult<CatalogSnapshotView> {
        let (models, complete) = engine.catalog_snapshot().await?;
        let states = engine.download_states().await;
        let storage_seq = engine.download_seq();
        self.remember_repo_ids(&models).await;

        let filtered: Vec<Model> = models
            .into_iter()
            .filter(|m| match scope {
                ModelScope::Chat => m.is_chat_capable(),
                ModelScope::Classification => m.is_classification_capable(),
                ModelScope::Decision => {
                    m.specializations.contains(&shoji::types::model::ModelSpecialization::Decision {})
                },
                ModelScope::All => true,
            })
            .collect();

        let mut entries = Vec::with_capacity(filtered.len());
        let mut family_map: HashMap<String, (String, String, Vec<String>)> = HashMap::new();

        for model in &filtered {
            let repo_id = primary_repo_id(model);
            let name = model.name();
            let split = split_model_name(&name);
            let (family_id, family_name, vendor) = family_key_for_model(model);
            let state: Option<&DownloadState> = states.get(&model.identifier);
            let phase = state.map(|s| phase_kind(&s.phase)).unwrap_or_else(|| {
                if model.is_downloadable() {
                    DownloadPhaseKind::NotDownloaded
                } else {
                    DownloadPhaseKind::Downloaded
                }
            });
            let downloaded_bytes = state.map(|s| s.downloaded_bytes.max(0) as u64).unwrap_or(0);
            let total_bytes = state
                .map(|s| s.total_bytes.max(0) as u64)
                .filter(|&b| b > 0)
                .or_else(|| total_model_bytes(model))
                .unwrap_or(0);
            let download_error = state.and_then(|s| download_error_message(&s.phase));
            let is_ready = !model.is_downloadable() || phase == DownloadPhaseKind::Downloaded;

            family_map
                .entry(family_id.clone())
                .or_insert_with(|| (family_name.clone(), vendor.clone(), Vec::new()))
                .2
                .push(repo_id.clone());

            entries.push(CatalogModelEntry {
                identifier: model.identifier.clone(),
                repo_id,
                name,
                short_name: split.base,
                variant_badge: split.variant,
                family_id,
                family_name,
                vendor,
                size_bytes: (total_bytes > 0).then_some(total_bytes),
                param_size: model.properties.as_ref().map(|p| p.size),
                quantization: model.quantization.as_ref().map(|q| q.name()),
                quantization_bits: model.quantization.as_ref().map(|q| q.bits_per_weight),
                is_on_device: model.is_on_device(),
                is_remote: model.is_remote(),
                is_downloadable: model.is_downloadable(),
                reasoning: model_reasoning_support(model),
                supports_tools: model_supports_tools(model),
                supports_vision: model_supports_vision(model),
                download_phase: phase,
                downloaded_bytes,
                total_bytes,
                download_error,
                is_ready,
            });
        }

        let mut families: Vec<ModelFamilyGroup> = family_map
            .into_iter()
            .map(|(id, (name, vendor, model_repo_ids))| ModelFamilyGroup {
                id,
                name,
                vendor,
                model_repo_ids,
            })
            .collect();
        families.sort_by(|a, b| a.name.cmp(&b.name));

        Ok(CatalogSnapshotView {
            seq: self.current_event_seq(),
            storage_seq,
            complete,
            models: entries,
            families,
        })
    }

    pub async fn find_model_by_reference(
        &self,
        engine: &Engine,
        reference: &str,
    ) -> AppCoreResult<Model> {
        if let Some(model) = engine.resolve_model(reference.to_string()).await? {
            return Ok(model);
        }
        let models = engine.models().await?;
        models
            .into_iter()
            .find(|m| m.identifier == reference || m.repo_ids().iter().any(|r| r == reference))
            .ok_or_else(|| AppCoreError::ModelNotFound {
                reference: reference.to_string(),
            })
    }

    pub async fn run_download_command(
        &self,
        engine: &Engine,
        reference: &str,
        command: DownloadCommand,
        logger: &AppLogger,
    ) -> AppCoreResult<()> {
        let model = self.find_model_by_reference(engine, reference).await?;
        if !model.is_downloadable() {
            return Err(AppCoreError::UnsupportedModelKind {
                reference: reference.to_string(),
                expected: "downloadable",
            });
        }
        let repo_id = primary_repo_id(&model);
        match command {
            DownloadCommand::Resume => {
                engine.downloader(&model).resume().await?;
                self.set_readiness_intent(&repo_id, true, logger);
            },
            DownloadCommand::Pause => {
                engine.downloader(&model).pause().await?;
                self.forget_download_intent(&model, logger);
            },
            DownloadCommand::Delete => {
                engine.downloader(&model).delete().await?;
                self.forget_download_intent(&model, logger);
            },
        }
        Ok(())
    }
}

fn read_readiness_file(path: &PathBuf) -> HashMap<String, bool> {
    let Ok(raw) = std::fs::read_to_string(path) else {
        return HashMap::new();
    };
    let Ok(serde_json::Value::Object(map)) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return HashMap::new();
    };
    map.into_iter().filter_map(|(k, v)| v.as_bool().map(|b| (k, b))).collect()
}

fn total_model_bytes(model: &Model) -> Option<u64> {
    match &model.accessibility {
        shoji::types::model::ModelAccessibility::OnDevice {
            source: shoji::types::model::ModelSource::Registry {
                files,
                ..
            },
        } => {
            let sum: u64 = files.iter().map(|f| f.size.max(0) as u64).sum();
            (sum > 0).then_some(sum)
        },
        _ => None,
    }
}
