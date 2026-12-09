mod events;
mod intent;

use std::{
    collections::HashMap,
    sync::atomic::{AtomicBool, AtomicU64, Ordering},
};

use events::{Milestone, announce, milestone};
use futures::StreamExt;
pub use intent::auto_resume_on_startup;
pub(crate) use intent::forget_download_intent;
use intent::readiness_set;
use serde::Serialize;
use tauri::{AppHandle, Emitter, Manager};
use uzu::{storage::DownloadPhase, types::model::Model};

use crate::{
    analytics::{AnalyticsState, Event as AnalyticsEvent},
    engine::engine,
    error::AppResult,
    models::{ModelDownloadState, find_downloadable_model},
};

#[derive(Default)]
pub struct DownloadsState {
    last_phase: tokio::sync::Mutex<HashMap<String, DownloadPhase>>,
    watcher_started: AtomicBool,
    // Orders every emitted state against the snapshot chat_models_get returns,
    // so the client can tell which of the two is newer.
    event_seq: AtomicU64,
}

/// A model's new download state, as the engine reported it.
#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
struct DownloadStateEvent {
    identifier: String,
    state: ModelDownloadState,
}

impl DownloadsState {
    pub(crate) fn event_seq(&self) -> u64 {
        self.event_seq.load(Ordering::SeqCst)
    }
}

pub fn ensure_watcher(
    app: AppHandle,
    state: &DownloadsState,
) {
    if state.watcher_started.swap(true, Ordering::SeqCst) {
        return;
    }
    tauri::async_runtime::spawn(async move {
        let mut stream = match engine().await {
            Ok(engine) => engine.storage_subscribe(),
            Err(error) => {
                crate::logger::error("downloads:watcher:engine", Some(serde_json::json!({ "error": error })));
                app.state::<DownloadsState>().watcher_started.store(false, Ordering::SeqCst);
                return;
            },
        };
        // Close the gap between the first command's snapshot and this task subscribing.
        let _ = app.emit("models-changed", ());
        while let Some(item) = stream.next().await {
            let Ok((identifier, download_state)) = item else {
                // A lagged storage subscriber recovers from a fresh snapshot.
                let _ = app.emit("models-changed", ());
                continue;
            };
            let downloads = app.state::<DownloadsState>();
            let previous = downloads.last_phase.lock().await.insert(identifier.clone(), download_state.phase.clone());
            if let Some(milestone) = milestone(previous.as_ref(), &download_state) {
                let analytics = app.state::<AnalyticsState>();
                match &milestone {
                    Milestone::Started => analytics.report(|| AnalyticsEvent::DownloadStarted {
                        model_id: identifier.clone(),
                    }),
                    Milestone::Finished => analytics.report(|| AnalyticsEvent::DownloadFinished {
                        model_id: identifier.clone(),
                    }),
                    Milestone::Failed(_) => {},
                }
                announce(&app, &identifier, &milestone);
            }
            let seq = downloads.event_seq.fetch_add(1, Ordering::SeqCst) + 1;
            let _ = app.emit(
                "download-state",
                DownloadStateEvent {
                    identifier,
                    state: ModelDownloadState::new(&download_state, seq),
                },
            );
        }
    });
}

async fn downloader(identifier: &str) -> AppResult<(Model, uzu::engine::Downloader)> {
    let model = find_downloadable_model(identifier).await?;
    let downloader = engine().await?.downloader(&model)?;
    Ok((model, downloader))
}

/// Starts downloading the model, or continues a download that was stopped.
#[tauri::command]
pub async fn download_start(
    app: AppHandle,
    state: tauri::State<'_, DownloadsState>,
    identifier: String,
) -> AppResult<()> {
    ensure_watcher(app, &state);
    let (_, downloader) = downloader(&identifier).await?;
    downloader.start().await?;
    readiness_set(&identifier, true);
    Ok(())
}

/// Stops the model's download, keeping what it fetched.
#[tauri::command]
pub async fn download_stop(identifier: String) -> AppResult<()> {
    let (model, downloader) = downloader(&identifier).await?;
    downloader.stop().await?;
    forget_download_intent(&model);
    Ok(())
}

/// Removes the model's files. This waits for whoever has the model loaded, and fails if the
/// deletion is stopped meanwhile; the client sees the wait as the model's state.
#[tauri::command]
pub async fn download_delete(identifier: String) -> AppResult<()> {
    let (model, downloader) = downloader(&identifier).await?;
    forget_download_intent(&model);
    Ok(downloader.delete().await?)
}
