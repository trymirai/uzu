use serde::{Deserialize, Serialize};
use uzu::{engine::Engine, storage::DownloadPhase};

use crate::{
    catalog::CatalogManager, conversation_store::ConversationStore, error::AppCoreResult, events::EventBus,
    logging::AppLogger, residency::ResidencyManager,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum CleanupCategory {
    Dialogs,
    Models,
    Logs,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CategoryUsage {
    pub count: u64,
    pub size_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CleanupPreview {
    pub dialogs: CategoryUsage,
    pub models: CategoryUsage,
    pub logs_size_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CleanupResult {
    pub executed: Vec<CleanupCategory>,
    pub models_skipped: Vec<String>,
}

pub async fn cleanup_preview(
    engine: &Engine,
    catalog: &CatalogManager,
    conversations: &ConversationStore,
    logger: &AppLogger,
    residency: &ResidencyManager,
    extra_skip_ids: &[String],
) -> CleanupPreview {
    let (dialogs_count, dialogs_bytes) = conversations.stats();
    let logs_size_bytes = logger
        .log_files()
        .into_iter()
        .filter_map(|p| std::fs::metadata(p).ok())
        .filter(|m| m.is_file())
        .map(|m| m.len())
        .sum();

    let mut skip = residency.active_model_ids().await;
    skip.extend_from_slice(extra_skip_ids);

    let mut model_count = 0u64;
    let mut model_bytes = 0u64;
    let states = engine.download_states().await;
    for (identifier, state) in states.iter() {
        if !matches!(state.phase, DownloadPhase::Downloaded {}) {
            continue;
        }
        if is_skipped(engine, catalog, identifier, &skip).await {
            continue;
        }
        model_count += 1;
        model_bytes += state.total_bytes.max(0) as u64;
    }

    CleanupPreview {
        dialogs: CategoryUsage {
            count: dialogs_count,
            size_bytes: dialogs_bytes,
        },
        models: CategoryUsage {
            count: model_count,
            size_bytes: model_bytes,
        },
        logs_size_bytes,
    }
}

pub async fn cleanup_execute(
    engine: &Engine,
    catalog: &CatalogManager,
    conversations: &ConversationStore,
    logger: &AppLogger,
    residency: &ResidencyManager,
    events: &EventBus,
    categories: &[CleanupCategory],
    extra_skip_ids: &[String],
) -> AppCoreResult<CleanupResult> {
    let mut skip = residency.active_model_ids().await;
    skip.extend_from_slice(extra_skip_ids);

    let mut executed = Vec::new();
    let mut models_skipped = Vec::new();

    if categories.contains(&CleanupCategory::Dialogs) {
        conversations.clear_all(events)?;
        executed.push(CleanupCategory::Dialogs);
    }

    if categories.contains(&CleanupCategory::Models) {
        let mut all_deleted = true;
        let states = engine.download_states().await;
        for (identifier, state) in states.iter() {
            let is_active = matches!(
                state.phase,
                DownloadPhase::Initializing {}
                    | DownloadPhase::Downloading {}
                    | DownloadPhase::Paused {}
                    | DownloadPhase::Locked { .. }
            );
            let is_removable = matches!(state.phase, DownloadPhase::Downloaded {} | DownloadPhase::Error { .. });
            if is_active || is_skipped(engine, catalog, identifier, &skip).await {
                models_skipped.push(identifier.clone());
            } else if is_removable && let Ok(model) = catalog.find_model_by_reference(engine, identifier).await {
                match engine.downloader(&model).delete().await {
                    Ok(()) => catalog.forget_download_intent(&model, logger),
                    Err(error) => {
                        logger.error(
                            "cleanup:model-delete",
                            Some(serde_json::json!({ "identifier": identifier, "error": error.to_string() })),
                        );
                        all_deleted = false;
                    },
                }
            }
        }
        if all_deleted {
            executed.push(CleanupCategory::Models);
        }
    }

    if categories.contains(&CleanupCategory::Logs) {
        logger.clear_logs()?;
        executed.push(CleanupCategory::Logs);
    }

    Ok(CleanupResult {
        executed,
        models_skipped,
    })
}

async fn is_skipped(
    engine: &Engine,
    catalog: &CatalogManager,
    identifier: &str,
    skip: &[String],
) -> bool {
    if skip.is_empty() {
        return false;
    }
    if skip.iter().any(|s| s == identifier) {
        return true;
    }
    if let Ok(model) = catalog.find_model_by_reference(engine, identifier).await {
        return model.repo_ids().iter().any(|repo_id| skip.iter().any(|s| s == repo_id));
    }
    false
}
