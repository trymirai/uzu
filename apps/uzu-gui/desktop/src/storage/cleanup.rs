use std::{
    path::{Path, PathBuf},
    time::Duration,
};

use uzu::storage::DownloadPhase;

use super::{attachments_dir, chats_dir};
use crate::error::AppResult;

const DELETE_PATIENCE: Duration = Duration::from_secs(5);

#[derive(serde::Serialize, Default)]
#[serde(rename_all = "camelCase")]
struct CategorySize {
    count: u64,
    size_bytes: u64,
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CleanupPreview {
    dialogs: CategorySize,
    models: ModelsCategory,
    logs: LogsCategory,
}

#[derive(serde::Serialize, Default)]
#[serde(rename_all = "camelCase")]
struct ModelsCategory {
    count: u64,
    size_bytes: u64,
}

#[derive(serde::Serialize, Default)]
#[serde(rename_all = "camelCase")]
struct LogsCategory {
    size_bytes: u64,
}

fn log_files() -> Vec<PathBuf> {
    [crate::logger::log_file_path(), crate::logger::rotated_log_file_path()].into_iter().flatten().collect()
}

fn logs_size() -> LogsCategory {
    let size_bytes =
        log_files().iter().filter_map(|p| std::fs::metadata(p).ok()).filter(|m| m.is_file()).map(|m| m.len()).sum();
    LogsCategory {
        size_bytes,
    }
}

fn dir_size(
    dir: &Path,
    ext: Option<&str>,
) -> CategorySize {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return CategorySize::default();
    };
    let mut out = CategorySize::default();
    for entry in entries.flatten() {
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if !meta.is_file() {
            continue;
        }
        if let Some(ext) = ext
            && !entry.file_name().to_str().is_some_and(|n| n.ends_with(ext))
        {
            continue;
        }
        out.count += 1;
        out.size_bytes += meta.len();
    }
    out
}

async fn downloaded_models(skip: &[String]) -> ModelsCategory {
    let mut models = ModelsCategory::default();
    let Ok(engine) = crate::engine::engine().await else {
        return models;
    };
    for (identifier, state) in engine.download_states().await.unwrap_or_default() {
        if !state.is_downloaded() || skip.contains(&identifier) {
            continue;
        }
        models.count += 1;
        models.size_bytes += state.total_bytes.unwrap_or(0).max(0) as u64;
    }
    models
}

#[tauri::command]
pub async fn cleanup_preview(skip_model_identifiers: Vec<String>) -> AppResult<CleanupPreview> {
    let mut dialogs = dir_size(&chats_dir()?, Some(".md"));
    dialogs.size_bytes += dir_size(&attachments_dir()?, None).size_bytes;
    Ok(CleanupPreview {
        dialogs,
        models: downloaded_models(&skip_model_identifiers).await,
        logs: logs_size(),
    })
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum Category {
    Dialogs,
    Models,
    Logs,
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CleanupResult {
    executed: Vec<Category>,
    models_skipped: Vec<String>,
}

fn clear_dir(
    dir: &Path,
    ext: Option<&str>,
) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        if entry.metadata().map(|m| m.is_file()).unwrap_or(false) {
            if let Some(ext) = ext
                && !entry.file_name().to_str().is_some_and(|n| n.ends_with(ext))
            {
                continue;
            }
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

/// Deletes a model unless something has it loaded: deletion waits for that, and a cleanup does not.
async fn delete_unused(
    engine: &uzu::engine::Engine,
    model: &uzu::types::model::Model,
) -> Result<bool, uzu::engine::EngineError> {
    let downloader = engine.downloader(model)?;
    match tokio::time::timeout(DELETE_PATIENCE, downloader.delete()).await {
        Ok(deleted) => deleted.map(|()| true),
        Err(_) => {
            downloader.stop().await?;
            Ok(false)
        },
    }
}

#[tauri::command]
pub async fn cleanup_execute(
    categories: Vec<Category>,
    skip_model_identifiers: Vec<String>,
) -> AppResult<CleanupResult> {
    let skip = skip_model_identifiers;
    let mut executed = Vec::new();
    let mut models_skipped = Vec::new();

    if categories.contains(&Category::Dialogs) {
        clear_dir(&chats_dir()?, Some(".md"));
        clear_dir(&attachments_dir()?, None);
        executed.push(Category::Dialogs);
    }

    if categories.contains(&Category::Models) {
        let mut all_deleted = false;
        if let Ok(engine) = crate::engine::engine().await {
            all_deleted = true;
            let models = engine.models_downloadable().await.unwrap_or_default();
            let states = engine.download_states().await.unwrap_or_default();
            for model in models {
                let Some(state) = states.get(&model.identifier) else {
                    continue;
                };
                // A download that is running, waiting or stopped half way is someone's work in
                // progress; cleanup takes what is finished or failed.
                let kept = match state.phase {
                    DownloadPhase::Downloaded {}
                    | DownloadPhase::Error {
                        ..
                    } => skip.contains(&model.identifier),
                    DownloadPhase::NotDownloaded {} if !state.is_paused() => continue,
                    DownloadPhase::NotDownloaded {} | DownloadPhase::Waiting {} | DownloadPhase::Downloading {} => true,
                };
                if kept {
                    models_skipped.push(model.identifier);
                    continue;
                }
                match delete_unused(&engine, &model).await {
                    Ok(true) => crate::downloads::forget_download_intent(&model),
                    Ok(false) => models_skipped.push(model.identifier),
                    Err(error) => {
                        crate::logger::error(
                            "cleanup:model-delete",
                            Some(serde_json::json!({ "identifier": model.identifier, "error": error.to_string() })),
                        );
                        all_deleted = false;
                    },
                }
            }
        }
        if all_deleted {
            executed.push(Category::Models);
        }
    }

    if categories.contains(&Category::Logs) {
        for path in log_files() {
            let _ = std::fs::remove_file(path);
        }
        executed.push(Category::Logs);
    }

    Ok(CleanupResult {
        executed,
        models_skipped,
    })
}
