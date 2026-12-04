use std::{
    future::Future,
    io::Write,
    path::{Path, PathBuf},
    sync::{Mutex, OnceLock},
};

use tracing::{Dispatch, instrument::WithSubscriber};
use tracing_appender::non_blocking::WorkerGuard;

use crate::{error::AppCoreResult, paths::AppPaths};

const MAX_LOG_SIZE_BYTES: u64 = 5 * 1024 * 1024;

static LOG_LOCK: Mutex<()> = Mutex::new(());
static ENGINE_LOG: OnceLock<Dispatch> = OnceLock::new();

pub struct EngineLogGuard {
    _worker_guard: Option<WorkerGuard>,
}

pub fn file_logging_enabled() -> bool {
    std::env::var("MIRAI_FILE_LOG").as_deref() != Ok("0")
}

pub fn start_engine_log(cache_dir: &Path) -> EngineLogGuard {
    if !file_logging_enabled() {
        return EngineLogGuard {
            _worker_guard: None,
        };
    }
    let Ok((dispatch, guard)) = uzu::logs::file(cache_dir) else {
        return EngineLogGuard {
            _worker_guard: None,
        };
    };
    if ENGINE_LOG.set(dispatch).is_ok() {
        EngineLogGuard {
            _worker_guard: Some(guard),
        }
    } else {
        EngineLogGuard {
            _worker_guard: None,
        }
    }
}

pub async fn with_engine_log<F: Future>(future: F) -> F::Output {
    match ENGINE_LOG.get() {
        Some(dispatch) => future.with_subscriber(dispatch.clone()).await,
        None => future.await,
    }
}

fn rotate_if_needed(
    log_path: &Path,
    rotated_path: &Path,
) {
    let Ok(meta) = std::fs::metadata(log_path) else {
        return;
    };
    if meta.len() <= MAX_LOG_SIZE_BYTES {
        return;
    }
    let _ = std::fs::remove_file(rotated_path);
    let _ = std::fs::rename(log_path, rotated_path);
}

#[derive(Debug, Clone)]
pub struct AppLogger {
    log_path: PathBuf,
    rotated_log_path: PathBuf,
}

impl AppLogger {
    pub fn from_paths(paths: &AppPaths) -> Self {
        Self {
            log_path: paths.log_path.clone(),
            rotated_log_path: paths.rotated_log_path.clone(),
        }
    }

    pub fn write_line(
        &self,
        level: &str,
        message: &str,
        data: Option<serde_json::Value>,
    ) {
        if !file_logging_enabled() {
            return;
        }
        let Ok(_guard) = LOG_LOCK.lock() else {
            return;
        };
        if let Some(parent) = self.log_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        rotate_if_needed(&self.log_path, &self.rotated_log_path);
        let ts = jiff::Timestamp::now().strftime("%Y-%m-%dT%H:%M:%S%.3fZ");
        let suffix = data.map(|d| format!(" {d}")).unwrap_or_default();
        let line = format!("{ts} [{level}] {message}{suffix}\n");
        if let Ok(mut file) = std::fs::OpenOptions::new().create(true).append(true).open(&self.log_path) {
            let _ = file.write_all(line.as_bytes());
        }
    }

    pub fn info(
        &self,
        message: &str,
        data: Option<serde_json::Value>,
    ) {
        self.write_line("INFO", message, data);
    }

    pub fn warn(
        &self,
        message: &str,
        data: Option<serde_json::Value>,
    ) {
        self.write_line("WARN", message, data);
    }

    pub fn error(
        &self,
        message: &str,
        data: Option<serde_json::Value>,
    ) {
        self.write_line("ERROR", message, data);
    }

    pub fn read_combined_logs(&self) -> AppCoreResult<String> {
        let mut combined = String::new();
        if let Ok(rotated) = std::fs::read_to_string(&self.rotated_log_path) {
            combined.push_str(&rotated);
        }
        if let Ok(current) = std::fs::read_to_string(&self.log_path) {
            combined.push_str(&current);
        }
        Ok(combined)
    }

    pub fn log_files(&self) -> Vec<PathBuf> {
        vec![self.log_path.clone(), self.rotated_log_path.clone()]
    }

    pub fn clear_logs(&self) -> AppCoreResult<()> {
        let _guard = LOG_LOCK.lock().expect("log lock poisoned");
        for path in self.log_files() {
            match std::fs::remove_file(path) {
                Ok(()) => {},
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {},
                Err(e) => return Err(e.into()),
            }
        }
        Ok(())
    }
}
