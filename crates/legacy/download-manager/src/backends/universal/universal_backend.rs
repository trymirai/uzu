#[cfg(not(target_family = "wasm"))]
use std::time::Duration;
use std::{path::Path, sync::Arc};

use kiban::{fs, rt::RuntimeHandle};
use reqwest::Client;
use tokio::sync::{oneshot::channel as tokio_oneshot_channel, watch::channel as tokio_watch_channel};

use crate::{
    backends::{
        ActiveTask, Backend, BackendError, BackendEventSender, DownloadGeneration,
        universal::{UniversalActiveTask, UniversalStream},
    },
    file_download::DownloadConfig,
};

#[cfg(not(target_family = "wasm"))]
const MIN_FREE_DISK_HEADROOM_BYTES: u64 = 512 * 1024 * 1024;
#[cfg(not(target_family = "wasm"))]
const CONNECT_TIMEOUT: Duration = Duration::from_secs(15);
#[cfg(not(target_family = "wasm"))]
const READ_TIMEOUT: Duration = Duration::from_secs(30);

pub struct UniversalBackend {
    runtime_handle: RuntimeHandle,
    client: Client,
}

impl UniversalBackend {
    pub fn new(runtime_handle: RuntimeHandle) -> Self {
        Self {
            runtime_handle,
            client: build_http_client(),
        }
    }
}

fn build_http_client() -> Client {
    #[cfg(not(target_family = "wasm"))]
    {
        Client::builder()
            .connect_timeout(CONNECT_TIMEOUT)
            .read_timeout(READ_TIMEOUT)
            .build()
            .unwrap_or_else(|_| Client::new())
    }
    #[cfg(target_family = "wasm")]
    {
        Client::new()
    }
}

#[cfg(not(target_family = "wasm"))]
fn normalize_disk_path(path: &Path) -> std::path::PathBuf {
    let text = path.to_string_lossy();
    if let Some(stripped) = text.strip_prefix(r"\\?\UNC\") {
        return std::path::PathBuf::from(format!(r"\\{stripped}"));
    }
    if let Some(stripped) = text.strip_prefix(r"\\?\") {
        return std::path::PathBuf::from(stripped);
    }
    path.to_path_buf()
}

#[cfg(not(target_family = "wasm"))]
fn check_disk_space_against(
    destination_dir: &Path,
    mounts: &[(&Path, u64)],
    remaining_bytes: u64,
) -> Result<(), BackendError> {
    let required_bytes = remaining_bytes.saturating_add(MIN_FREE_DISK_HEADROOM_BYTES);
    let normalized = normalize_disk_path(destination_dir);
    let best_match = mounts
        .iter()
        .filter(|(mount, _)| normalized.starts_with(normalize_disk_path(mount)))
        .max_by_key(|(mount, _)| mount.as_os_str().len());
    if let Some((_, available_bytes)) = best_match
        && *available_bytes < required_bytes
    {
        return Err(BackendError::InsufficientDiskSpace {
            available_bytes: *available_bytes,
            required_bytes,
        });
    }
    Ok(())
}

#[cfg(not(target_family = "wasm"))]
fn ensure_disk_space(
    destination_dir: &Path,
    expected_bytes: Option<u64>,
    resume_bytes: u64,
) -> Result<(), BackendError> {
    let Some(expected) = expected_bytes else {
        return Ok(());
    };
    let remaining_bytes = expected.saturating_sub(resume_bytes);
    let resolved = std::fs::canonicalize(destination_dir)
        .unwrap_or_else(|_| std::path::absolute(destination_dir).unwrap_or_else(|_| destination_dir.to_path_buf()));
    let disks = sysinfo::Disks::new_with_refreshed_list();
    let mounts: Vec<(&Path, u64)> =
        disks.list().iter().map(|disk| (disk.mount_point(), disk.available_space())).collect();
    check_disk_space_against(&resolved, &mounts, remaining_bytes)
}

#[cfg_attr(not(target_family = "wasm"), async_trait::async_trait)]
#[cfg_attr(target_family = "wasm", async_trait::async_trait(?Send))]
impl Backend for UniversalBackend {
    fn name(&self) -> &'static str {
        "universal"
    }

    fn resume_artifact_extension(&self) -> &'static str {
        "part"
    }

    async fn start(
        &self,
        config: Arc<DownloadConfig>,
        generation: DownloadGeneration,
        events: BackendEventSender,
    ) -> Result<Box<dyn ActiveTask>, BackendError> {
        if let Some(parent) = config.destination.parent() {
            fs::asyn::create_dir_all(parent).await?;
            #[cfg(not(target_family = "wasm"))]
            {
                let resume_bytes = self.read_resume_progress(&config.resume_artifact_path).await;
                ensure_disk_space(parent, config.expected_bytes, resume_bytes)?;
            }
        }
        let (pause_sender, pause_receiver) = tokio_watch_channel(false);
        let (completion_sender, completion_receiver) = tokio_oneshot_channel();
        let stream =
            UniversalStream::new(self.client.clone(), config, generation, events, pause_receiver, completion_sender);
        let task_handle = self.runtime_handle.spawn(stream.run());
        Ok(Box::new(UniversalActiveTask::new(task_handle, pause_sender, completion_receiver)))
    }

    async fn read_resume_progress(
        &self,
        resume_artifact_path: &Path,
    ) -> u64 {
        fs::asyn::file_length(resume_artifact_path).await.unwrap_or(0)
    }

    async fn has_pending_task(
        &self,
        _config: &DownloadConfig,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    async fn attach_pending_task(
        &self,
        _config: Arc<DownloadConfig>,
        _generation: DownloadGeneration,
        _events: BackendEventSender,
    ) -> Result<Option<Box<dyn ActiveTask>>, BackendError> {
        Ok(None)
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use std::path::Path;

    use crate::backends::{BackendError, universal::universal_backend::check_disk_space_against};

    #[test]
    fn disk_space_check_selects_most_specific_mount_and_enforces_headroom() {
        let target = Path::new("/data/models/qwen");
        let mounts = [(Path::new("/"), 100 * 1024 * 1024 * 1024_u64), (Path::new("/data"), 600 * 1024 * 1024_u64)];
        assert!(check_disk_space_against(target, &mounts, 80 * 1024 * 1024).is_ok());
        let err = check_disk_space_against(target, &mounts, 200 * 1024 * 1024).unwrap_err();
        assert!(matches!(
            err,
            BackendError::InsufficientDiskSpace {
                available_bytes: 629_145_600,
                required_bytes: _,
            }
        ));
    }

    #[test]
    fn disk_space_check_handles_unmatched_mounts_gracefully() {
        let target = Path::new("/unlisted/models");
        let mounts = [(Path::new("/other"), 1024_u64)];
        assert!(check_disk_space_against(target, &mounts, 10_000_000_000).is_ok());
    }
}
