use std::{
    collections::HashMap,
    net::IpAddr,
    path::Path,
    sync::{Arc, Mutex, PoisonError, Weak},
};

use kiban::rt::RuntimeHandle;
use reqwest::Url;
use tokio::sync::{Mutex as TokioMutex, watch::Receiver as TokioWatchReceiver};
use uuid::Uuid;

use crate::{
    DownloadError, DownloadId, DownloadManagerType, DownloadState, DownloadTask, DownloadTaskKind, DownloadTaskRequest,
    GroupDownloadTask,
    backends::{Backend, UniversalBackend},
    file_download::{DownloadConfig, FileDownloadWorker},
    locks::LockOwner,
};

pub struct DownloadManager {
    owner: LockOwner,
    backend: Arc<dyn Backend>,
    tasks: Mutex<HashMap<DownloadId, Weak<DownloadTask>>>,
    live_states: Mutex<HashMap<DownloadId, TokioWatchReceiver<DownloadState>>>,
    construction_locks: Mutex<HashMap<DownloadId, Arc<TokioMutex<()>>>>,
}

impl DownloadManager {
    pub fn new(
        kind: DownloadManagerType,
        runtime_handle: RuntimeHandle,
    ) -> Self {
        let backend: Arc<dyn Backend> = match kind {
            #[cfg(target_vendor = "apple")]
            DownloadManagerType::Native => Arc::new(crate::backends::AppleBackend::new(runtime_handle)),
            DownloadManagerType::Universal => Arc::new(UniversalBackend::new(runtime_handle)),
        };
        #[cfg(target_vendor = "apple")]
        let bundle_id = crate::backends::AppleBackend::background_bundle_identifier();
        #[cfg(not(target_vendor = "apple"))]
        let bundle_id = String::new();
        let manager_id = if bundle_id.is_empty() {
            format!("mirai.{}", backend.name())
        } else {
            format!("{bundle_id}.mirai.{}", backend.name())
        };
        tracing::debug!(%manager_id, "download manager created");
        Self {
            owner: LockOwner {
                manager_id,
                instance_id: Uuid::new_v4(),
            },
            backend,
            tasks: Mutex::default(),
            live_states: Mutex::default(),
            construction_locks: Mutex::default(),
        }
    }

    pub async fn download_task(
        &self,
        request: DownloadTaskRequest,
    ) -> Result<Arc<DownloadTask>, DownloadError> {
        self.task(request, &[]).await
    }

    /// Bytes a paused or interrupted download of `destination` has already fetched.
    /// Reads the resume artifact without creating a task or taking any lock.
    pub async fn resume_progress(
        &self,
        destination: &Path,
    ) -> u64 {
        self.backend.read_resume_progress(&self.backend.resume_artifact_path(destination)).await
    }

    async fn task(
        &self,
        request: DownloadTaskRequest,
        ancestors: &[DownloadId],
    ) -> Result<Arc<DownloadTask>, DownloadError> {
        let download_id = request.download_id();
        if ancestors.contains(&download_id) {
            return Err(DownloadError::ConflictingConfig(request.destination.display().to_string()));
        }
        if let Some(cached) = self.cached(download_id, &request) {
            return cached;
        }
        let construction_lock = self
            .construction_locks
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .entry(download_id)
            .or_default()
            .clone();
        let _construction_guard = construction_lock.lock().await;
        if let Some(cached) = self.cached(download_id, &request) {
            return cached;
        }
        let stopping = self.live_states.lock().unwrap_or_else(PoisonError::into_inner).get(&download_id).cloned();
        if let Some(mut live_state) = stopping {
            while live_state.changed().await.is_ok() {}
        }
        let task = Arc::new(self.build(&request, ancestors).await?);
        {
            let mut tasks = self.tasks.lock().unwrap_or_else(PoisonError::into_inner);
            tasks.retain(|_, task| task.strong_count() > 0);
            tasks.insert(download_id, Arc::downgrade(&task));
        }
        if let DownloadTask::File(file) = &*task {
            let mut live_states = self.live_states.lock().unwrap_or_else(PoisonError::into_inner);
            live_states.retain(|_, live_state| live_state.has_changed().is_ok());
            live_states.insert(download_id, file.live_state());
        }
        self.construction_locks
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .retain(|_, lock| Arc::strong_count(lock) > 1);
        Ok(task)
    }

    fn cached(
        &self,
        download_id: DownloadId,
        request: &DownloadTaskRequest,
    ) -> Option<Result<Arc<DownloadTask>, DownloadError>> {
        let task = self.tasks.lock().unwrap_or_else(PoisonError::into_inner).get(&download_id)?.upgrade()?;
        Some(if task.request() == request {
            Ok(task)
        } else {
            Err(DownloadError::ConflictingConfig(request.destination.display().to_string()))
        })
    }

    async fn build(
        &self,
        request: &DownloadTaskRequest,
        ancestors: &[DownloadId],
    ) -> Result<DownloadTask, DownloadError> {
        match &request.kind {
            DownloadTaskKind::File {
                source_url,
                bearer_token,
                expected_bytes,
            } => {
                if bearer_token.is_some() && !carries_token_securely(source_url) {
                    return Err(DownloadError::InsecureRequest(source_url.clone()));
                }
                let config = Arc::new(DownloadConfig {
                    download_id: request.download_id(),
                    source_url: source_url.clone(),
                    bearer_token: bearer_token.clone(),
                    destination: request.destination.clone(),
                    resume_artifact_path: self.backend.resume_artifact_path(&request.destination),
                    expected_bytes: *expected_bytes,
                    owner: self.owner.clone(),
                });
                let (state, attach_lock) = self.backend.reconcile(&config).await?;
                tracing::debug!(
                    download_id = %config.download_id,
                    phase = ?state.phase,
                    "startup reconciled"
                );
                let task =
                    FileDownloadWorker::spawn(Arc::clone(&self.backend), request.clone(), config, state, attach_lock)
                        .await?;
                Ok(DownloadTask::File(task))
            },
            DownloadTaskKind::Group(subrequests) => {
                let ancestors = [ancestors, &[request.download_id()][..]].concat();
                let mut children = Vec::with_capacity(subrequests.len());
                for subrequest in subrequests {
                    children.push(Box::pin(self.task(subrequest.clone(), &ancestors)).await?);
                }
                Ok(DownloadTask::Group(GroupDownloadTask::new(request.clone(), children)))
            },
        }
    }
}

fn carries_token_securely(source_url: &str) -> bool {
    Url::parse(source_url).is_ok_and(|url| {
        url.scheme() == "https"
            || url.host_str().is_some_and(|host| {
                host.eq_ignore_ascii_case("localhost")
                    || host.trim_matches(['[', ']']).parse::<IpAddr>().is_ok_and(|address| address.is_loopback())
            })
    })
}
