use std::{
    collections::{HashMap, HashSet},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use download_manager::{
    DestinationLock, DownloadManager, DownloadPhase, DownloadState, DownloadTask, DownloadTaskRequest,
};
use kiban::{fs, rt::RuntimeHandle};
use shoji::types::{
    basic::File,
    model::{Model, ModelAccessibility, ModelIdentifier, ModelSource},
};
use tokio::sync::{
    Mutex as TokioMutex,
    broadcast::{Sender as TokioBroadcastSender, channel as tokio_broadcast_channel},
};
use tokio_stream::wrappers::BroadcastStream;

use crate::{
    helpers::same_origin,
    storage::{
        Config, StorageError,
        model_tasks::{ModelTask, ModelTasks},
    },
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DownloadIntent {
    Active,
    Paused,
}

pub struct Storage {
    config: Config,
    download_manager: Option<Arc<DownloadManager>>,
    tasks: TokioMutex<ModelTasks>,
    intents: TokioMutex<HashMap<ModelIdentifier, DownloadIntent>>,
    os_suspended: TokioMutex<HashSet<ModelIdentifier>>,
    seq: Arc<AtomicU64>,
    refresh_lock: TokioMutex<()>,
    events: TokioBroadcastSender<(ModelIdentifier, DownloadState)>,
}

impl Storage {
    pub async fn new(
        runtime_handle: RuntimeHandle,
        config: Config,
    ) -> Result<Self, StorageError> {
        let download_manager = if let Some(path) = &config.base_path {
            fs::asyn::create_dir_all(path).await.map_err(|_| StorageError::UnableToCreateDirectory {
                path: path.display().to_string(),
            })?;
            Some(Arc::new(DownloadManager::new(config.download_manager_type, runtime_handle)))
        } else {
            None
        };
        let (events, _) = tokio_broadcast_channel(256);
        Ok(Self {
            download_manager,
            config,
            tasks: TokioMutex::new(ModelTasks::new()),
            intents: TokioMutex::new(HashMap::new()),
            os_suspended: TokioMutex::new(HashSet::new()),
            seq: Arc::new(AtomicU64::new(0)),
            refresh_lock: TokioMutex::new(()),
            events,
        })
    }

    pub fn current_seq(&self) -> u64 {
        self.seq.load(Ordering::SeqCst)
    }

    pub async fn intent(
        &self,
        identifier: &ModelIdentifier,
    ) -> DownloadIntent {
        if let Some(intent) = self.intents.lock().await.get(identifier).copied() {
            return intent;
        }
        if let Some(task) = self.tasks.lock().await.get(identifier)
            && matches!(task.state().phase, DownloadPhase::Downloading {})
        {
            return DownloadIntent::Active;
        }
        DownloadIntent::Paused
    }

    pub fn cache_model_path(
        &self,
        model: &Model,
    ) -> Option<PathBuf> {
        let checkpoint_version = model.checkpoint_version()?;
        let id = model.cache_identifier();
        if !single_component(&id) || !single_component(&checkpoint_version) {
            return None;
        }
        Some(self.models_path()?.join(id).join(checkpoint_version))
    }

    pub async fn refresh(
        &self,
        models: &[Model],
        complete: bool,
    ) -> Result<(), StorageError> {
        let Some(manager) = &self.download_manager else {
            return Ok(());
        };
        let _refresh = self.refresh_lock.lock().await;
        let mut requests = HashMap::new();
        for model in models {
            let ModelAccessibility::OnDevice {
                source: ModelSource::Registry {
                    files,
                    ..
                },
            } = &model.accessibility
            else {
                continue;
            };
            let total_bytes = files.iter().map(|file| file.size.max(0)).fold(0_i64, i64::saturating_add);
            requests.entry(model.identifier.clone()).or_insert_with(|| (self.request(model, files), total_bytes));
        }
        let mut tasks = self.tasks.lock().await;
        let mut keep_paths: Vec<PathBuf> = requests
            .values()
            .filter_map(|(request, _)| request.as_ref().ok().map(|request| request.destination.clone()))
            .collect();
        let can_clean = complete && !keep_paths.is_empty();
        keep_paths.extend(
            tasks
                .values()
                .filter(|task| task.state().phase.is_in_progress())
                .filter_map(|task| task.request.as_ref().ok().map(|request| request.destination.clone())),
        );
        if complete {
            tasks.retain(|identifier, _| requests.contains_key(identifier));
        }
        for (identifier, (mut request, total_bytes)) in requests {
            if tasks.get(&identifier).is_some_and(|task| task.request == request) {
                continue;
            }
            if let Ok(group) = &request
                && let Err(error) = self.prepare_checkpoint(&group.destination, false).await
            {
                request = Err(error);
            }
            let previous = tasks.remove(&identifier);
            tasks.insert(
                identifier.clone(),
                Arc::new(ModelTask::new(
                    identifier,
                    request,
                    total_bytes,
                    Arc::clone(manager),
                    self.events.clone(),
                    Arc::clone(&self.seq),
                    previous,
                )),
            );
        }
        drop(tasks);
        if can_clean {
            self.remove_obsolete_checkpoints(&keep_paths).await;
        }
        Ok(())
    }

    async fn remove_obsolete_checkpoints(
        &self,
        keep_paths: &[PathBuf],
    ) {
        let Some(root) = self.models_path() else {
            return;
        };
        let Some(base) = self.config.base_path.as_ref() else {
            return;
        };
        if check_managed_path(base, &root).await.is_err() {
            return;
        }
        for model_path in fs::asyn::read_dir(root).await.unwrap_or_default() {
            if !fs::asyn::is_dir_no_follow(&model_path).await {
                continue;
            }
            for path in fs::asyn::read_dir(&model_path).await.unwrap_or_default() {
                if keep_paths.contains(&path)
                    || !fs::asyn::is_dir_no_follow(&path).await
                    || !fs::asyn::is_file(path.join(MANAGED_CHECKPOINT)).await
                    || DestinationLock::held_within(&path).await
                {
                    continue;
                }
                if let Err(error) = fs::asyn::remove_dir_all(&path).await {
                    tracing::warn!(?error, path = %path.display(), "failed to remove obsolete checkpoint");
                }
            }
        }
    }

    pub fn subscribe(&self) -> BroadcastStream<(ModelIdentifier, DownloadState)> {
        BroadcastStream::new(self.events.subscribe())
    }

    pub async fn state(
        &self,
        identifier: &ModelIdentifier,
    ) -> Result<DownloadState, StorageError> {
        Ok(self.entry(identifier).await?.state())
    }

    pub async fn ready_state(
        &self,
        identifier: &ModelIdentifier,
    ) -> Result<DownloadState, StorageError> {
        Ok(self.model(identifier).await?.state())
    }

    pub async fn refresh_state(
        &self,
        identifier: &ModelIdentifier,
    ) -> Result<DownloadState, StorageError> {
        let _refresh = self.refresh_lock.lock().await;
        {
            let mut tasks = self.tasks.lock().await;
            let task = tasks.get(identifier).ok_or_else(|| StorageError::ModelNotFound {
                identifier: identifier.clone(),
            })?;
            if !task.state().is_in_progress() {
                if let Ok(request) = &task.request {
                    self.prepare_checkpoint(&request.destination, false).await?;
                }
                if let Ok(native) = task.ready().await {
                    native.pause().await?;
                }
                let replacement = Arc::new(ModelTask::new(
                    identifier.clone(),
                    task.request.clone(),
                    task.state().total_bytes,
                    Arc::clone(self.manager()?),
                    self.events.clone(),
                    Arc::clone(&self.seq),
                    Some(Arc::clone(task)),
                ));
                tasks.insert(identifier.clone(), replacement);
            }
        }
        self.ready_state(identifier).await
    }

    pub async fn states(&self) -> HashMap<ModelIdentifier, DownloadState> {
        self.tasks.lock().await.iter().map(|(identifier, task)| (identifier.clone(), task.state())).collect()
    }

    pub async fn download(
        &self,
        identifier: &ModelIdentifier,
    ) -> Result<(), StorageError> {
        self.seq.fetch_add(1, Ordering::SeqCst);
        self.intents.lock().await.insert(identifier.clone(), DownloadIntent::Active);
        self.os_suspended.lock().await.remove(identifier);
        {
            let mut tasks = self.tasks.lock().await;
            if let Some(task) = tasks.get(identifier)
                && task.failed()
            {
                if let Ok(request) = &task.request {
                    self.prepare_checkpoint(&request.destination, false).await?;
                }
                let replacement = Arc::new(ModelTask::new(
                    identifier.clone(),
                    task.request.clone(),
                    task.state().total_bytes,
                    Arc::clone(self.manager()?),
                    self.events.clone(),
                    Arc::clone(&self.seq),
                    Some(Arc::clone(task)),
                ));
                tasks.insert(identifier.clone(), replacement);
            }
        }
        let task = self.model(identifier).await?;
        self.prepare_checkpoint(&task.request().destination, true).await?;
        Ok(task.download().await?)
    }

    pub async fn pause(
        &self,
        identifier: &ModelIdentifier,
    ) -> Result<(), StorageError> {
        self.seq.fetch_add(1, Ordering::SeqCst);
        self.intents.lock().await.insert(identifier.clone(), DownloadIntent::Paused);
        self.os_suspended.lock().await.remove(identifier);
        Ok(self.model(identifier).await?.pause().await?)
    }

    pub async fn suspend_all_for_os(&self) -> Result<Vec<ModelIdentifier>, StorageError> {
        let entries: Vec<(ModelIdentifier, Arc<ModelTask>)> = {
            let tasks = self.tasks.lock().await;
            tasks.iter().map(|(id, task)| (id.clone(), Arc::clone(task))).collect()
        };
        let active_intents = self.intents.lock().await.clone();
        let mut suspended = Vec::new();
        for (identifier, task) in entries {
            let in_progress = task.state().is_in_progress();
            let marked_active = active_intents.get(&identifier) == Some(&DownloadIntent::Active);
            if !in_progress && !marked_active {
                continue;
            }
            self.intents.lock().await.entry(identifier.clone()).or_insert(DownloadIntent::Active);
            if let Ok(ready) = task.ready().await {
                ready.pause().await?;
            }
            self.os_suspended.lock().await.insert(identifier.clone());
            self.seq.fetch_add(1, Ordering::SeqCst);
            suspended.push(identifier);
        }
        Ok(suspended)
    }

    pub async fn resume_os_suspended(&self) -> Result<(), StorageError> {
        let suspended: Vec<ModelIdentifier> = self.os_suspended.lock().await.drain().collect();
        for identifier in suspended {
            let still_active = self.intents.lock().await.get(&identifier) == Some(&DownloadIntent::Active);
            let exists = self.tasks.lock().await.contains_key(&identifier);
            if still_active && exists {
                self.download(&identifier).await?;
            }
        }
        Ok(())
    }

    pub async fn delete(
        &self,
        identifier: &ModelIdentifier,
    ) -> Result<(), StorageError> {
        self.seq.fetch_add(1, Ordering::SeqCst);
        self.intents.lock().await.remove(identifier);
        self.os_suspended.lock().await.remove(identifier);
        let task = self.model(identifier).await?;
        self.prepare_checkpoint(&task.request().destination, false).await?;
        Ok(task.delete().await?)
    }

    async fn model(
        &self,
        identifier: &ModelIdentifier,
    ) -> Result<Arc<DownloadTask>, StorageError> {
        self.entry(identifier).await?.ready().await
    }

    async fn entry(
        &self,
        identifier: &ModelIdentifier,
    ) -> Result<Arc<ModelTask>, StorageError> {
        self.manager()?;
        self.tasks.lock().await.get(identifier).cloned().ok_or_else(|| StorageError::ModelNotFound {
            identifier: identifier.clone(),
        })
    }

    async fn prepare_checkpoint(
        &self,
        path: &Path,
        create: bool,
    ) -> Result<(), StorageError> {
        let base = self.config.base_path.as_ref().ok_or(StorageError::Disabled {})?;
        check_managed_path(base, path).await?;
        if create {
            fs::asyn::create_dir_all(path).await.map_err(|_| StorageError::UnableToCreateDirectory {
                path: path.display().to_string(),
            })?;
        } else if !fs::asyn::is_dir_no_follow(path).await {
            return Ok(());
        }
        #[cfg(not(target_family = "wasm"))]
        {
            // Reconciliation opens lock and resume files as well as the catalog's destination files.
            let mut directories = vec![path.to_path_buf()];
            while let Some(dir) = directories.pop() {
                for entry in fs::asyn::read_dir(dir).await.map_err(storage_io)? {
                    let metadata = tokio::fs::symlink_metadata(&entry).await.map_err(storage_io)?;
                    if metadata.is_symlink() {
                        return Err(link_error(&entry));
                    }
                    if metadata.is_dir() {
                        directories.push(entry);
                    }
                }
            }
        }
        mark_managed(path).await
    }

    fn manager(&self) -> Result<&Arc<DownloadManager>, StorageError> {
        self.download_manager.as_ref().ok_or(StorageError::Disabled {})
    }

    fn models_path(&self) -> Option<PathBuf> {
        Some(self.config.base_path.as_ref()?.join("models").join("mirai"))
    }

    fn request(
        &self,
        model: &Model,
        files: &[File],
    ) -> Result<DownloadTaskRequest, StorageError> {
        let cache_path = self.cache_model_path(model).ok_or_else(|| StorageError::UnsupportedModel {
            identifier: model.identifier.clone(),
        })?;
        if files.iter().any(|file| {
            file.name.contains(['\\', ':'])
                || file.name.split('/').any(|s| !single_component(s) || s == MANAGED_CHECKPOINT)
        }) {
            return Err(StorageError::UnsupportedModel {
                identifier: model.identifier.clone(),
            });
        }
        let subrequests = files
            .iter()
            .map(|file| {
                // Other origins reject a foreign bearer token: the Mirai CDN answers 401 to one.
                let bearer_token = self
                    .config
                    .huggingface_api_key
                    .clone()
                    .filter(|_| same_origin(&file.url, &self.config.huggingface_url));
                DownloadTaskRequest::file()
                    .destination(&file.name)
                    .source_url(&file.url)
                    .maybe_bearer_token(bearer_token)
                    .maybe_expected_bytes(u64::try_from(file.size).ok())
                    .build()
            })
            .collect();
        Ok(DownloadTaskRequest::group().destination(cache_path).subrequests(subrequests).build())
    }
}

const MANAGED_CHECKPOINT: &str = ".mirai-managed";

fn single_component(value: &str) -> bool {
    Path::new(value).file_name().is_some_and(|name| name == value)
}

async fn mark_managed(path: &Path) -> Result<(), StorageError> {
    match fs::asyn::write_with_sync_all(path.join(MANAGED_CHECKPOINT), []).await {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => Ok(()),
        Err(error) => Err(storage_io(error)),
    }
}

fn storage_io(error: std::io::Error) -> StorageError {
    StorageError::DownloadManager {
        message: error.to_string(),
    }
}

#[cfg(not(target_family = "wasm"))]
fn link_error(path: &Path) -> StorageError {
    StorageError::DownloadManager {
        message: format!("Symbolic link in managed model storage: {}", path.display()),
    }
}

async fn check_managed_path(
    base: &Path,
    path: &Path,
) -> Result<(), StorageError> {
    #[cfg(not(target_family = "wasm"))]
    {
        let mut current = base.to_path_buf();
        for component in path.strip_prefix(base).expect("managed path was built under the configured root") {
            current.push(component);
            match tokio::fs::symlink_metadata(&current).await {
                Ok(metadata) if metadata.is_symlink() => return Err(link_error(&current)),
                Ok(_) => {},
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => break,
                Err(error) => return Err(storage_io(error)),
            }
        }
    }
    #[cfg(target_family = "wasm")]
    let _ = (base, path);
    Ok(())
}
