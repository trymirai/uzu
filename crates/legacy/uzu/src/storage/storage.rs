use std::{
    collections::{HashMap, HashSet},
    io,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, PoisonError},
};

use download_manager::DownloadManager;
use futures::future::join_all;
use kiban::{
    fs::{FileLock, FileLockMode, asyn as fs},
    rt::RuntimeHandle,
};
use shoji::types::model::{Checkpoint, Model, ModelIdentifier, RegistryProvider};
use tokio::sync::{broadcast, watch};
use tokio_stream::wrappers::BroadcastStream;
use tokio_util::sync::CancellationToken;

use super::{
    Config, DownloadPhase, DownloadState, StorageError, StorageMode,
    directory::Directory,
    download,
    entry::{Entry, Operation, OperationKind, Outcome, Revision},
    hub::Hub,
    in_place,
    layout::Layout,
    manifest::Manifest,
    record::Record,
    store::Store,
    verify,
};

/// Models downloaded from the hub and kept under the base directory.
pub struct Storage {
    shared: Arc<Shared>,
}

/// Where the checkouts are, which is what the [`StorageMode`] decides.
enum Checkouts {
    /// One per repository, in a models directory.
    InPlace(PathBuf),
    /// One per commit, in a store.
    Stored(Store),
}

pub(super) struct Shared {
    pub hub: Hub,
    pub transfers: DownloadManager,
    /// Kept by everything that uses what is in the directory, for as long as it does.
    directory: Arc<Directory>,
    checkouts: Checkouts,
    /// A commit never changes, so its file list is asked for once.
    manifests: Mutex<HashMap<(RegistryProvider, Revision), Arc<Manifest>>>,
    /// Revisions the hub would not list when their state was read. Reading a state is frequent
    /// and must stay quick, so it does not ask again; a download does.
    unlisted: Mutex<HashSet<(RegistryProvider, Revision)>>,
    entries: Mutex<HashMap<Revision, Arc<Entry>>>,
    events: broadcast::Sender<(ModelIdentifier, DownloadState)>,
}

impl Storage {
    /// Claims the base directory, which has to be in a format this engine can use.
    pub async fn new(
        runtime_handle: RuntimeHandle,
        config: Config,
    ) -> Result<Self, StorageError> {
        if cfg!(target_family = "wasm") && config.mode == StorageMode::ContentAddressed {
            return Err(StorageError::UnsupportedMode {});
        }
        let hub = Hub::new(&config.huggingface_url, config.huggingface_api_key, &config.modelscope_url).map_err(
            |message| StorageError::Io {
                message,
            },
        )?;
        let mode = config.mode;
        let directory = Directory::open(config.base_path, async |path: &Path| {
            // Format 0 keeps every model in place. An engine that keeps models in a store finds
            // them there from now on, and engines of that format still find them where they were.
            if mode == StorageMode::ContentAddressed {
                in_place::adopt(&path.join("models"), &Store::new(&path.join("store"))).await;
            }
        })
        .await?;
        let directory = Arc::new(directory);
        let models_path = directory.path().join("models");
        remove_legacy_models(models_path.join("mirai"));
        let checkouts = match config.mode {
            StorageMode::InPlace => Checkouts::InPlace(models_path),
            StorageMode::ContentAddressed => Checkouts::Stored(Store::new(&directory.path().join("store"))),
        };
        Ok(Self {
            shared: Arc::new(Shared {
                hub,
                transfers: DownloadManager::new(config.download_manager_type, runtime_handle),
                directory,
                checkouts,
                manifests: Mutex::default(),
                unlisted: Mutex::default(),
                entries: Mutex::default(),
                events: broadcast::channel(256).0,
            }),
        })
    }

    /// The state of every model this storage has been asked about, as it changes.
    pub fn subscribe(&self) -> BroadcastStream<(ModelIdentifier, DownloadState)> {
        BroadcastStream::new(self.shared.events.subscribe())
    }

    /// What is on disk for the model, or what the operation running on it reports.
    pub async fn state(
        &self,
        model: &Model,
    ) -> Result<DownloadState, StorageError> {
        let (entry, provider) = self.shared.entry(model).await?;
        if entry.running().is_none() {
            entry.publish_if_idle(self.shared.idle_state(&entry, provider).await);
        }
        Ok(entry.state())
    }

    /// The model's state now and whenever it changes.
    pub async fn watch(
        &self,
        model: &Model,
    ) -> Result<watch::Receiver<DownloadState>, StorageError> {
        Ok(self.shared.entry(model).await?.0.watch())
    }

    /// Starts downloading the model, or continues where an earlier attempt stopped.
    pub async fn start(
        &self,
        model: &Model,
    ) -> Result<(), StorageError> {
        self.begin(model, OperationKind::Download).await.map(drop)
    }

    /// Downloads the model and returns once it is in place.
    pub async fn download(
        &self,
        model: &Model,
    ) -> Result<(), StorageError> {
        finished(self.begin(model, OperationKind::Download).await?).await
    }

    /// Stops whatever is being done to the model. Downloaded data is kept.
    pub async fn stop(
        &self,
        model: &Model,
    ) -> Result<(), StorageError> {
        let (entry, _) = self.shared.entry(model).await?;
        let _control = entry.control.lock().await;
        entry.stop().await;
        Ok(())
    }

    /// Stops whatever is being done to any model, and returns once every download has saved what
    /// it fetched and let go of its files.
    pub async fn stop_all(&self) {
        let entries = self.shared.entries().values().cloned().collect::<Vec<_>>();
        join_all(entries.iter().map(|entry| async {
            let _control = entry.control.lock().await;
            entry.stop().await;
        }))
        .await;
    }

    /// Removes the model's checkout, once nothing else is using it.
    pub async fn delete(
        &self,
        model: &Model,
    ) -> Result<(), StorageError> {
        finished(self.begin(model, OperationKind::Delete).await?).await
    }

    /// The downloaded model, kept in place for as long as the returned checkpoint is alive.
    pub async fn checkout(
        &self,
        model: &Model,
    ) -> Result<Checkpoint, StorageError> {
        let (entry, _) = self.shared.entry(model).await?;
        let not_downloaded = || StorageError::NotDownloaded {
            identifier: model.identifier.clone(),
        };
        // Asked before locking, so that a model that is not there does not wait for whoever is fetching it.
        if !entry.is_downloaded().await {
            return Err(not_downloaded());
        }
        let _store = self.shared.enter_store().await?;
        let lock = FileLock::acquire(&entry.layout.lock, FileLockMode::Shared).await?;
        if !entry.is_downloaded().await {
            return Err(not_downloaded());
        }
        Ok(self.shared.checkpoint(&entry, lock).await)
    }

    /// [`checkout`](Self::checkout) that gives up instead of waiting for another user of the model.
    pub async fn try_checkout(
        &self,
        model: &Model,
    ) -> Option<Checkpoint> {
        let (entry, _) = self.shared.entry(model).await.ok()?;
        if !entry.is_downloaded().await {
            return None;
        }
        let _store = match &self.shared.checkouts {
            Checkouts::InPlace(_) => None,
            Checkouts::Stored(store) => Some(store.try_enter().await.ok()??),
        };
        let lock = FileLock::try_acquire_with(&entry.layout.lock, FileLockMode::Shared).await.ok()??;
        if !entry.is_downloaded().await {
            return None;
        }
        Some(self.shared.checkpoint(&entry, lock).await)
    }

    /// Reads every file of the model's checkout and compares it with the hash the hub listed
    /// it with. Files that do not match leave the checkout, and their paths are returned: the
    /// model is then no longer downloaded, and a download fetches those files again.
    pub async fn verify(
        &self,
        model: &Model,
    ) -> Result<Vec<String>, StorageError> {
        let (entry, provider) = self.shared.entry(model).await?;
        let discarded = verify::verify(&self.shared, &entry).await?;
        if !discarded.is_empty() {
            entry.publish_if_idle(self.shared.idle_state(&entry, provider).await);
        }
        Ok(discarded)
    }

    /// Tells a store which models the engine lists. Listing a model is a use of its checkout,
    /// whether or not the engine ever loads it.
    ///
    /// The store then drops the checkouts that nothing has used for [`RETENTION`](super::RETENTION):
    /// commits that only other engines list, once those engines have stopped coming back.
    pub async fn retain(
        &self,
        listed: &[Model],
    ) {
        let Checkouts::Stored(store) = &self.shared.checkouts else {
            return;
        };
        let listed = listed.iter().filter_map(|model| store.layout(&Revision::of(model).ok()?.0));
        let listed = listed.collect::<Vec<_>>();
        for layout in &listed {
            store.mark_used(layout).await;
        }
        let listed = listed.into_iter().map(|layout| layout.record).collect::<HashSet<_>>();
        if let Err(error) = store.prune(Some(&listed)).await {
            tracing::warn!(%error, "unable to remove unused models");
        }
    }

    async fn begin(
        &self,
        model: &Model,
        kind: OperationKind,
    ) -> Result<Outcome, StorageError> {
        let (entry, provider) = self.shared.entry(model).await?;
        let _control = entry.control.lock().await;
        if let Some((running, outcome)) = entry.running()
            && running == kind
        {
            return Ok(outcome);
        }
        entry.stop().await;
        if kind == OperationKind::Download && entry.is_downloaded().await {
            entry.publish_if_idle(self.shared.idle_state(&entry, provider).await);
            return Ok(watch::channel(Some(Ok(()))).1);
        }
        Ok(Shared::run(&self.shared, &entry, provider, kind))
    }
}

impl Drop for Storage {
    fn drop(&mut self) {
        for entry in self.shared.entries().values() {
            entry.cancel();
        }
    }
}

impl Shared {
    /// The file list of a revision: from the record of a checkout that is at it, else from the hub.
    pub async fn manifest(
        &self,
        provider: RegistryProvider,
        revision: &Revision,
        record: Option<&Record>,
    ) -> Result<Arc<Manifest>, StorageError> {
        if let Some(manifest) = self.known_manifest(provider, revision, record) {
            return Ok(manifest);
        }
        let manifest =
            self.hub.manifest(provider, &revision.repository, &revision.commit).await.map_err(|message| {
                StorageError::UnableToListFiles {
                    identifier: revision.repository.clone(),
                    message,
                }
            })?;
        Ok(self.manifests().entry((provider, revision.clone())).or_insert_with(|| Arc::new(manifest)).clone())
    }

    /// The file list of a revision, when no request is needed for it.
    fn known_manifest(
        &self,
        provider: RegistryProvider,
        revision: &Revision,
        record: Option<&Record>,
    ) -> Option<Arc<Manifest>> {
        let mut manifests = self.manifests();
        if let Some(manifest) = manifests.get(&(provider, revision.clone())) {
            return Some(manifest.clone());
        }
        let record = record.filter(|record| record.manifest.commit == revision.commit)?;
        Some(manifests.entry((provider, revision.clone())).or_insert_with(|| Arc::new(record.manifest.clone())).clone())
    }

    async fn entry(
        &self,
        model: &Model,
    ) -> Result<(Arc<Entry>, RegistryProvider), StorageError> {
        let (revision, provider) = Revision::of(model)?;
        if let Some(entry) = self.entries().get(&revision) {
            return Ok((entry.clone(), provider));
        }
        let layout = self.layout(&revision).ok_or_else(|| StorageError::UnsupportedModel {
            identifier: model.identifier.clone(),
        })?;
        let state = self.disk_state(&revision, provider, &layout).await;
        let entry = Arc::new(Entry::new(revision.clone(), layout, state, self.events.clone()));
        Ok((self.entries().entry(revision).or_insert(entry).clone(), provider))
    }

    fn run(
        shared: &Arc<Self>,
        entry: &Arc<Entry>,
        provider: RegistryProvider,
        kind: OperationKind,
    ) -> Outcome {
        let cancel = CancellationToken::new();
        let (finish, outcome) = watch::channel(None);
        entry.run(|| {
            if kind == OperationKind::Download {
                entry.publish_phase(DownloadPhase::Downloading {});
            }
            kiban::rt::spawn({
                let (shared, entry, cancel) = (shared.clone(), entry.clone(), cancel.clone());
                async move {
                    let result = match kind {
                        OperationKind::Download => download::download(&shared, &entry, provider, &cancel).await,
                        OperationKind::Delete => download::delete(&shared, &entry, &cancel).await,
                    };
                    shared.tidy().await;
                    match &result {
                        Ok(()) | Err(StorageError::Stopped {}) => {},
                        Err(error) => {
                            tracing::warn!(%error, model = %entry.revision.repository, ?kind, "model operation failed");
                            entry.fail(error.to_string());
                        },
                    }
                    entry.publish(shared.idle_state(&entry, provider).await);
                    finish.send_replace(Some(result));
                }
            });
            Operation {
                kind,
                cancel,
                outcome: outcome.clone(),
            }
        });
        outcome
    }

    /// The state of an entry nothing is being done to: what is on disk, and how the last attempt ended.
    async fn idle_state(
        &self,
        entry: &Entry,
        provider: RegistryProvider,
    ) -> DownloadState {
        let state = self.disk_state(&entry.revision, provider, &entry.layout).await;
        match entry.last_failure() {
            Some(message) if !state.is_downloaded() => DownloadState {
                phase: DownloadPhase::Error {
                    message,
                },
                ..state
            },
            _ => state,
        }
    }

    /// How much of a revision is on disk. This reads the record and never changes anything.
    async fn disk_state(
        &self,
        revision: &Revision,
        provider: RegistryProvider,
        layout: &Layout,
    ) -> DownloadState {
        let record = Record::read(layout).await;
        let manifest = match self.known_manifest(provider, revision, record.as_ref()) {
            Some(manifest) => Some(manifest),
            None if self.unlisted().contains(&(provider, revision.clone())) => None,
            None => match self.manifest(provider, revision, None).await {
                Ok(manifest) => Some(manifest),
                Err(error) => {
                    tracing::warn!(%error, "model size unknown");
                    self.unlisted().insert((provider, revision.clone()));
                    None
                },
            },
        };
        let Some(manifest) = manifest else {
            return DownloadState {
                total_bytes: None,
                downloaded_bytes: 0,
                phase: DownloadPhase::NotDownloaded {},
            };
        };
        let is_downloaded =
            record.as_ref().is_some_and(|record| record.manifest.commit == revision.commit && record.is_complete());
        // A checkout at another commit already has the files that did not change between the two.
        let reachable = Record::retargeted((*manifest).clone(), record.as_ref());
        let mut downloaded_bytes = reachable.downloaded_bytes();
        // Content counts for a checkout that a download was started for, which is what a record
        // says. Without one, content that is there is another checkout's or nobody's.
        for file in reachable.missing().filter(|_| record.is_some()) {
            let content = layout.content_file(&file.hash);
            let fetched = match fs::file_length(&content).await {
                Ok(length) => length,
                Err(_) => self.transfers.resume_progress(&content).await,
            };
            downloaded_bytes += fetched.min(file.size);
        }
        DownloadState {
            total_bytes: Some(manifest.total_bytes() as i64),
            downloaded_bytes: downloaded_bytes as i64,
            phase: if is_downloaded {
                DownloadPhase::Downloaded {}
            } else {
                DownloadPhase::NotDownloaded {}
            },
        }
    }

    /// Where the checkout of a revision is. `None` for a repository that cannot be stored.
    fn layout(
        &self,
        revision: &Revision,
    ) -> Option<Layout> {
        match &self.checkouts {
            Checkouts::InPlace(models_path) => Layout::in_place(models_path, &revision.repository),
            Checkouts::Stored(store) => store.layout(revision),
        }
    }

    /// Keeps a store from being pruned for as long as the returned lock is alive. Whoever takes
    /// a lock inside a store, or adds to one, holds this while it does.
    pub async fn enter_store(&self) -> io::Result<Option<FileLock>> {
        match &self.checkouts {
            Checkouts::InPlace(_) => Ok(None),
            Checkouts::Stored(store) => store.enter().await.map(Some),
        }
    }

    /// The entry's checkout, kept in place by `lock` for as long as the checkpoint is alive.
    async fn checkpoint(
        &self,
        entry: &Entry,
        lock: FileLock,
    ) -> Checkpoint {
        if let Checkouts::Stored(store) = &self.checkouts {
            store.mark_used(&entry.layout).await;
        }
        Checkpoint::held(entry.layout.checkout.clone(), (lock, self.directory.clone()))
    }

    /// Removes from a store what an operation that ended left nothing to account for.
    async fn tidy(&self) {
        if let Checkouts::Stored(store) = &self.checkouts
            && let Err(error) = store.prune(None).await
        {
            tracing::warn!(%error, "unable to remove unused content");
        }
    }

    fn manifests(&self) -> std::sync::MutexGuard<'_, HashMap<(RegistryProvider, Revision), Arc<Manifest>>> {
        self.manifests.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn unlisted(&self) -> std::sync::MutexGuard<'_, HashSet<(RegistryProvider, Revision)>> {
        self.unlisted.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn entries(&self) -> std::sync::MutexGuard<'_, HashMap<Revision, Arc<Entry>>> {
        self.entries.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Entry {
    async fn is_downloaded(&self) -> bool {
        Record::read(&self.layout)
            .await
            .is_some_and(|record| record.manifest.commit == self.revision.commit && record.is_complete())
    }
}

async fn finished(mut outcome: Outcome) -> Result<(), StorageError> {
    match outcome.wait_for(Option::is_some).await {
        Ok(result) => result.clone().unwrap_or(Err(StorageError::Stopped {})),
        Err(_) => Err(StorageError::Stopped {}),
    }
}

/// Earlier versions kept checkouts under `models/mirai/<model>/<commit>`. Nothing reads them anymore.
fn remove_legacy_models(path: PathBuf) {
    kiban::rt::spawn(async move {
        if fs::is_dir_no_follow(&path).await
            && let Err(error) = fs::remove_dir_all(&path).await
        {
            tracing::warn!(%error, path = %path.display(), "unable to remove models stored by an earlier version");
        }
    });
}
