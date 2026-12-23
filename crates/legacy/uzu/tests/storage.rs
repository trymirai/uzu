#![cfg(not(target_family = "wasm"))]

use std::{
    io::Write,
    path::{Path, PathBuf},
    time::Duration,
};

use kiban::rt::RuntimeHandle;
use mock_registry::{Behavior, MockRegistry};
use serde_json::Value;
use tokio::time::timeout;
use uzu::{
    storage::{
        BearerToken, Config, DownloadManagerType, DownloadPhase, DownloadState, FORMAT_VERSION, RETENTION, Storage,
        StorageError, StorageMode,
    },
    types::model::{Checkpoint, Model, ModelAccessibility, ModelSource, ModelSpecialization, RegistryProvider},
};

const REPOSITORY: &str = "mock/Tiny-1B";
const CONFIG: &[u8] = b"{\"layers\": 1}";
const TOKENIZER: &[u8] = b"{\"vocabulary\": []}";

fn weights() -> Vec<u8> {
    (0..4 * 1024 * 1024).map(|index| (index % 251) as u8).collect()
}

fn model(commit: &str) -> Model {
    model_from(commit, RegistryProvider::HuggingFace)
}

fn model_from(
    commit: &str,
    provider: RegistryProvider,
) -> Model {
    Model::external(
        REPOSITORY.to_string(),
        "mirai".to_string(),
        "Mirai".to_string(),
        "uzu".to_string(),
        "Uzu".to_string(),
        "1".to_string(),
        vec![ModelSpecialization::Chat {
            supports_vision: false,
        }],
        ModelAccessibility::OnDevice {
            source: ModelSource::Registry {
                commit_hash: commit.to_string(),
                provider,
            },
        },
        None,
    )
}

/// A storage over `base`. Two of them stand for two engines, in one process or in two.
async fn storage_in(
    mode: StorageMode,
    base: &Path,
    hub_url: String,
) -> Result<Storage, StorageError> {
    let config = Config {
        base_path: base.to_path_buf(),
        mode,
        download_manager_type: DownloadManagerType::Universal,
        huggingface_url: hub_url.clone(),
        huggingface_api_key: None,
        modelscope_url: hub_url,
    };
    Storage::new(RuntimeHandle::current(), config).await
}

/// A storage that keeps one checkout per repository, in `models/`.
async fn storage(
    base: &Path,
    hub_url: String,
) -> Storage {
    storage_in(StorageMode::InPlace, base, hub_url).await.unwrap()
}

fn checkout(base: &Path) -> PathBuf {
    base.join("models").join("mock--Tiny-1B")
}

fn record(base: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(base.join("models").join("mock--Tiny-1B.json")).unwrap()).unwrap()
}

async fn wait_for(
    storage: &Storage,
    model: &Model,
    mut expected: impl FnMut(&DownloadState) -> bool,
) -> DownloadState {
    let mut states = storage.watch(model).await.unwrap();
    timeout(Duration::from_secs(30), states.wait_for(|state| expected(state)))
        .await
        .expect("timed out waiting for the download state")
        .unwrap()
        .clone()
}

fn files(directory: &Path) -> Vec<String> {
    fn visit(
        root: &Path,
        directory: &Path,
        found: &mut Vec<String>,
    ) {
        for entry in std::fs::read_dir(directory).into_iter().flatten().flatten() {
            if entry.path().is_dir() {
                visit(root, &entry.path(), found);
            } else {
                found.push(entry.path().strip_prefix(root).unwrap().to_string_lossy().replace('\\', "/"));
            }
        }
    }
    let mut found = Vec::new();
    visit(directory, directory, &mut found);
    found.sort();
    found
}

#[tokio::test(flavor = "multi_thread")]
async fn download_lays_the_repository_out_next_to_its_record() {
    let hub = MockRegistry::start().await.unwrap();
    let weights = weights();
    let commit = hub.publish(
        REPOSITORY,
        &[("config.json", CONFIG), ("assets/notes.txt", b"notes"), ("model.safetensors", &weights)],
    );
    let base = tempfile::tempdir().unwrap();
    let storage = storage(base.path(), hub.hub_url()).await;
    let model = model(&commit);
    let total_bytes = (CONFIG.len() + b"notes".len() + weights.len()) as i64;

    assert_eq!(
        storage.state(&model).await.unwrap(),
        DownloadState {
            total_bytes: Some(total_bytes),
            downloaded_bytes: 0,
            phase: DownloadPhase::NotDownloaded {},
        }
    );
    assert!(matches!(storage.checkout(&model).await, Err(StorageError::NotDownloaded { .. })));
    assert!(!base.path().join("models").exists(), "looking at a model must not write anything");

    storage.download(&model).await.unwrap();

    assert_eq!(
        storage.state(&model).await.unwrap(),
        DownloadState {
            total_bytes: Some(total_bytes),
            downloaded_bytes: total_bytes,
            phase: DownloadPhase::Downloaded {},
        }
    );
    assert_eq!(files(&checkout(base.path())), ["assets/notes.txt", "config.json", "model.safetensors"]);
    assert_eq!(std::fs::read(checkout(base.path()).join("model.safetensors")).unwrap(), weights);
    assert_eq!(std::fs::read(checkout(base.path()).join("assets").join("notes.txt")).unwrap(), b"notes");
    let record = record(base.path());
    assert_eq!(record["commit"], commit.as_str());
    assert_eq!(record["downloaded"], serde_json::json!(["assets/notes.txt", "config.json", "model.safetensors"]));
    let mut stored = std::fs::read_dir(base.path().join("models"))
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect::<Vec<_>>();
    stored.sort();
    assert_eq!(stored, ["mock--Tiny-1B", "mock--Tiny-1B.json", "mock--Tiny-1B.lock"]);

    let checkpoint: Checkpoint = storage.checkout(&model).await.unwrap();
    assert_eq!(checkpoint.path(), checkout(base.path()));
}

#[tokio::test(flavor = "multi_thread")]
async fn stopped_download_continues_from_what_it_fetched() {
    let hub = MockRegistry::start().await.unwrap();
    let weights = weights();
    let commit = hub.publish(REPOSITORY, &[("config.json", CONFIG), ("model.safetensors", &weights)]);
    let base = tempfile::tempdir().unwrap();
    let model = model(&commit);

    hub.set_behavior(Behavior::THROTTLED);
    let first = storage(base.path(), hub.hub_url()).await;
    first.start(&model).await.unwrap();
    wait_for(&first, &model, |state| state.downloaded_bytes > CONFIG.len() as i64).await;
    first.stop(&model).await.unwrap();
    let stopped = first.state(&model).await.unwrap();
    assert_eq!(stopped.phase, DownloadPhase::NotDownloaded {});
    assert!(stopped.downloaded_bytes > CONFIG.len() as i64 && stopped.downloaded_bytes < stopped.total_bytes.unwrap());
    assert_eq!(files(&checkout(base.path())), ["config.json"], "only finished files enter the checkout");
    drop(first);

    // A later run of the engine picks the download up.
    hub.set_behavior(Behavior::empty());
    let second = storage(base.path(), hub.hub_url()).await;
    assert_eq!(second.state(&model).await.unwrap(), stopped);
    second.download(&model).await.unwrap();

    assert_eq!(std::fs::read(checkout(base.path()).join("model.safetensors")).unwrap(), weights);
    assert_eq!(hub.file_requests(REPOSITORY, &commit, "config.json").len(), 1);
    let weight_requests = hub.file_requests(REPOSITORY, &commit, "model.safetensors");
    assert_eq!(weight_requests.len(), 2);
    assert_eq!(weight_requests[0].range, None);
    assert!(weight_requests[1].range.is_some(), "the second attempt must ask only for the missing bytes");
}

#[tokio::test(flavor = "multi_thread")]
async fn new_commit_fetches_only_the_files_that_changed() {
    let hub = MockRegistry::start().await.unwrap();
    let weights = weights();
    let old_commit = hub.publish(
        REPOSITORY,
        &[
            ("config.json", CONFIG),
            ("old/notes.txt", b"notes"),
            ("tokenizer.json", TOKENIZER),
            ("model.safetensors", &weights),
        ],
    );
    let new_commit = hub.publish(
        REPOSITORY,
        &[("config.json", b"{\"layers\": 2}"), ("tokenizer.json", TOKENIZER), ("model.safetensors", &weights)],
    );
    let base = tempfile::tempdir().unwrap();
    let (old, new) = (model(&old_commit), model(&new_commit));

    let old_engine = storage(base.path(), hub.hub_url()).await;
    old_engine.download(&old).await.unwrap();

    let new_engine = storage(base.path(), hub.hub_url()).await;
    let unchanged_bytes = (TOKENIZER.len() + weights.len()) as i64;
    assert_eq!(
        new_engine.state(&new).await.unwrap(),
        DownloadState {
            total_bytes: Some(unchanged_bytes + b"{\"layers\": 2}".len() as i64),
            downloaded_bytes: unchanged_bytes,
            phase: DownloadPhase::NotDownloaded {},
        }
    );
    assert!(old_engine.state(&old).await.unwrap().is_downloaded(), "looking at a model must not change it");

    new_engine.download(&new).await.unwrap();

    assert_eq!(hub.file_requests(REPOSITORY, &new_commit, "config.json").len(), 1);
    assert_eq!(hub.file_requests(REPOSITORY, &new_commit, "tokenizer.json").len(), 0);
    assert_eq!(hub.file_requests(REPOSITORY, &new_commit, "model.safetensors").len(), 0);
    assert_eq!(files(&checkout(base.path())), ["config.json", "model.safetensors", "tokenizer.json"]);
    assert_eq!(std::fs::read(checkout(base.path()).join("config.json")).unwrap(), b"{\"layers\": 2}");
    assert_eq!(record(base.path())["commit"], new_commit.as_str());

    // The checkout holds one commit: the old engine has lost its model and says so.
    assert_eq!(old_engine.state(&old).await.unwrap().phase, DownloadPhase::NotDownloaded {});
    assert!(matches!(old_engine.checkout(&old).await, Err(StorageError::NotDownloaded { .. })));
}

#[tokio::test(flavor = "multi_thread")]
async fn loaded_model_makes_another_commit_wait() {
    let hub = MockRegistry::start().await.unwrap();
    let old_commit = hub.publish(REPOSITORY, &[("config.json", CONFIG), ("tokenizer.json", TOKENIZER)]);
    let new_commit = hub.publish(REPOSITORY, &[("config.json", b"{}"), ("tokenizer.json", TOKENIZER)]);
    let base = tempfile::tempdir().unwrap();
    let (old, new) = (model(&old_commit), model(&new_commit));

    let old_engine = storage(base.path(), hub.hub_url()).await;
    old_engine.download(&old).await.unwrap();
    let loaded = old_engine.checkout(&old).await.unwrap();
    let also_loaded = old_engine.checkout(&old).await.unwrap();

    let new_engine = storage(base.path(), hub.hub_url()).await;
    new_engine.start(&new).await.unwrap();
    wait_for(&new_engine, &new, |state| state.phase == DownloadPhase::Waiting {}).await;
    drop(also_loaded);
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(new_engine.state(&new).await.unwrap().phase, DownloadPhase::Waiting {});
    assert_eq!(std::fs::read(loaded.path().join("config.json")).unwrap(), CONFIG, "a loaded model stays intact");
    assert!(old_engine.state(&old).await.unwrap().is_downloaded());

    drop(loaded);
    wait_for(&new_engine, &new, DownloadState::is_downloaded).await;
    assert_eq!(std::fs::read(checkout(base.path()).join("config.json")).unwrap(), b"{}");
    assert!(matches!(old_engine.checkout(&old).await, Err(StorageError::NotDownloaded { .. })));

    // And the other way around: the old engine takes the checkout back once the new one lets go.
    let loaded = new_engine.checkout(&new).await.unwrap();
    old_engine.start(&old).await.unwrap();
    wait_for(&old_engine, &old, |state| state.phase == DownloadPhase::Waiting {}).await;
    old_engine.stop(&old).await.unwrap();
    assert_eq!(old_engine.state(&old).await.unwrap().phase, DownloadPhase::NotDownloaded {});
    assert_eq!(std::fs::read(loaded.path().join("config.json")).unwrap(), b"{}");
}

#[tokio::test(flavor = "multi_thread")]
async fn engines_wanting_the_same_commit_download_it_once() {
    let hub = MockRegistry::start().await.unwrap();
    let weights = weights();
    let commit = hub.publish(REPOSITORY, &[("config.json", CONFIG), ("model.safetensors", &weights)]);
    let base = tempfile::tempdir().unwrap();
    let model = model(&commit);
    hub.set_behavior(Behavior::THROTTLED);

    let (first, second) = (storage(base.path(), hub.hub_url()).await, storage(base.path(), hub.hub_url()).await);
    first.start(&model).await.unwrap();
    wait_for(&first, &model, |state| state.downloaded_bytes > CONFIG.len() as i64).await;
    second.start(&model).await.unwrap();
    wait_for(&second, &model, |state| state.phase == DownloadPhase::Waiting {}).await;

    wait_for(&first, &model, DownloadState::is_downloaded).await;
    wait_for(&second, &model, DownloadState::is_downloaded).await;
    assert_eq!(hub.file_requests(REPOSITORY, &commit, "model.safetensors").len(), 1);
    assert_eq!(hub.commit_requests(REPOSITORY, &commit).len(), 1, "the record already lists the commit's files");
}

#[tokio::test(flavor = "multi_thread")]
async fn delete_waits_for_the_model_to_be_released() {
    let hub = MockRegistry::start().await.unwrap();
    let commit = hub.publish(REPOSITORY, &[("config.json", CONFIG), ("nested/tokenizer.json", TOKENIZER)]);
    let base = tempfile::tempdir().unwrap();
    let storage = std::sync::Arc::new(storage(base.path(), hub.hub_url()).await);
    let model = model(&commit);
    storage.download(&model).await.unwrap();

    let loaded = storage.checkout(&model).await.unwrap();
    let deletion = tokio::spawn({
        let (storage, model) = (storage.clone(), model.clone());
        async move { storage.delete(&model).await }
    });
    wait_for(&storage, &model, |state| state.phase == DownloadPhase::Waiting {}).await;
    assert!(!deletion.is_finished());
    assert_eq!(files(&checkout(base.path())), ["config.json", "nested/tokenizer.json"]);

    drop(loaded);
    timeout(Duration::from_secs(30), deletion).await.unwrap().unwrap().unwrap();
    assert_eq!(
        storage.state(&model).await.unwrap(),
        DownloadState {
            total_bytes: Some((CONFIG.len() + TOKENIZER.len()) as i64),
            downloaded_bytes: 0,
            phase: DownloadPhase::NotDownloaded {},
        }
    );
    let left = files(&base.path().join("models"));
    assert_eq!(left, ["mock--Tiny-1B.lock"], "only the lock, which is never removed, may remain");
}

#[tokio::test(flavor = "multi_thread")]
async fn cut_short_download_never_enters_the_checkout() {
    let hub = MockRegistry::start().await.unwrap();
    let commit = hub.publish(REPOSITORY, &[("config.json", CONFIG), ("model.safetensors", b"weights")]);
    let base = tempfile::tempdir().unwrap();
    let storage = storage(base.path(), hub.hub_url()).await;
    let model = model(&commit);

    hub.set_behavior(Behavior::TRUNCATE_BODY);
    let error = storage.download(&model).await.unwrap_err();
    assert!(matches!(&error, StorageError::DownloadFailed { .. }), "{error}");
    let state = storage.state(&model).await.unwrap();
    assert!(matches!(state.phase, DownloadPhase::Error { .. }), "{state:?}");
    assert_eq!(files(&checkout(base.path())), Vec::<String>::new());
    assert!(matches!(storage.checkout(&model).await, Err(StorageError::NotDownloaded { .. })));

    hub.set_behavior(Behavior::empty());
    storage.download(&model).await.unwrap();
    assert!(storage.state(&model).await.unwrap().is_downloaded());
    assert_eq!(std::fs::read(checkout(base.path()).join("model.safetensors")).unwrap(), b"weights");
}

/// A power loss can leave a partial file as long as it was with something else at its end.
#[tokio::test(flavor = "multi_thread")]
async fn download_continues_only_from_what_reached_the_disk() {
    let hub = MockRegistry::start().await.unwrap();
    let weights = weights();
    let commit = hub.publish(REPOSITORY, &[("model.safetensors", &weights)]);
    let base = tempfile::tempdir().unwrap();
    let model = model(&commit);

    hub.set_behavior(Behavior::THROTTLED);
    let first = storage(base.path(), hub.hub_url()).await;
    first.start(&model).await.unwrap();
    wait_for(&first, &model, |state| state.downloaded_bytes > 0).await;
    first.stop(&model).await.unwrap();
    drop(first);

    let partial = std::fs::read_dir(base.path().join("models").join("mock--Tiny-1B.partial"))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .find(|path| path.extension().is_some_and(|extension| extension == "part"))
        .expect("the stopped download keeps its partial file");
    let mut written = std::fs::read(&partial).unwrap();
    let flushed = written.len() / 2;
    written[flushed..].fill(0);
    std::fs::write(&partial, &written).unwrap();
    std::fs::write(format!("{}.synced", partial.display()), flushed.to_string()).unwrap();

    hub.set_behavior(Behavior::empty());
    let second = storage(base.path(), hub.hub_url()).await;
    assert_eq!(second.state(&model).await.unwrap().downloaded_bytes, flushed as i64);
    second.download(&model).await.unwrap();

    assert_eq!(std::fs::read(checkout(base.path()).join("model.safetensors")).unwrap(), weights);
    let requests = hub.file_requests(REPOSITORY, &commit, "model.safetensors");
    assert_eq!(requests.last().unwrap().range, Some(format!("bytes={flushed}-")));
}

#[tokio::test(flavor = "multi_thread")]
async fn stopping_everything_saves_every_download() {
    let hub = MockRegistry::start().await.unwrap();
    let weights = weights();
    let commit = hub.publish(REPOSITORY, &[("model.safetensors", &weights)]);
    let base = tempfile::tempdir().unwrap();
    let storage = storage(base.path(), hub.hub_url()).await;
    let model = model(&commit);

    hub.set_behavior(Behavior::THROTTLED);
    storage.start(&model).await.unwrap();
    wait_for(&storage, &model, |state| state.downloaded_bytes > 0).await;
    storage.stop_all().await;

    let stopped = storage.state(&model).await.unwrap();
    assert_eq!(stopped.phase, DownloadPhase::NotDownloaded {});
    let partial = std::fs::read_dir(base.path().join("models").join("mock--Tiny-1B.partial"))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .find(|path| path.extension().is_some_and(|extension| extension == "part"))
        .expect("the stopped download keeps its partial file");
    let written = std::fs::read(&partial).unwrap();
    assert!(!written.is_empty());
    assert_eq!(written, weights[..written.len()]);
    assert_eq!(std::fs::read_to_string(format!("{}.synced", partial.display())).unwrap(), written.len().to_string());
    assert_eq!(stopped.downloaded_bytes, written.len() as i64);
    storage.stop_all().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn engine_that_goes_away_leaves_its_download_to_the_next() {
    let hub = MockRegistry::start().await.unwrap();
    let weights = weights();
    let commit = hub.publish(REPOSITORY, &[("config.json", CONFIG), ("model.safetensors", &weights)]);
    let base = tempfile::tempdir().unwrap();
    let model = model(&commit);

    hub.set_behavior(Behavior::THROTTLED);
    let first = storage(base.path(), hub.hub_url()).await;
    first.start(&model).await.unwrap();
    wait_for(&first, &model, |state| state.downloaded_bytes > CONFIG.len() as i64).await;
    drop(first);

    hub.set_behavior(Behavior::empty());
    let second = storage(base.path(), hub.hub_url()).await;
    timeout(Duration::from_secs(30), second.download(&model)).await.unwrap().unwrap();
    assert_eq!(std::fs::read(checkout(base.path()).join("model.safetensors")).unwrap(), weights);
    assert_eq!(hub.file_requests(REPOSITORY, &commit, "config.json").len(), 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn downloaded_model_needs_no_network() {
    let hub = MockRegistry::start().await.unwrap();
    let downloaded_commit = hub.publish(REPOSITORY, &[("config.json", CONFIG)]);
    let other_commit = hub.publish(REPOSITORY, &[("config.json", b"{}")]);
    let hub_url = hub.hub_url();
    let base = tempfile::tempdir().unwrap();
    storage(base.path(), hub_url.clone()).await.download(&model(&downloaded_commit)).await.unwrap();
    drop(hub);

    let offline = storage(base.path(), hub_url).await;
    assert!(offline.state(&model(&downloaded_commit)).await.unwrap().is_downloaded());
    offline.download(&model(&downloaded_commit)).await.unwrap();
    offline.checkout(&model(&downloaded_commit)).await.unwrap();

    // Nothing is known about a commit that was never fetched, and asking does not disturb the one on disk.
    let other = model(&other_commit);
    assert_eq!(
        offline.state(&other).await.unwrap(),
        DownloadState {
            total_bytes: None,
            downloaded_bytes: 0,
            phase: DownloadPhase::NotDownloaded {},
        }
    );
    assert!(matches!(offline.download(&other).await, Err(StorageError::UnableToListFiles { .. })));
    assert!(matches!(offline.state(&other).await.unwrap().phase, DownloadPhase::Error { .. }));
    assert!(offline.state(&model(&downloaded_commit)).await.unwrap().is_downloaded());
}

#[tokio::test(flavor = "multi_thread")]
async fn reading_a_state_asks_the_hub_once_and_a_download_asks_again() {
    let hub = MockRegistry::start().await.unwrap();
    let commit = "0".repeat(40);
    let base = tempfile::tempdir().unwrap();
    let storage = storage(base.path(), hub.hub_url()).await;
    let model = model(&commit);

    // The hub does not know the commit: the model's size stays unknown, without asking over and over.
    for _ in 0..3 {
        assert_eq!(storage.state(&model).await.unwrap().total_bytes, None);
    }
    assert_eq!(hub.commit_requests(REPOSITORY, &commit).len(), 1);

    assert!(matches!(storage.download(&model).await, Err(StorageError::UnableToListFiles { .. })));
    assert_eq!(hub.commit_requests(REPOSITORY, &commit).len(), 2);
}

#[tokio::test(flavor = "multi_thread")]
async fn missing_files_are_noticed_and_fetched_again() {
    let hub = MockRegistry::start().await.unwrap();
    let commit = hub.publish(REPOSITORY, &[("config.json", CONFIG), ("tokenizer.json", TOKENIZER)]);
    let base = tempfile::tempdir().unwrap();
    let storage = storage(base.path(), hub.hub_url()).await;
    let model = model(&commit);
    storage.download(&model).await.unwrap();

    // The record says the file is there and the directory does not: the directory is right.
    std::fs::remove_file(checkout(base.path()).join("tokenizer.json")).unwrap();
    let state = storage.state(&model).await.unwrap();
    assert_eq!((state.phase, state.downloaded_bytes), (DownloadPhase::NotDownloaded {}, CONFIG.len() as i64));
    assert!(matches!(storage.checkout(&model).await, Err(StorageError::NotDownloaded { .. })));
    storage.download(&model).await.unwrap();
    assert_eq!(files(&checkout(base.path())), ["config.json", "tokenizer.json"]);
    assert_eq!(hub.file_requests(REPOSITORY, &commit, "config.json").len(), 1);
    assert_eq!(hub.file_requests(REPOSITORY, &commit, "tokenizer.json").len(), 2);

    // Someone tidied up by hand: without its record a directory vouches for nothing.
    std::fs::write(checkout(base.path()).join("stray.bin"), b"stray").unwrap();
    std::fs::remove_file(base.path().join("models").join("mock--Tiny-1B.json")).unwrap();
    assert_eq!(storage.state(&model).await.unwrap().phase, DownloadPhase::NotDownloaded {});
    storage.download(&model).await.unwrap();
    assert_eq!(files(&checkout(base.path())), ["config.json", "tokenizer.json"]);
}

#[tokio::test(flavor = "multi_thread")]
async fn models_of_earlier_versions_are_removed() {
    let hub = MockRegistry::start().await.unwrap();
    let base = tempfile::tempdir().unwrap();
    let legacy = base.path().join("models").join("mirai");
    let checkpoint = legacy.join("alibaba-qwen3.5-0.8b-mirai-mirai-m-4").join("0".repeat(40));
    std::fs::create_dir_all(&checkpoint).unwrap();
    std::fs::write(checkpoint.join("model.safetensors"), b"weights").unwrap();

    let _storage = storage(base.path(), hub.hub_url()).await;

    timeout(Duration::from_secs(30), async {
        while legacy.exists() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("the legacy models directory must be removed");
}

#[tokio::test(flavor = "multi_thread")]
async fn only_pinned_repositories_are_stored() {
    let hub = MockRegistry::start().await.unwrap();
    let base = tempfile::tempdir().unwrap();
    let storage = storage(base.path(), hub.hub_url()).await;

    let mut unpinned = model("main");
    assert!(matches!(storage.state(&unpinned).await, Err(StorageError::UnsupportedModel { .. })));
    unpinned.identifier = "../escape".to_string();
    unpinned.accessibility = model(&"0".repeat(40)).accessibility;
    assert!(matches!(storage.state(&unpinned).await, Err(StorageError::UnsupportedModel { .. })));
}

/// A storage that keeps a checkout per commit, in `store/`.
async fn store(
    base: &Path,
    hub_url: String,
) -> Storage {
    storage_in(StorageMode::ContentAddressed, base, hub_url).await.unwrap()
}

fn stored_checkout(
    base: &Path,
    commit: &str,
) -> PathBuf {
    base.join("store").join("commits").join("mock--Tiny-1B").join(commit)
}

fn stored_record(
    base: &Path,
    commit: &str,
) -> PathBuf {
    stored_checkout(base, commit).with_extension("json")
}

fn blobs(base: &Path) -> Vec<String> {
    files(&base.join("store").join("blobs"))
}

/// Makes the checkout look as if it was last used longer ago than an unwanted commit is kept for.
fn forget(record: &Path) {
    let long_ago = std::time::SystemTime::now() - RETENTION - Duration::from_secs(60 * 60);
    std::fs::OpenOptions::new().write(true).open(record).unwrap().set_modified(long_ago).unwrap();
}

/// Two commits of the repository that differ in their configuration only.
fn publish_two_commits(
    hub: &MockRegistry,
    weights: &[u8],
) -> (Model, Model) {
    let old = hub.publish(
        REPOSITORY,
        &[("config.json", CONFIG), ("nested/tokenizer.json", TOKENIZER), ("model.safetensors", weights)],
    );
    let new = hub.publish(
        REPOSITORY,
        &[("config.json", b"{\"layers\": 2}"), ("nested/tokenizer.json", TOKENIZER), ("model.safetensors", weights)],
    );
    (model(&old), model(&new))
}

fn commit(model: &Model) -> &str {
    match &model.accessibility {
        ModelAccessibility::OnDevice {
            source: ModelSource::Registry {
                commit_hash,
                ..
            },
        } => commit_hash,
        accessibility => panic!("not a model of the registry: {accessibility:?}"),
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn store_keeps_every_commit_and_shared_content_once() {
    let hub = MockRegistry::start().await.unwrap();
    let weights = weights();
    let (old, new) = publish_two_commits(&hub, &weights);
    let base = tempfile::tempdir().unwrap();
    let unchanged_bytes = (TOKENIZER.len() + weights.len()) as i64;

    let old_engine = store(base.path(), hub.hub_url()).await;
    old_engine.download(&old).await.unwrap();
    let loaded = old_engine.checkout(&old).await.unwrap();
    assert_eq!(loaded.path(), stored_checkout(base.path(), commit(&old)));

    let new_engine = store(base.path(), hub.hub_url()).await;
    assert_eq!(
        new_engine.state(&new).await.unwrap(),
        DownloadState {
            total_bytes: Some(unchanged_bytes + b"{\"layers\": 2}".len() as i64),
            downloaded_bytes: 0,
            phase: DownloadPhase::NotDownloaded {},
        },
        "nobody started a download of the new commit: what it shares with others does not make it a paused one"
    );
    // The loaded commit is not in the way: the new one has a checkout of its own.
    timeout(Duration::from_secs(30), new_engine.download(&new)).await.unwrap().unwrap();

    assert_eq!(hub.file_requests(REPOSITORY, commit(&new), "config.json").len(), 1);
    assert_eq!(hub.file_requests(REPOSITORY, commit(&new), "nested/tokenizer.json").len(), 0);
    assert_eq!(hub.file_requests(REPOSITORY, commit(&new), "model.safetensors").len(), 0);
    assert!(old_engine.state(&old).await.unwrap().is_downloaded(), "the old engine keeps its model");
    let also_loaded = new_engine.checkout(&new).await.unwrap();
    let listed = ["config.json", "model.safetensors", "nested/tokenizer.json"];
    assert_eq!(files(loaded.path()), listed);
    assert_eq!(files(also_loaded.path()), listed);
    assert_eq!(std::fs::read(loaded.path().join("config.json")).unwrap(), CONFIG);
    assert_eq!(std::fs::read(also_loaded.path().join("config.json")).unwrap(), b"{\"layers\": 2}");
    assert_eq!(std::fs::read(also_loaded.path().join("model.safetensors")).unwrap(), weights);

    assert_eq!(blobs(base.path()).len(), 4, "two configurations, one tokenizer and one set of weights");
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let inode = |checkout: &Path| std::fs::metadata(checkout.join("model.safetensors")).unwrap().ino();
        assert_eq!(inode(loaded.path()), inode(also_loaded.path()), "the weights are on disk once");
    }
    for file in listed {
        let permissions = std::fs::metadata(loaded.path().join(file)).unwrap().permissions();
        assert!(permissions.readonly(), "{file} is shared between checkouts and must not be written to");
    }
    let record: Value =
        serde_json::from_slice(&std::fs::read(stored_record(base.path(), commit(&new))).unwrap()).unwrap();
    assert_eq!(record["commit"], commit(&new));
    assert!(!base.path().join("models").exists(), "a store keeps nothing in place");
}

#[tokio::test(flavor = "multi_thread")]
async fn deleting_a_stored_commit_keeps_what_other_commits_use() {
    let hub = MockRegistry::start().await.unwrap();
    let weights = weights();
    let (old, new) = publish_two_commits(&hub, &weights);
    let base = tempfile::tempdir().unwrap();
    let storage = store(base.path(), hub.hub_url()).await;
    storage.download(&old).await.unwrap();
    storage.download(&new).await.unwrap();

    storage.delete(&old).await.unwrap();

    assert_eq!(
        storage.state(&old).await.unwrap(),
        DownloadState {
            total_bytes: Some((CONFIG.len() + TOKENIZER.len() + weights.len()) as i64),
            downloaded_bytes: 0,
            phase: DownloadPhase::NotDownloaded {},
        },
        "a deleted model is not a paused download, whatever other commits keep on disk"
    );
    storage.download(&old).await.unwrap();
    assert_eq!(hub.file_requests(REPOSITORY, commit(&old), "config.json").len(), 2);
    assert_eq!(
        hub.file_requests(REPOSITORY, commit(&old), "model.safetensors").len(),
        1,
        "but it is not fetched again"
    );
    storage.delete(&old).await.unwrap();
    assert_eq!(blobs(base.path()).len(), 3, "the old configuration is gone and nothing else");
    assert_eq!(
        files(&base.path().join("store").join("commits")).len(),
        5,
        "the new commit: its files, record and lock"
    );
    let loaded = storage.checkout(&new).await.unwrap();
    assert_eq!(std::fs::read(loaded.path().join("model.safetensors")).unwrap(), weights);
    drop(loaded);

    storage.delete(&new).await.unwrap();
    assert_eq!(files(&base.path().join("store").join("commits")), Vec::<String>::new());
    assert_eq!(blobs(base.path()), Vec::<String>::new());
}

#[tokio::test(flavor = "multi_thread")]
async fn engines_fetching_the_same_content_fetch_it_once() {
    let hub = MockRegistry::start().await.unwrap();
    let weights = weights();
    let (old, new) = publish_two_commits(&hub, &weights);
    let base = tempfile::tempdir().unwrap();
    hub.set_behavior(Behavior::THROTTLED);

    let (first, second) = (store(base.path(), hub.hub_url()).await, store(base.path(), hub.hub_url()).await);
    first.start(&old).await.unwrap();
    wait_for(&first, &old, |state| state.downloaded_bytes > (CONFIG.len() + TOKENIZER.len()) as i64).await;
    second.start(&new).await.unwrap();
    wait_for(&second, &new, |state| state.phase == DownloadPhase::Waiting {}).await;

    wait_for(&first, &old, DownloadState::is_downloaded).await;
    wait_for(&second, &new, DownloadState::is_downloaded).await;
    assert_eq!(hub.file_requests(REPOSITORY, commit(&old), "model.safetensors").len(), 1);
    assert_eq!(hub.file_requests(REPOSITORY, commit(&new), "model.safetensors").len(), 0);
    assert_eq!(std::fs::read(stored_checkout(base.path(), commit(&new)).join("model.safetensors")).unwrap(), weights);
}

#[tokio::test(flavor = "multi_thread")]
async fn stopped_download_into_a_store_continues_from_what_it_fetched() {
    let hub = MockRegistry::start().await.unwrap();
    let weights = weights();
    let commit = hub.publish(REPOSITORY, &[("config.json", CONFIG), ("model.safetensors", &weights)]);
    let base = tempfile::tempdir().unwrap();
    let model = model(&commit);

    hub.set_behavior(Behavior::THROTTLED);
    let first = store(base.path(), hub.hub_url()).await;
    first.start(&model).await.unwrap();
    wait_for(&first, &model, |state| state.downloaded_bytes > CONFIG.len() as i64).await;
    first.stop(&model).await.unwrap();
    let stopped = first.state(&model).await.unwrap();
    assert_eq!(stopped.phase, DownloadPhase::NotDownloaded {});
    assert!(stopped.downloaded_bytes > CONFIG.len() as i64 && stopped.downloaded_bytes < stopped.total_bytes.unwrap());
    assert_eq!(files(&stored_checkout(base.path(), &commit)), ["config.json"], "only whole files enter a checkout");
    drop(first);

    hub.set_behavior(Behavior::empty());
    let second = store(base.path(), hub.hub_url()).await;
    assert_eq!(second.state(&model).await.unwrap(), stopped);
    second.download(&model).await.unwrap();

    assert_eq!(std::fs::read(stored_checkout(base.path(), &commit).join("model.safetensors")).unwrap(), weights);
    let weight_requests = hub.file_requests(REPOSITORY, &commit, "model.safetensors");
    assert_eq!(weight_requests.len(), 2);
    assert!(weight_requests[1].range.is_some(), "the second attempt must ask only for the missing bytes");
    assert_eq!(blobs(base.path()).len(), 2, "nothing of the transfer is left next to the content");
}

#[tokio::test(flavor = "multi_thread")]
async fn unwanted_commits_leave_a_store_once_unused_for_long() {
    let hub = MockRegistry::start().await.unwrap();
    let weights = weights();
    let (old, new) = publish_two_commits(&hub, &weights);
    let base = tempfile::tempdir().unwrap();
    let old_record = stored_record(base.path(), commit(&old));
    let old_engine = store(base.path(), hub.hub_url()).await;
    old_engine.download(&old).await.unwrap();
    let new_engine = store(base.path(), hub.hub_url()).await;
    new_engine.download(&new).await.unwrap();

    // An engine with another catalog used the old commit a moment ago.
    new_engine.retain(std::slice::from_ref(&new)).await;
    assert!(old_engine.state(&old).await.unwrap().is_downloaded());

    // A commit that is loaded is in use, however long ago it was loaded.
    let loaded = old_engine.checkout(&old).await.unwrap();
    forget(&old_record);
    new_engine.retain(std::slice::from_ref(&new)).await;
    assert_eq!(std::fs::read(loaded.path().join("config.json")).unwrap(), CONFIG);
    assert!(old_engine.state(&old).await.unwrap().is_downloaded());
    drop(loaded);

    // Loading a commit is a use of it.
    drop(old_engine.checkout(&old).await.unwrap());
    new_engine.retain(std::slice::from_ref(&new)).await;
    assert!(old_engine.state(&old).await.unwrap().is_downloaded());

    // An engine that lists a commit has a use for it, whether or not it loads it.
    forget(&old_record);
    old_engine.retain(std::slice::from_ref(&old)).await;
    new_engine.retain(std::slice::from_ref(&new)).await;
    assert!(old_engine.state(&old).await.unwrap().is_downloaded());

    // The commits an engine lists itself stay for as long as it lists them.
    forget(&old_record);
    forget(&stored_record(base.path(), commit(&new)));
    new_engine.retain(std::slice::from_ref(&new)).await;
    assert_eq!(old_engine.state(&old).await.unwrap().phase, DownloadPhase::NotDownloaded {});
    assert!(matches!(old_engine.checkout(&old).await, Err(StorageError::NotDownloaded { .. })));
    assert!(new_engine.state(&new).await.unwrap().is_downloaded());
    assert_eq!(
        files(&base.path().join("store").join("commits")).len(),
        5,
        "the new commit: its files, record and lock"
    );
    assert_eq!(blobs(base.path()).len(), 3);
    assert_eq!(std::fs::read(stored_checkout(base.path(), commit(&new)).join("model.safetensors")).unwrap(), weights);
}

#[tokio::test(flavor = "multi_thread")]
async fn store_and_models_kept_in_place_do_not_know_of_each_other() {
    let hub = MockRegistry::start().await.unwrap();
    let commit = hub.publish(REPOSITORY, &[("config.json", CONFIG), ("tokenizer.json", TOKENIZER)]);
    let base = tempfile::tempdir().unwrap();
    let model = model(&commit);
    let in_place = storage(base.path(), hub.hub_url()).await;
    in_place.download(&model).await.unwrap();

    let stored = store(base.path(), hub.hub_url()).await;
    assert_eq!(stored.state(&model).await.unwrap().downloaded_bytes, 0);
    stored.download(&model).await.unwrap();
    stored.retain(&[]).await;
    stored.delete(&model).await.unwrap();

    assert!(in_place.state(&model).await.unwrap().is_downloaded());
    assert_eq!(files(&checkout(base.path())), ["config.json", "tokenizer.json"]);
}

#[tokio::test(flavor = "multi_thread")]
async fn directory_names_its_format_and_another_format_is_refused() {
    let hub = MockRegistry::start().await.unwrap();
    let commit = hub.publish(REPOSITORY, &[("config.json", CONFIG)]);
    let base = tempfile::tempdir().unwrap();
    let version = base.path().join("version");

    // A directory from before formats were named is in a format that this one only adds to.
    std::fs::create_dir_all(base.path().join("models")).unwrap();
    let storage = storage(base.path(), hub.hub_url()).await;
    assert_eq!(std::fs::read_to_string(&version).unwrap(), FORMAT_VERSION.to_string());
    storage.download(&model(&commit)).await.unwrap();
    drop(storage);

    for (mode, found) in
        [(StorageMode::InPlace, (FORMAT_VERSION + 1).to_string()), (StorageMode::ContentAddressed, "new".to_string())]
    {
        std::fs::write(&version, format!("{found}\n")).unwrap();
        let before = files(base.path());
        let Err(error) = storage_in(mode, base.path(), hub.hub_url()).await else {
            panic!("a directory in format {found} was used");
        };
        assert_eq!(
            error,
            StorageError::UnsupportedFormat {
                path: base.path().to_string_lossy().into_owned(),
                found: found.clone(),
                supported: FORMAT_VERSION,
            }
        );
        assert_eq!(files(base.path()), before, "a directory that is refused is left as it is");
        assert_eq!(std::fs::read_to_string(&version).unwrap(), format!("{found}\n"));
    }
}

/// Changes a file of a checkout without changing its size, as a failing disk would.
fn corrupt(path: &Path) {
    let mut contents = std::fs::read(path).unwrap();
    let last = contents.len() - 1;
    contents[last] ^= 0xff;
    let mut permissions = std::fs::metadata(path).unwrap().permissions();
    #[allow(clippy::permissions_set_readonly_false)]
    permissions.set_readonly(false);
    std::fs::set_permissions(path, permissions).unwrap();
    std::fs::OpenOptions::new().write(true).open(path).unwrap().write_all(&contents).unwrap();
}

/// Cuts a file of a checkout short or makes it longer, as an interrupted write would.
fn resize(
    path: &Path,
    size: u64,
) {
    let mut permissions = std::fs::metadata(path).unwrap().permissions();
    #[allow(clippy::permissions_set_readonly_false)]
    permissions.set_readonly(false);
    std::fs::set_permissions(path, permissions).unwrap();
    std::fs::OpenOptions::new().write(true).open(path).unwrap().set_len(size).unwrap();
}

#[rstest::rstest]
#[tokio::test(flavor = "multi_thread")]
async fn verifying_drops_the_files_that_are_not_what_was_listed(
    #[values(StorageMode::InPlace, StorageMode::ContentAddressed)] mode: StorageMode
) {
    let hub = MockRegistry::start().await.unwrap();
    let weights = weights();
    let commit = hub.publish(
        REPOSITORY,
        &[("config.json", CONFIG), ("tokenizer.json", TOKENIZER), ("model.safetensors", &weights)],
    );
    let base = tempfile::tempdir().unwrap();
    let storage = storage_in(mode, base.path(), hub.hub_url()).await.unwrap();
    let model = model(&commit);
    storage.download(&model).await.unwrap();

    // Reading the files shares the model with whoever has it loaded.
    let loaded = storage.checkout(&model).await.unwrap();
    let verified = timeout(Duration::from_secs(30), storage.verify(&model)).await.unwrap().unwrap();
    assert_eq!(verified, Vec::<String>::new());
    let checkout = loaded.path().to_path_buf();
    drop(loaded);

    // One file of each kind of hash the hub lists.
    corrupt(&checkout.join("config.json"));
    corrupt(&checkout.join("model.safetensors"));
    assert!(storage.state(&model).await.unwrap().is_downloaded(), "nothing but a verification reads the files");

    assert_eq!(storage.verify(&model).await.unwrap(), ["config.json", "model.safetensors"]);
    assert_eq!(
        storage.state(&model).await.unwrap(),
        DownloadState {
            total_bytes: Some((CONFIG.len() + TOKENIZER.len() + weights.len()) as i64),
            downloaded_bytes: TOKENIZER.len() as i64,
            phase: DownloadPhase::NotDownloaded {},
        }
    );
    assert_eq!(files(&checkout), ["tokenizer.json"]);
    assert!(matches!(storage.checkout(&model).await, Err(StorageError::NotDownloaded { .. })));

    storage.download(&model).await.unwrap();
    assert_eq!(std::fs::read(checkout.join("model.safetensors")).unwrap(), weights);
    assert_eq!(std::fs::read(checkout.join("config.json")).unwrap(), CONFIG);
    assert_eq!(hub.file_requests(REPOSITORY, &commit, "model.safetensors").len(), 2);
    assert_eq!(hub.file_requests(REPOSITORY, &commit, "tokenizer.json").len(), 1);
    assert_eq!(storage.verify(&model).await.unwrap(), Vec::<String>::new());

    // A file that lost its end is noticed without a verification, but is only removed by one.
    resize(&checkout.join("model.safetensors"), weights.len() as u64 - 1);
    assert_eq!(storage.state(&model).await.unwrap().phase, DownloadPhase::NotDownloaded {});
    assert_eq!(storage.verify(&model).await.unwrap(), ["model.safetensors"]);
    assert_eq!(files(&checkout), ["config.json", "tokenizer.json"]);
    storage.download(&model).await.unwrap();
    assert_eq!(std::fs::read(checkout.join("model.safetensors")).unwrap(), weights);
    assert_eq!(hub.file_requests(REPOSITORY, &commit, "model.safetensors").len(), 3);

    // And without one, a download replaces it all the same.
    resize(&checkout.join("model.safetensors"), weights.len() as u64 + 1);
    storage.download(&model).await.unwrap();
    assert!(storage.state(&model).await.unwrap().is_downloaded());
    assert_eq!(std::fs::read(checkout.join("model.safetensors")).unwrap(), weights);
    assert_eq!(storage.verify(&model).await.unwrap(), Vec::<String>::new());
}

/// Makes the directory one from before directories named their format.
fn forget_format(base: &Path) {
    std::fs::remove_file(base.join("version")).unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn store_takes_over_the_models_an_earlier_format_kept_in_place() {
    let hub = MockRegistry::start().await.unwrap();
    let weights = weights();
    let (old, new) = publish_two_commits(&hub, &weights);
    let base = tempfile::tempdir().unwrap();
    let earlier = storage(base.path(), hub.hub_url()).await;
    earlier.download(&old).await.unwrap();
    drop(earlier);
    forget_format(base.path());
    let requests = |model: &Model| {
        ["config.json", "nested/tokenizer.json", "model.safetensors"]
            .map(|file| hub.file_requests(REPOSITORY, commit(model), file).len())
    };
    assert_eq!(requests(&old), [1, 1, 1]);

    let stored = store(base.path(), hub.hub_url()).await;

    assert_eq!(std::fs::read_to_string(base.path().join("version")).unwrap(), FORMAT_VERSION.to_string());
    assert!(stored.state(&old).await.unwrap().is_downloaded(), "the model is there without a download");
    let loaded = stored.checkout(&old).await.unwrap();
    assert_eq!(loaded.path(), stored_checkout(base.path(), commit(&old)));
    assert_eq!(files(loaded.path()), ["config.json", "model.safetensors", "nested/tokenizer.json"]);
    assert_eq!(std::fs::read(loaded.path().join("model.safetensors")).unwrap(), weights);
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let inode = |checkout: &Path| std::fs::metadata(checkout.join("model.safetensors")).unwrap().ino();
        assert_eq!(inode(loaded.path()), inode(&checkout(base.path())), "nothing was copied");
    }
    drop(loaded);

    // What the two commits share is not fetched for the new one.
    stored.download(&new).await.unwrap();
    assert_eq!(requests(&old), [1, 1, 1]);
    assert_eq!(requests(&new), [1, 0, 0]);

    // An engine of the earlier format still finds its model where it kept it, however long it
    // stays away, and may do with it what it did.
    forget(&base.path().join("models").join("mock--Tiny-1B.json"));
    stored.retain(&[]).await;
    let earlier = storage(base.path(), hub.hub_url()).await;
    assert!(earlier.state(&old).await.unwrap().is_downloaded());
    assert_eq!(std::fs::read(checkout(base.path()).join("config.json")).unwrap(), CONFIG);
    earlier.download(&new).await.unwrap();
    assert_eq!(std::fs::read(checkout(base.path()).join("config.json")).unwrap(), b"{\"layers\": 2}");
    earlier.delete(&new).await.unwrap();
    assert!(stored.state(&old).await.unwrap().is_downloaded());
    assert!(stored.state(&new).await.unwrap().is_downloaded());
    assert_eq!(std::fs::read(stored_checkout(base.path(), commit(&old)).join("config.json")).unwrap(), CONFIG);
    assert_eq!(stored.verify(&old).await.unwrap(), Vec::<String>::new());
    assert_eq!(stored.verify(&new).await.unwrap(), Vec::<String>::new());
}

#[tokio::test(flavor = "multi_thread")]
async fn store_takes_over_what_an_unfinished_download_in_place_has() {
    let hub = MockRegistry::start().await.unwrap();
    let weights = weights();
    let commit = hub.publish(REPOSITORY, &[("config.json", CONFIG), ("model.safetensors", &weights)]);
    let base = tempfile::tempdir().unwrap();
    let model = model(&commit);
    hub.set_behavior(Behavior::THROTTLED);
    let earlier = storage(base.path(), hub.hub_url()).await;
    earlier.start(&model).await.unwrap();
    wait_for(&earlier, &model, |state| state.downloaded_bytes > CONFIG.len() as i64).await;
    earlier.stop(&model).await.unwrap();
    drop(earlier);
    forget_format(base.path());
    hub.set_behavior(Behavior::empty());

    let stored = store(base.path(), hub.hub_url()).await;

    let state = stored.state(&model).await.unwrap();
    assert_eq!((state.phase, state.downloaded_bytes), (DownloadPhase::NotDownloaded {}, CONFIG.len() as i64));
    stored.download(&model).await.unwrap();
    assert_eq!(hub.file_requests(REPOSITORY, &commit, "config.json").len(), 1);
    assert_eq!(std::fs::read(stored_checkout(base.path(), &commit).join("model.safetensors")).unwrap(), weights);
}

#[tokio::test(flavor = "multi_thread")]
async fn engines_that_start_together_agree_on_the_format() {
    let hub = MockRegistry::start().await.unwrap();
    let base = tempfile::tempdir().unwrap();
    let both = tokio::join!(
        storage_in(StorageMode::ContentAddressed, base.path(), hub.hub_url()),
        storage_in(StorageMode::InPlace, base.path(), hub.hub_url()),
    );
    assert!(both.0.is_ok() && both.1.is_ok());
    assert_eq!(std::fs::read_to_string(base.path().join("version")).unwrap(), FORMAT_VERSION.to_string());
}

#[tokio::test(flavor = "multi_thread")]
async fn modelscope_downloads_and_verifies_without_sending_hf_token() {
    let hub = MockRegistry::start().await.unwrap();
    let weights = weights();
    let commit = hub.publish(
        REPOSITORY,
        &[("config.json", CONFIG), ("assets/notes.txt", b"notes"), ("model.safetensors", &weights)],
    );
    let base = tempfile::tempdir().unwrap();
    let storage = Storage::new(
        RuntimeHandle::current(),
        Config {
            base_path: base.path().to_path_buf(),
            mode: StorageMode::InPlace,
            download_manager_type: DownloadManagerType::Universal,
            huggingface_url: hub.hub_url(),
            huggingface_api_key: Some(BearerToken::from("hf-secret".to_string())),
            modelscope_url: hub.modelscope_url(),
        },
    )
    .await
    .unwrap();
    let model = model_from(&commit, RegistryProvider::ModelScope);

    storage.download(&model).await.unwrap();

    assert_eq!(files(&checkout(base.path())), ["assets/notes.txt", "config.json", "model.safetensors"]);
    assert_eq!(std::fs::read(checkout(base.path()).join("model.safetensors")).unwrap(), weights);
    assert_eq!(storage.verify(&model).await.unwrap(), Vec::<String>::new());

    assert_eq!(hub.commit_requests(REPOSITORY, &commit).len(), 0);
    assert_eq!(hub.file_requests(REPOSITORY, &commit, "model.safetensors").len(), 0);
    let manifest_requests = hub.modelscope_commit_requests(REPOSITORY, &commit);
    assert_eq!(manifest_requests.len(), 1);
    assert_eq!(manifest_requests[0].authorization, None, "HF token must never be sent to ModelScope");
    let weight_requests = hub.modelscope_file_requests(REPOSITORY, &commit, "model.safetensors");
    assert_eq!(weight_requests.len(), 1);
    assert_eq!(weight_requests[0].authorization, None, "HF token must never be sent to ModelScope");
}

#[tokio::test(flavor = "multi_thread")]
async fn huggingface_and_modelscope_share_checkouts_and_lfs_blobs() {
    let hub = MockRegistry::start().await.unwrap();
    let weights = weights();
    let old_commit = hub.publish(REPOSITORY, &[("config.json", CONFIG), ("model.safetensors", &weights)]);
    let new_commit = hub.publish(REPOSITORY, &[("config.json", b"{\"layers\": 2}"), ("model.safetensors", &weights)]);
    let base = tempfile::tempdir().unwrap();

    // Download commit 1 from Hugging Face.
    let hf_storage = store(base.path(), hub.hub_url()).await;
    let old_hf = model_from(&old_commit, RegistryProvider::HuggingFace);
    hf_storage.download(&old_hf).await.unwrap();
    drop(hf_storage);

    // Same commit accessed via ModelScope reuses the checkout with zero ModelScope requests.
    let ms_storage = store(base.path(), hub.modelscope_url()).await;
    let old_ms = model_from(&old_commit, RegistryProvider::ModelScope);
    assert!(ms_storage.state(&old_ms).await.unwrap().is_downloaded());
    assert_eq!(ms_storage.verify(&old_ms).await.unwrap(), Vec::<String>::new());
    assert_eq!(hub.modelscope_commit_requests(REPOSITORY, &old_commit).len(), 0);

    // Commit 2 accessed via ModelScope shares the unchanged LFS weights blob with commit 1 from HF.
    let new_ms = model_from(&new_commit, RegistryProvider::ModelScope);
    ms_storage.download(&new_ms).await.unwrap();
    assert_eq!(hub.modelscope_file_requests(REPOSITORY, &new_commit, "config.json").len(), 1);
    assert_eq!(
        hub.modelscope_file_requests(REPOSITORY, &new_commit, "model.safetensors").len(),
        0,
        "unchanged LFS weights blob must be shared across Hugging Face and ModelScope"
    );
    assert_eq!(std::fs::read(stored_checkout(base.path(), &new_commit).join("model.safetensors")).unwrap(), weights);
}

#[tokio::test(flavor = "multi_thread")]
async fn partial_huggingface_download_resumes_from_modelscope() {
    let hub = MockRegistry::start().await.unwrap();
    let weights = weights();
    let commit = hub.publish(REPOSITORY, &[("config.json", CONFIG), ("model.safetensors", &weights)]);
    let base = tempfile::tempdir().unwrap();

    hub.set_behavior(Behavior::THROTTLED);
    let hf = storage(base.path(), hub.hub_url()).await;
    let hf_model = model_from(&commit, RegistryProvider::HuggingFace);
    hf.start(&hf_model).await.unwrap();
    wait_for(&hf, &hf_model, |state| state.downloaded_bytes > CONFIG.len() as i64).await;
    hf.stop(&hf_model).await.unwrap();
    drop(hf);

    hub.set_behavior(Behavior::empty());
    let ms = storage(base.path(), hub.modelscope_url()).await;
    let ms_model = model_from(&commit, RegistryProvider::ModelScope);
    ms.download(&ms_model).await.unwrap();

    assert_eq!(std::fs::read(checkout(base.path()).join("model.safetensors")).unwrap(), weights);
    assert_eq!(ms.verify(&ms_model).await.unwrap(), Vec::<String>::new());
    assert_eq!(hub.modelscope_file_requests(REPOSITORY, &commit, "config.json").len(), 0);
    let ms_weight_requests = hub.modelscope_file_requests(REPOSITORY, &commit, "model.safetensors");
    assert_eq!(ms_weight_requests.len(), 1);
    assert!(ms_weight_requests[0].range.is_some(), "ModelScope resume must ask only for the missing bytes");
}
