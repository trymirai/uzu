#![cfg(not(target_family = "wasm"))]

use std::{
    path::{Path, PathBuf},
    time::Duration,
};

use kiban::rt::RuntimeHandle;
use mock_registry::{Behavior, MockRegistry};
use serde_json::Value;
use tokio::time::timeout;
use uzu::{
    storage::{Config, DownloadManagerType, DownloadPhase, DownloadState, Storage, StorageError},
    types::model::{Checkpoint, Model, ModelAccessibility, ModelSource, ModelSpecialization},
};

const REPOSITORY: &str = "mock/Tiny-1B";
const CONFIG: &[u8] = b"{\"layers\": 1}";
const TOKENIZER: &[u8] = b"{\"vocabulary\": []}";

fn weights() -> Vec<u8> {
    (0..4 * 1024 * 1024).map(|index| (index % 251) as u8).collect()
}

fn model(commit: &str) -> Model {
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
            },
        },
        None,
    )
}

/// A storage over `base`. Two of them stand for two engines, in one process or in two.
fn storage(
    base: &Path,
    hub_url: String,
) -> Storage {
    let config = Config {
        base_path: base.to_path_buf(),
        download_manager_type: DownloadManagerType::Universal,
        huggingface_url: hub_url,
        huggingface_api_key: None,
    };
    Storage::new(RuntimeHandle::current(), config).unwrap()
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
    let storage = storage(base.path(), hub.hub_url());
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
    let first = storage(base.path(), hub.hub_url());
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
    let second = storage(base.path(), hub.hub_url());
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

    let old_engine = storage(base.path(), hub.hub_url());
    old_engine.download(&old).await.unwrap();

    let new_engine = storage(base.path(), hub.hub_url());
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

    let old_engine = storage(base.path(), hub.hub_url());
    old_engine.download(&old).await.unwrap();
    let loaded = old_engine.checkout(&old).await.unwrap();
    let also_loaded = old_engine.checkout(&old).await.unwrap();

    let new_engine = storage(base.path(), hub.hub_url());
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

    let (first, second) = (storage(base.path(), hub.hub_url()), storage(base.path(), hub.hub_url()));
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
    let storage = std::sync::Arc::new(storage(base.path(), hub.hub_url()));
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
    let storage = storage(base.path(), hub.hub_url());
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
    let first = storage(base.path(), hub.hub_url());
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
    let second = storage(base.path(), hub.hub_url());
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
    let storage = storage(base.path(), hub.hub_url());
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
    let first = storage(base.path(), hub.hub_url());
    first.start(&model).await.unwrap();
    wait_for(&first, &model, |state| state.downloaded_bytes > CONFIG.len() as i64).await;
    drop(first);

    hub.set_behavior(Behavior::empty());
    let second = storage(base.path(), hub.hub_url());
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
    storage(base.path(), hub_url.clone()).download(&model(&downloaded_commit)).await.unwrap();
    drop(hub);

    let offline = storage(base.path(), hub_url);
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
    let storage = storage(base.path(), hub.hub_url());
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
    let storage = storage(base.path(), hub.hub_url());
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

    let _storage = storage(base.path(), hub.hub_url());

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
    let storage = storage(base.path(), hub.hub_url());

    let mut unpinned = model("main");
    assert!(matches!(storage.state(&unpinned).await, Err(StorageError::UnsupportedModel { .. })));
    unpinned.identifier = "../escape".to_string();
    unpinned.accessibility = model(&"0".repeat(40)).accessibility;
    assert!(matches!(storage.state(&unpinned).await, Err(StorageError::UnsupportedModel { .. })));
}
