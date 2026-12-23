use std::{
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use mock_registry::{CatalogEntry, MockRegistry, StatusCode};
use shoji::types::session::chat::ChatConfig;

use super::*;
use crate::{
    registry::mirai::OfflineReason,
    storage::{DownloadManagerType, DownloadPhase, FORMAT_VERSION, RETENTION, StorageMode},
};

const REPOSITORY: &str = "mock/Tiny-1B";

async fn engine(
    base: &Path,
    server_urls: (&str, &str),
) -> Engine {
    let config = EngineConfig::default()
        .with_base_path(Some(base.to_string_lossy().into_owned()))
        .with_download_manager_type(DownloadManagerType::Universal);
    Engine::new_with_endpoints(config, server_urls.0, server_urls.1, server_urls.1).await.unwrap()
}

/// A server whose catalog lists one model for this engine, and that model's commit.
async fn server_with_model() -> (MockRegistry, String) {
    let server = MockRegistry::start().await.unwrap();
    let commit = server.publish(REPOSITORY, &[("config.json", b"{}"), ("model.safetensors", b"weights")]);
    server.list(&[CatalogEntry {
        repository: REPOSITORY.to_string(),
        commit: commit.clone(),
        toolchain_version: Engine::toolchain_version(),
        provider: None,
    }]);
    (server, commit)
}

#[tokio::test(flavor = "multi_thread")]
async fn engine_starts_before_its_catalog_arrives() {
    let (server, _) = server_with_model().await;
    let catalog = {
        let base = tempfile::tempdir().unwrap();
        engine(base.path(), (&server.registry_url(), &server.hub_url())).await.models().await.unwrap();
        let saved = std::fs::read(base.path().join("registry.json")).unwrap();
        serde_json::from_slice::<serde_json::Value>(&saved).unwrap()["response"].to_string()
    };
    server.respond_to_catalog(StatusCode::OK, &catalog, Duration::from_millis(500));
    let base = tempfile::tempdir().unwrap();

    let started = Instant::now();
    let engine = engine(base.path(), (&server.registry_url(), &server.hub_url())).await;
    assert!(started.elapsed() < Duration::from_millis(250), "creating the engine waited for the catalog");

    let model = engine.model(REPOSITORY.to_string()).await.unwrap().expect("the catalog lists the model");
    assert!(started.elapsed() >= Duration::from_millis(500));
    assert!(model.is_downloadable());
    assert_eq!(engine.registry_mode().await.unwrap(), Some(RegistryMode::Online {}));
    assert_eq!(engine.model("mock:tiny-1b".to_string()).await.unwrap(), None, "catalog-internal names are not ids");
}

#[tokio::test(flavor = "multi_thread")]
async fn model_is_downloaded_then_available_offline() {
    let (server, _) = server_with_model().await;
    let (registry_url, hub_url) = (server.registry_url(), server.hub_url());
    let base = tempfile::tempdir().unwrap();
    let online = engine(base.path(), (&registry_url, &hub_url)).await;
    let model = online.model(REPOSITORY.to_string()).await.unwrap().unwrap();
    let changes = Arc::new(AtomicUsize::new(0));
    online
        .register_callback(&EngineCallback::new(Box::new({
            let changes = changes.clone();
            move || {
                changes.fetch_add(1, Ordering::SeqCst);
            }
        })))
        .await
        .unwrap();

    assert_eq!(online.download_state(&model).await.unwrap().phase, DownloadPhase::NotDownloaded {});
    let failure = online.chat(model.clone(), ChatConfig::default()).await.err().expect("nothing to load yet");
    assert!(matches!(failure, EngineError::Storage(StorageError::NotDownloaded { .. })), "{failure}");

    let progress = online.download(&model).await.unwrap();
    let mut last = None;
    while let Some(state) = progress.next().await {
        last = Some(state);
    }
    assert_eq!(last.map(|state| state.phase), Some(DownloadPhase::Downloaded {}));
    assert!(online.download(&model).await.unwrap().next().await.is_none(), "nothing is left to follow");
    assert!(online.download_states().await.unwrap()[REPOSITORY].is_downloaded());
    assert!(changes.load(Ordering::SeqCst) > 0);
    assert!(online.checkpoint(&model).await.unwrap().path().join("model.safetensors").is_file());
    drop(online);
    drop(server);

    let offline = engine(base.path(), (&registry_url, &hub_url)).await;
    let mode = offline.registry_mode().await.unwrap();
    assert!(
        matches!(
            mode,
            Some(RegistryMode::Offline {
                reason: OfflineReason::Unreachable { .. }
            })
        ),
        "{mode:?}"
    );
    assert_eq!(offline.models().await.unwrap(), std::slice::from_ref(&model));
    assert!(offline.download_state(&model).await.unwrap().is_downloaded());
    offline.downloader(&model).unwrap().download().await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn engine_without_any_catalog_reports_why() {
    let (server, _) = server_with_model().await;
    let (registry_url, hub_url) = (server.registry_url(), server.hub_url());
    drop(server);
    let base = tempfile::tempdir().unwrap();

    let engine = engine(base.path(), (&registry_url, &hub_url)).await;

    assert!(matches!(engine.models().await, Err(EngineError::Registry(_))));
    assert!(matches!(engine.registry_mode().await, Err(EngineError::Registry(_))));
    assert!(matches!(engine.resolve_model(REPOSITORY.to_string()).await, Err(EngineError::Registry(_))));
}

#[tokio::test(flavor = "multi_thread")]
async fn engine_without_managed_storage_has_no_catalog_and_no_downloads() {
    let engine = Engine::new(EngineConfig::default().with_base_path(None)).await.unwrap();

    assert_eq!(engine.models().await.unwrap(), []);
    assert_eq!(engine.registry_mode().await.unwrap(), None);
    assert!(engine.download_states().await.unwrap().is_empty());
}

#[tokio::test(flavor = "multi_thread")]
async fn engine_drops_a_commit_its_catalog_moved_on_from_once_unused_for_long() {
    let (server, old_commit) = server_with_model().await;
    let base = tempfile::tempdir().unwrap();
    let config = |base: &Path| {
        EngineConfig::default()
            .with_base_path(Some(base.to_string_lossy().into_owned()))
            .with_download_manager_type(DownloadManagerType::Universal)
            .with_storage_mode(StorageMode::ContentAddressed)
    };
    let urls = (server.registry_url(), server.hub_url(), server.modelscope_url());
    let old_engine = Engine::new_with_endpoints(config(base.path()), &urls.0, &urls.1, &urls.2).await.unwrap();
    let old = old_engine.model(REPOSITORY.to_string()).await.unwrap().unwrap();
    old_engine.downloader(&old).unwrap().download().await.unwrap();
    let old_checkout = old_engine.checkpoint(&old).await.unwrap().path().to_path_buf();
    assert!(old_checkout.ends_with(&old_commit));

    let new_commit =
        server.publish(REPOSITORY, &[("config.json", b"{\"layers\": 2}"), ("model.safetensors", b"weights")]);
    server.list(&[CatalogEntry {
        repository: REPOSITORY.to_string(),
        commit: new_commit,
        toolchain_version: Engine::toolchain_version(),
        provider: None,
    }]);
    let new_engine = Engine::new_with_endpoints(config(base.path()), &urls.0, &urls.1, &urls.2).await.unwrap();
    let new = new_engine.model(REPOSITORY.to_string()).await.unwrap().unwrap();
    assert_eq!(new_engine.download_state(&new).await.unwrap().phase, DownloadPhase::NotDownloaded {});
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(old_checkout.is_dir(), "the engine that lists the old commit used it a moment ago");

    let long_ago = std::time::SystemTime::now() - RETENTION - Duration::from_secs(60 * 60);
    let record = std::fs::OpenOptions::new().write(true).open(old_checkout.with_extension("json")).unwrap();
    record.set_modified(long_ago).unwrap();
    drop(new_engine);
    let _new_engine = Engine::new_with_endpoints(config(base.path()), &urls.0, &urls.1, &urls.2).await.unwrap();
    tokio::time::timeout(Duration::from_secs(30), async {
        while old_checkout.exists() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("the commit nothing lists or uses anymore must be removed");
    assert_eq!(old_engine.download_state(&old).await.unwrap().phase, DownloadPhase::NotDownloaded {});
}

#[tokio::test(flavor = "multi_thread")]
async fn engine_refuses_a_directory_in_a_format_it_does_not_know() {
    let (server, _) = server_with_model().await;
    let base = tempfile::tempdir().unwrap();
    std::fs::write(base.path().join("version"), (FORMAT_VERSION + 1).to_string()).unwrap();

    let config = EngineConfig::default().with_base_path(Some(base.path().to_string_lossy().into_owned()));
    let Err(error) =
        Engine::new_with_endpoints(config, &server.registry_url(), &server.hub_url(), &server.modelscope_url()).await
    else {
        panic!("the engine used a directory in a format from its future");
    };

    assert!(matches!(error, EngineError::Storage(StorageError::UnsupportedFormat { .. })), "{error}");
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(!base.path().join("registry.json").exists(), "a directory that is refused is left as it is");
}

#[tokio::test(flavor = "multi_thread")]
async fn engine_downloads_modelscope_model_from_modelscope() {
    let server = MockRegistry::start().await.unwrap();
    let commit = server.publish(REPOSITORY, &[("config.json", b"{}"), ("model.safetensors", b"weights")]);
    server.list(&[CatalogEntry {
        repository: REPOSITORY.to_string(),
        commit: commit.clone(),
        toolchain_version: Engine::toolchain_version(),
        provider: Some("modelscope".to_string()),
    }]);
    let base = tempfile::tempdir().unwrap();
    let engine = engine(base.path(), (&server.registry_url(), &server.hub_url())).await;
    let model = engine.model(REPOSITORY.to_string()).await.unwrap().unwrap();

    engine.downloader(&model).unwrap().download().await.unwrap();

    assert!(engine.checkpoint(&model).await.unwrap().path().join("model.safetensors").is_file());
    assert_eq!(server.commit_requests(REPOSITORY, &commit).len(), 0);
    assert_eq!(server.file_requests(REPOSITORY, &commit, "model.safetensors").len(), 0);
    assert_eq!(server.modelscope_commit_requests(REPOSITORY, &commit).len(), 1);
    assert_eq!(server.modelscope_file_requests(REPOSITORY, &commit, "model.safetensors").len(), 1);
}
