#![cfg(not(target_family = "wasm"))]

use std::{
    path::Path,
    time::{Duration, Instant},
};

use mock_registry::{CatalogEntry, MockRegistry, StatusCode};
use uzu::{
    registry::mirai::{Backend, OfflineReason, Registry, RegistryMode},
    traits::Registry as _,
    types::model::{ModelAccessibility, ModelSource, RegistryProvider},
};

const TOOLCHAIN: &str = "1.2.3";

fn entry(
    repository: &str,
    commit: &str,
    toolchain_version: &str,
) -> CatalogEntry {
    CatalogEntry {
        repository: repository.to_string(),
        commit: commit.to_string(),
        toolchain_version: toolchain_version.to_string(),
        provider: None,
    }
}

fn entry_with_provider(
    repository: &str,
    commit: &str,
    toolchain_version: &str,
    provider: &str,
) -> CatalogEntry {
    CatalogEntry {
        repository: repository.to_string(),
        commit: commit.to_string(),
        toolchain_version: toolchain_version.to_string(),
        provider: Some(provider.to_string()),
    }
}

fn commit(digit: char) -> String {
    digit.to_string().repeat(40)
}

fn registry(
    cache: &Path,
    registry_url: String,
    toolchain_version: &str,
) -> Registry {
    Registry::builder()
        .backend(Backend {
            identifier: "uzu".to_string(),
            version: toolchain_version.to_string(),
        })
        .cache_path(cache.to_path_buf())
        .registry_url(registry_url)
        .build()
        .unwrap()
}

async fn commits(registry: &Registry) -> Vec<(String, String)> {
    registry
        .models()
        .await
        .unwrap()
        .into_iter()
        .map(|model| match model.accessibility {
            ModelAccessibility::OnDevice {
                source:
                    ModelSource::Registry {
                        commit_hash,
                        ..
                    },
            } => (model.identifier, commit_hash),
            accessibility => panic!("unexpected accessibility: {accessibility:?}"),
        })
        .collect()
}

async fn sources(registry: &Registry) -> Vec<(String, String, RegistryProvider)> {
    registry
        .models()
        .await
        .unwrap()
        .into_iter()
        .map(|model| match model.accessibility {
            ModelAccessibility::OnDevice {
                source:
                    ModelSource::Registry {
                        commit_hash,
                        provider,
                    },
            } => (model.identifier, commit_hash, provider),
            accessibility => panic!("unexpected accessibility: {accessibility:?}"),
        })
        .collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn models_are_named_by_repository_and_pinned_to_the_commit_for_this_toolchain() {
    let server = MockRegistry::start().await.unwrap();
    server.list(&[
        entry("mock/Tiny-1B", &commit('a'), TOOLCHAIN),
        entry("mock/Other-Toolchain", &commit('b'), "0.0.1"),
        entry("mock/Unpinned", "main", TOOLCHAIN),
        entry("mock/Small-2B", &commit('c'), TOOLCHAIN),
    ]);
    let cache = tempfile::tempdir().unwrap();

    let registry = registry(cache.path(), server.registry_url(), TOOLCHAIN);

    assert_eq!(
        commits(&registry).await,
        [("mock/Tiny-1B".to_string(), commit('a')), ("mock/Small-2B".to_string(), commit('c'))]
    );
    assert_eq!(registry.mode().await.unwrap(), RegistryMode::Online {});
    assert!(cache.path().join("registry.json").is_file());
}

#[tokio::test(flavor = "multi_thread")]
async fn creation_does_not_wait_and_the_catalog_is_fetched_once() {
    let server = MockRegistry::start().await.unwrap();
    server.list(&[entry("mock/Tiny-1B", &commit('a'), TOOLCHAIN)]);
    let listing = {
        // Hold the answer back for long enough to tell waiting from not waiting.
        let cache = tempfile::tempdir().unwrap();
        let probe = registry(cache.path(), server.registry_url(), TOOLCHAIN);
        probe.models().await.unwrap();
        std::fs::read_to_string(cache.path().join("registry.json")).unwrap()
    };
    let response = serde_json::from_str::<serde_json::Value>(&listing).unwrap()["response"].to_string();
    server.respond_to_catalog(StatusCode::OK, &response, Duration::from_millis(500));
    let cache = tempfile::tempdir().unwrap();

    let started = Instant::now();
    let registry = registry(cache.path(), server.registry_url(), TOOLCHAIN);
    assert!(started.elapsed() < Duration::from_millis(250), "creating the registry waited for the server");
    assert_eq!(commits(&registry).await, [("mock/Tiny-1B".to_string(), commit('a'))]);
    assert!(started.elapsed() >= Duration::from_millis(500));

    // The registry is what it loaded: later changes on the server belong to the next engine.
    server.list(&[entry("mock/Tiny-1B", &commit('b'), TOOLCHAIN)]);
    assert_eq!(commits(&registry).await, [("mock/Tiny-1B".to_string(), commit('a'))]);
    assert_eq!(server.catalog_requests().len(), 2, "one request by the probe and one by the registry");
}

#[tokio::test(flavor = "multi_thread")]
async fn unreachable_server_falls_back_to_the_saved_catalog() {
    let server = MockRegistry::start().await.unwrap();
    server.list(&[entry("mock/Tiny-1B", &commit('a'), TOOLCHAIN)]);
    let registry_url = server.registry_url();
    let cache = tempfile::tempdir().unwrap();
    commits(&registry(cache.path(), registry_url.clone(), TOOLCHAIN)).await;
    drop(server);

    let offline = registry(cache.path(), registry_url.clone(), TOOLCHAIN);

    assert_eq!(commits(&offline).await, [("mock/Tiny-1B".to_string(), commit('a'))]);
    let mode = offline.mode().await.unwrap();
    assert!(
        matches!(
            &mode,
            RegistryMode::Offline {
                reason: OfflineReason::Unreachable { .. }
            }
        ),
        "{mode:?}"
    );
    assert!(mode.is_offline());

    // The saved catalog answers for the toolchain it was fetched for and no other.
    let other_toolchain = registry(cache.path(), registry_url, "9.9.9");
    let error = other_toolchain.models().await.unwrap_err().to_string();
    assert!(error.contains("unreachable") && error.contains("saved for uzu 1.2.3"), "{error}");
    assert!(other_toolchain.mode().await.is_err());
}

#[tokio::test(flavor = "multi_thread")]
async fn server_that_fails_is_told_apart_from_one_that_cannot_be_reached() {
    let server = MockRegistry::start().await.unwrap();
    server.list(&[entry("mock/Tiny-1B", &commit('a'), TOOLCHAIN)]);
    let cache = tempfile::tempdir().unwrap();
    commits(&registry(cache.path(), server.registry_url(), TOOLCHAIN)).await;
    let saved = std::fs::read(cache.path().join("registry.json")).unwrap();

    for (status, body) in [
        (StatusCode::FORBIDDEN, "{}"),
        (StatusCode::OK, "<html>Sign in to the hotel network</html>"),
        (StatusCode::OK, "{\"models\": 7, \"metadatas\": []}"),
    ] {
        server.respond_to_catalog(status, body, Duration::ZERO);
        let failed = registry(cache.path(), server.registry_url(), TOOLCHAIN);

        assert_eq!(commits(&failed).await, [("mock/Tiny-1B".to_string(), commit('a'))]);
        let mode = failed.mode().await.unwrap();
        assert!(
            matches!(
                &mode,
                RegistryMode::Offline {
                    reason: OfflineReason::Failed { .. }
                }
            ),
            "{mode:?}"
        );
        assert_eq!(std::fs::read(cache.path().join("registry.json")).unwrap(), saved, "a bad answer is never saved");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn no_server_and_no_saved_catalog_is_an_error() {
    let server = MockRegistry::start().await.unwrap();
    let registry_url = server.registry_url();
    drop(server);
    let cache = tempfile::tempdir().unwrap();

    let registry = registry(cache.path(), registry_url, TOOLCHAIN);
    assert!(registry.models().await.is_err());
    assert!(registry.mode().await.is_err());

    std::fs::write(cache.path().join("registry.json"), b"[{\"id\": \"a catalog saved by an earlier version\"}]")
        .unwrap();
    let registry = self::registry(cache.path(), "http://127.0.0.1:9".to_string(), TOOLCHAIN);
    assert!(registry.models().await.is_err());
}

#[tokio::test(flavor = "multi_thread")]
async fn registry_without_a_catalog_tries_again_when_asked_and_then_keeps_what_it_got() {
    let server = MockRegistry::start().await.unwrap();
    server.respond_to_catalog(StatusCode::FORBIDDEN, "{}", Duration::ZERO);
    let cache = tempfile::tempdir().unwrap();

    let registry = registry(cache.path(), server.registry_url(), TOOLCHAIN);
    assert!(registry.models().await.is_err());
    assert!(registry.mode().await.is_err());

    server.list(&[entry("mock/Tiny-1B", &commit('a'), TOOLCHAIN)]);
    assert_eq!(commits(&registry).await, [("mock/Tiny-1B".to_string(), commit('a'))]);
    assert_eq!(registry.mode().await.unwrap(), RegistryMode::Online {});
    let requests = server.catalog_requests().len();

    server.list(&[entry("mock/Tiny-1B", &commit('b'), TOOLCHAIN)]);
    assert_eq!(commits(&registry).await, [("mock/Tiny-1B".to_string(), commit('a'))]);
    assert_eq!(server.catalog_requests().len(), requests, "a loaded catalog is never requested again");
}

#[tokio::test(flavor = "multi_thread")]
async fn repository_provider_defaults_to_huggingface_and_rejects_unknown_providers() {
    let server = MockRegistry::start().await.unwrap();
    server.list(&[
        entry("mock/Default-1B", &commit('a'), TOOLCHAIN),
        entry_with_provider("mock/Hf-1B", &commit('b'), TOOLCHAIN, "huggingface"),
        entry_with_provider("mock/Ms-1B", &commit('c'), TOOLCHAIN, "modelscope"),
        entry_with_provider("mock/Unknown-1B", &commit('d'), TOOLCHAIN, "github"),
    ]);
    let cache = tempfile::tempdir().unwrap();

    let registry = registry(cache.path(), server.registry_url(), TOOLCHAIN);

    assert_eq!(
        sources(&registry).await,
        [
            ("mock/Default-1B".to_string(), commit('a'), RegistryProvider::HuggingFace),
            ("mock/Hf-1B".to_string(), commit('b'), RegistryProvider::HuggingFace),
            ("mock/Ms-1B".to_string(), commit('c'), RegistryProvider::ModelScope),
        ]
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn provider_override_replaces_catalog_provider_online_and_offline() {
    let server = MockRegistry::start().await.unwrap();
    server.list(&[
        entry_with_provider("mock/Hf-1B", &commit('a'), TOOLCHAIN, "huggingface"),
        entry_with_provider("mock/Ms-1B", &commit('b'), TOOLCHAIN, "modelscope"),
    ]);
    let registry_url = server.registry_url();
    let cache = tempfile::tempdir().unwrap();

    let overridden = Registry::builder()
        .backend(Backend {
            identifier: "uzu".to_string(),
            version: TOOLCHAIN.to_string(),
        })
        .cache_path(cache.path().to_path_buf())
        .registry_url(registry_url.clone())
        .provider_override(RegistryProvider::ModelScope)
        .build()
        .unwrap();
    assert_eq!(
        sources(&overridden).await,
        [
            ("mock/Hf-1B".to_string(), commit('a'), RegistryProvider::ModelScope),
            ("mock/Ms-1B".to_string(), commit('b'), RegistryProvider::ModelScope),
        ]
    );

    drop(server);
    let offline = Registry::builder()
        .backend(Backend {
            identifier: "uzu".to_string(),
            version: TOOLCHAIN.to_string(),
        })
        .cache_path(cache.path().to_path_buf())
        .registry_url(registry_url)
        .provider_override(RegistryProvider::HuggingFace)
        .build()
        .unwrap();
    assert_eq!(
        sources(&offline).await,
        [
            ("mock/Hf-1B".to_string(), commit('a'), RegistryProvider::HuggingFace),
            ("mock/Ms-1B".to_string(), commit('b'), RegistryProvider::HuggingFace),
        ]
    );
}
