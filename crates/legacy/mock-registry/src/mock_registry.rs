use std::{sync::Arc, time::Duration};

use http::StatusCode;
use serde_json::{Value, json};
use sha1::{Digest, Sha1};
use sha2::Sha256;

use crate::{
    Behavior, Request, Result,
    server::{Route, Server},
};

const CATALOG_PATH: &str = "/registry/fetch/models";
const LFS_EXTENSION: &str = ".safetensors";

/// A model the catalog lists: a hub repository pinned to a commit for one toolchain.
#[derive(Clone, Debug)]
pub struct CatalogEntry {
    pub repository: String,
    pub commit: String,
    pub toolchain_version: String,
}

/// The Mirai catalog and the Hugging Face hub it points at, on one loopback port.
/// Dropping it closes the port, which clients see as the network being unreachable.
pub struct MockRegistry {
    server: Server,
}

impl MockRegistry {
    pub async fn start() -> Result<Self> {
        let registry = Self {
            server: Server::start(Behavior::empty()).await?,
        };
        registry.list(&[]);
        Ok(registry)
    }

    /// The base URL of the catalog API.
    pub fn registry_url(&self) -> String {
        format!("{}/registry", self.server.url)
    }

    /// The base URL of the hub.
    pub fn hub_url(&self) -> String {
        self.server.url.clone()
    }

    /// Adds a commit holding exactly `files` to a hub repository and returns its hash.
    /// Files named `*.safetensors` are stored the way the hub stores large files.
    pub fn publish(
        &self,
        repository: &str,
        files: &[(&str, &[u8])],
    ) -> String {
        let mut commit = Sha1::new();
        commit.update(repository.as_bytes());
        let siblings = files
            .iter()
            .map(|(name, bytes)| {
                commit.update(name.as_bytes());
                commit.update(bytes);
                if name.ends_with(LFS_EXTENSION) {
                    json!({
                        "rfilename": name,
                        "size": bytes.len(),
                        "blobId": git_blob_sha1(b"large file pointer"),
                        "lfs": { "sha256": hex(&Sha256::digest(bytes)), "size": bytes.len(), "pointerSize": 134 },
                    })
                } else {
                    json!({ "rfilename": name, "size": bytes.len(), "blobId": git_blob_sha1(bytes) })
                }
            })
            .collect::<Vec<_>>();
        let commit = hex(&commit.finalize());
        self.document(
            &format!("/api/models/{repository}/revision/{commit}"),
            StatusCode::OK,
            &json!({ "id": repository, "sha": commit, "siblings": siblings }),
        );
        for (name, bytes) in files {
            self.server.route(
                &Self::file_path(repository, &commit, name),
                Route::File {
                    bytes: Arc::from(*bytes),
                },
            );
        }
        commit
    }

    /// Makes the catalog list exactly `entries`.
    pub fn list(
        &self,
        entries: &[CatalogEntry],
    ) {
        self.respond_to_catalog(StatusCode::OK, &catalog(entries).to_string(), Duration::ZERO);
    }

    /// Makes the catalog answer with an arbitrary response after `delay`.
    pub fn respond_to_catalog(
        &self,
        status: StatusCode,
        body: &str,
        delay: Duration,
    ) {
        self.server.route(
            CATALOG_PATH,
            Route::Document {
                status,
                body: Arc::from(body.as_bytes()),
                delay,
            },
        );
    }

    /// Applies transfer faults to every file download that starts from now on.
    pub fn set_behavior(
        &self,
        behavior: Behavior,
    ) {
        self.server.set_behavior(behavior);
    }

    pub fn catalog_requests(&self) -> Vec<Request> {
        self.requests_to(CATALOG_PATH)
    }

    pub fn commit_requests(
        &self,
        repository: &str,
        commit: &str,
    ) -> Vec<Request> {
        self.requests_to(&format!("/api/models/{repository}/revision/{commit}"))
    }

    pub fn file_requests(
        &self,
        repository: &str,
        commit: &str,
        name: &str,
    ) -> Vec<Request> {
        self.requests_to(&Self::file_path(repository, commit, name))
    }

    fn requests_to(
        &self,
        path: &str,
    ) -> Vec<Request> {
        self.server.requests().into_iter().filter(|request| request.path == path).collect()
    }

    fn document(
        &self,
        path: &str,
        status: StatusCode,
        body: &Value,
    ) {
        self.server.route(
            path,
            Route::Document {
                status,
                body: Arc::from(body.to_string().as_bytes()),
                delay: Duration::ZERO,
            },
        );
    }

    fn file_path(
        repository: &str,
        commit: &str,
        name: &str,
    ) -> String {
        format!("/{repository}/resolve/{commit}/{name}")
    }
}

fn catalog(entries: &[CatalogEntry]) -> Value {
    let models = entries
        .iter()
        .map(|entry| {
            let name = entry.repository.rsplit('/').next().unwrap_or(&entry.repository).to_lowercase();
            json!({
                "id": format!("mock:{name}"),
                "registry": { "id": "mirai", "metadata_id": "registry" },
                "backends": [{ "id": "uzu", "version": entry.toolchain_version, "metadata_id": "backend" }],
                "family": null,
                "properties": null,
                "quantization": null,
                "specializations": [{ "type": "chat", "supports_vision": false }],
                "accessibility": {
                    "type": "local",
                    "reference": {
                        "type": "mirai",
                        "toolchain_version": entry.toolchain_version,
                        "repository": { "identifier": entry.repository, "commit_hash": entry.commit },
                        "source_repository": { "identifier": entry.repository, "commit_hash": null },
                        "files": [],
                    },
                },
                "encodings": [],
            })
        })
        .collect::<Vec<_>>();
    json!({
        "models": models,
        "metadatas": [
            { "id": "registry", "name": "Mirai", "icons": [] },
            { "id": "backend", "name": "Uzu Engine", "icons": [] },
        ],
    })
}

fn git_blob_sha1(bytes: &[u8]) -> String {
    let mut hasher = Sha1::new();
    hasher.update(format!("blob {}\0", bytes.len()));
    hasher.update(bytes);
    hex(&hasher.finalize())
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}
