use std::{collections::BTreeSet, sync::Arc, time::Duration};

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
    pub provider: Option<String>,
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

    /// The base URL of the Hugging Face hub.
    pub fn hub_url(&self) -> String {
        self.server.url.clone()
    }

    /// The base URL of the ModelScope hub.
    pub fn modelscope_url(&self) -> String {
        self.server.url.clone()
    }

    /// Adds a commit holding exactly `files` to a hub repository and returns its hash.
    /// Files named `*.safetensors` are stored the way the hub stores large files.
    /// Both Hugging Face and ModelScope endpoints serve the published commit.
    pub fn publish(
        &self,
        repository: &str,
        files: &[(&str, &[u8])],
    ) -> String {
        let mut commit = Sha1::new();
        commit.update(repository.as_bytes());
        let mut siblings = Vec::with_capacity(files.len());
        let mut ms_files = Vec::new();
        let mut directories = BTreeSet::new();
        for (name, bytes) in files {
            commit.update(name.as_bytes());
            commit.update(bytes);
            let sha256 = hex(&Sha256::digest(bytes));
            let is_lfs = name.ends_with(LFS_EXTENSION);
            if is_lfs {
                siblings.push(json!({
                    "rfilename": name,
                    "size": bytes.len(),
                    "blobId": git_blob_sha1(b"large file pointer"),
                    "lfs": { "sha256": sha256, "size": bytes.len(), "pointerSize": 134 },
                }));
            } else {
                siblings.push(json!({ "rfilename": name, "size": bytes.len(), "blobId": git_blob_sha1(bytes) }));
            }
            let mut prefix = String::new();
            let segments = name.split('/').collect::<Vec<_>>();
            for segment in &segments[..segments.len().saturating_sub(1)] {
                if !prefix.is_empty() {
                    prefix.push('/');
                }
                prefix.push_str(segment);
                directories.insert(prefix.clone());
            }
            ms_files.push(json!({
                "Path": name,
                "Type": "blob",
                "IsLFS": is_lfs,
                "Size": bytes.len(),
                "Sha256": sha256,
            }));
        }
        for directory in directories {
            ms_files.insert(
                0,
                json!({
                    "Path": directory,
                    "Type": "tree",
                    "IsLFS": false,
                    "Size": 0,
                    "Sha256": "",
                }),
            );
        }
        let commit = hex(&commit.finalize());
        self.document(
            &format!("/api/models/{repository}/revision/{commit}"),
            StatusCode::OK,
            &json!({ "id": repository, "sha": commit, "siblings": siblings }),
        );
        self.document(
            &Self::modelscope_manifest_target(repository, &commit),
            StatusCode::OK,
            &json!({
                "Code": 200,
                "Success": true,
                "Message": "success",
                "Data": {
                    "Files": ms_files,
                    "LatestCommitter": {
                        "ShortId": &commit[..8],
                    },
                },
            }),
        );
        for (name, bytes) in files {
            let route = Route::File {
                bytes: Arc::from(*bytes),
            };
            self.server.route(&Self::file_path(repository, &commit, name), route.clone());
            self.server.route(&Self::modelscope_file_path(repository, &commit, name), route);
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

    pub fn modelscope_commit_requests(
        &self,
        repository: &str,
        commit: &str,
    ) -> Vec<Request> {
        let expected_path = format!("/api/v1/models/{repository}/repo/files");
        let expected_query = format!("Revision={commit}&Recursive=True");
        self.server
            .requests()
            .into_iter()
            .filter(|request| {
                request.path == expected_path && request.query.as_deref() == Some(expected_query.as_str())
            })
            .collect()
    }

    pub fn file_requests(
        &self,
        repository: &str,
        commit: &str,
        name: &str,
    ) -> Vec<Request> {
        self.requests_to(&Self::file_path(repository, commit, name))
    }

    pub fn modelscope_file_requests(
        &self,
        repository: &str,
        commit: &str,
        name: &str,
    ) -> Vec<Request> {
        self.requests_to(&Self::modelscope_file_path(repository, commit, name))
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

    fn modelscope_manifest_target(
        repository: &str,
        commit: &str,
    ) -> String {
        format!("/api/v1/models/{repository}/repo/files?Revision={commit}&Recursive=True")
    }

    fn modelscope_file_path(
        repository: &str,
        commit: &str,
        name: &str,
    ) -> String {
        format!("/models/{repository}/resolve/{commit}/{name}")
    }
}

fn catalog(entries: &[CatalogEntry]) -> Value {
    let models = entries
        .iter()
        .map(|entry| {
            let name = entry.repository.rsplit('/').next().unwrap_or(&entry.repository).to_lowercase();
            let mut repository = serde_json::Map::from_iter([
                ("identifier".to_string(), json!(entry.repository)),
                ("commit_hash".to_string(), json!(entry.commit)),
            ]);
            if let Some(provider) = &entry.provider {
                repository.insert("type".to_string(), json!(provider));
            }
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
                        "repository": repository,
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
