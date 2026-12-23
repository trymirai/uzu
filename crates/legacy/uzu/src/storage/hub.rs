use std::time::Duration;

use download_manager::BearerToken;
use reqwest::{Client, Url, header::AUTHORIZATION};
use serde::Deserialize;
use shoji::types::model::RegistryProvider;

use super::{
    hash::{ContentHash, is_lower_hex},
    layout::is_checkout_path,
    manifest::{Manifest, ManifestFile},
};

pub const HUGGING_FACE_URL: &str = "https://huggingface.co";
pub const MODELSCOPE_URL: &str = "https://modelscope.cn";

const MANIFEST_TIMEOUT: Duration = Duration::from_secs(15);

/// Where model repositories live: what a commit contains and where its files are served.
pub struct Hub {
    client: Client,
    huggingface: Url,
    huggingface_token: Option<BearerToken>,
    modelscope: Url,
}

#[derive(Deserialize)]
struct HfRevision {
    sha: String,
    siblings: Vec<HfSibling>,
}

#[derive(Deserialize)]
struct HfSibling {
    rfilename: String,
    size: Option<u64>,
    #[serde(rename = "blobId")]
    blob_id: Option<String>,
    lfs: Option<HfLargeFile>,
}

#[derive(Deserialize)]
struct HfLargeFile {
    sha256: String,
    size: u64,
}

#[derive(Deserialize)]
#[serde(rename_all = "PascalCase")]
struct ModelScopeResponse {
    #[serde(default)]
    success: bool,
    message: Option<String>,
    data: Option<ModelScopeData>,
}

#[derive(Deserialize)]
#[serde(rename_all = "PascalCase")]
struct ModelScopeData {
    files: Vec<ModelScopeFile>,
    latest_committer: Option<ModelScopeCommitter>,
}

#[derive(Deserialize)]
#[serde(rename_all = "PascalCase")]
struct ModelScopeCommitter {
    #[serde(default)]
    short_id: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "PascalCase")]
struct ModelScopeFile {
    path: String,
    #[serde(rename = "Type")]
    kind: String,
    size: Option<u64>,
    sha256: Option<String>,
}

impl Hub {
    pub fn new(
        huggingface_url: &str,
        huggingface_token: Option<BearerToken>,
        modelscope_url: &str,
    ) -> Result<Self, String> {
        let huggingface = parse_endpoint(huggingface_url)?;
        let modelscope = parse_endpoint(modelscope_url)?;
        Ok(Self {
            client: Client::new(),
            huggingface,
            huggingface_token,
            modelscope,
        })
    }

    pub fn token(
        &self,
        provider: RegistryProvider,
    ) -> Option<&BearerToken> {
        match provider {
            RegistryProvider::HuggingFace => self.huggingface_token.as_ref(),
            RegistryProvider::ModelScope => None,
        }
    }

    pub async fn manifest(
        &self,
        provider: RegistryProvider,
        repository: &str,
        commit: &str,
    ) -> Result<Manifest, String> {
        match provider {
            RegistryProvider::HuggingFace => self.huggingface_manifest(repository, commit).await,
            RegistryProvider::ModelScope => self.modelscope_manifest(repository, commit).await,
        }
    }

    async fn huggingface_manifest(
        &self,
        repository: &str,
        commit: &str,
    ) -> Result<Manifest, String> {
        let mut url = Self::url(
            &self.huggingface,
            ["api", "models"].into_iter().chain(repository.split('/')).chain(["revision", commit]),
        );
        url.set_query(Some("blobs=true"));
        let mut request = self.client.get(url).timeout(MANIFEST_TIMEOUT);
        if let Some(token) = &self.huggingface_token {
            request = request.header(AUTHORIZATION, token.header_value());
        }
        let response =
            request.send().await.and_then(|response| response.error_for_status()).map_err(|error| error.to_string())?;
        let revision: HfRevision = response.json().await.map_err(|error| error.to_string())?;
        if revision.sha != commit {
            return Err(format!("the hub resolved {commit} to {}", revision.sha));
        }
        let files = revision
            .siblings
            .into_iter()
            .map(|sibling| {
                let path = sibling.rfilename;
                if !is_checkout_path(&path) {
                    return Err(format!("unusable file path {path}"));
                }
                let (size, hash) = match (sibling.lfs, sibling.blob_id) {
                    (Some(large), _) if is_lower_hex(&large.sha256, 64) => {
                        (Some(large.size), ContentHash::Sha256(large.sha256))
                    },
                    (None, Some(blob_id)) if is_lower_hex(&blob_id, 40) => {
                        (sibling.size, ContentHash::GitBlobSha1(blob_id))
                    },
                    _ => return Err(format!("the hub gave no content hash for {path}")),
                };
                Ok(ManifestFile {
                    size: size.ok_or_else(|| format!("the hub gave no size for {path}"))?,
                    path,
                    hash,
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Manifest {
            commit: revision.sha,
            files,
        })
    }

    async fn modelscope_manifest(
        &self,
        repository: &str,
        commit: &str,
    ) -> Result<Manifest, String> {
        let mut url = Self::url(
            &self.modelscope,
            ["api", "v1", "models"].into_iter().chain(repository.split('/')).chain(["repo", "files"]),
        );
        url.query_pairs_mut().append_pair("Revision", commit).append_pair("Recursive", "True");
        let response = self
            .client
            .get(url)
            .timeout(MANIFEST_TIMEOUT)
            .send()
            .await
            .and_then(|response| response.error_for_status())
            .map_err(|error| error.to_string())?;
        let response: ModelScopeResponse = response.json().await.map_err(|error| error.to_string())?;
        if !response.success {
            return Err(response.message.unwrap_or_else(|| "ModelScope returned an unsuccessful response".to_string()));
        }
        let data = response.data.ok_or_else(|| "ModelScope returned no data".to_string())?;
        if let Some(short_id) =
            data.latest_committer.as_ref().map(|committer| committer.short_id.as_str()).filter(|id| !id.is_empty())
            && !commit.starts_with(short_id)
        {
            return Err(format!("the hub resolved {commit} to {short_id}"));
        }
        let mut files = Vec::new();
        for entry in data.files {
            if entry.kind == "tree" {
                continue;
            }
            if entry.kind != "blob" {
                return Err(format!("the hub returned unsupported entry type {} for {}", entry.kind, entry.path));
            }
            let path = entry.path;
            if !is_checkout_path(&path) {
                return Err(format!("unusable file path {path}"));
            }
            let sha256 = entry
                .sha256
                .filter(|sha| is_lower_hex(sha, 64))
                .ok_or_else(|| format!("the hub gave no content hash for {path}"))?;
            let size = entry.size.ok_or_else(|| format!("the hub gave no size for {path}"))?;
            files.push(ManifestFile {
                path,
                size,
                hash: ContentHash::Sha256(sha256),
            });
        }
        Ok(Manifest {
            commit: commit.to_string(),
            files,
        })
    }

    pub fn file_url(
        &self,
        provider: RegistryProvider,
        repository: &str,
        commit: &str,
        path: &str,
    ) -> String {
        match provider {
            RegistryProvider::HuggingFace => {
                Self::url(&self.huggingface, repository.split('/').chain(["resolve", commit]).chain(path.split('/')))
                    .into()
            },
            RegistryProvider::ModelScope => Self::url(
                &self.modelscope,
                ["models"].into_iter().chain(repository.split('/')).chain(["resolve", commit]).chain(path.split('/')),
            )
            .into(),
        }
    }

    fn url<'a>(
        endpoint: &Url,
        segments: impl Iterator<Item = &'a str>,
    ) -> Url {
        let mut url = endpoint.clone();
        url.path_segments_mut().expect("the endpoint was checked to be a base URL").pop_if_empty().extend(segments);
        url
    }
}

fn parse_endpoint(endpoint: &str) -> Result<Url, String> {
    let url = Url::parse(endpoint).map_err(|error| format!("invalid hub URL {endpoint}: {error}"))?;
    if url.cannot_be_a_base() {
        return Err(format!("invalid hub URL {endpoint}"));
    }
    Ok(url)
}
