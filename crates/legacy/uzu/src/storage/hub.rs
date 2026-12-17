use std::time::Duration;

use download_manager::BearerToken;
use reqwest::{Client, Url, header::AUTHORIZATION};
use serde::Deserialize;

use super::{
    hash::{ContentHash, is_lower_hex},
    layout::is_checkout_path,
    manifest::{Manifest, ManifestFile},
};

pub const HUGGING_FACE_URL: &str = "https://huggingface.co";

const MANIFEST_TIMEOUT: Duration = Duration::from_secs(15);

/// The Hugging Face hub: what a commit of a repository contains and where its files are served.
pub struct Hub {
    client: Client,
    endpoint: Url,
    token: Option<BearerToken>,
}

#[derive(Deserialize)]
struct Revision {
    sha: String,
    siblings: Vec<Sibling>,
}

#[derive(Deserialize)]
struct Sibling {
    rfilename: String,
    size: Option<u64>,
    #[serde(rename = "blobId")]
    blob_id: Option<String>,
    lfs: Option<LargeFile>,
}

#[derive(Deserialize)]
struct LargeFile {
    sha256: String,
    size: u64,
}

impl Hub {
    pub fn new(
        endpoint: &str,
        token: Option<BearerToken>,
    ) -> Result<Self, String> {
        let endpoint = Url::parse(endpoint).map_err(|error| format!("invalid hub URL {endpoint}: {error}"))?;
        if endpoint.cannot_be_a_base() {
            return Err(format!("invalid hub URL {endpoint}"));
        }
        Ok(Self {
            client: Client::new(),
            endpoint,
            token,
        })
    }

    pub fn token(&self) -> Option<&BearerToken> {
        self.token.as_ref()
    }

    pub async fn manifest(
        &self,
        repository: &str,
        commit: &str,
    ) -> Result<Manifest, String> {
        let mut url = self.url(["api", "models"].into_iter().chain(repository.split('/')).chain(["revision", commit]));
        url.set_query(Some("blobs=true"));
        let mut request = self.client.get(url).timeout(MANIFEST_TIMEOUT);
        if let Some(token) = &self.token {
            request = request.header(AUTHORIZATION, token.header_value());
        }
        let response =
            request.send().await.and_then(|response| response.error_for_status()).map_err(|error| error.to_string())?;
        let revision: Revision = response.json().await.map_err(|error| error.to_string())?;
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

    pub fn file_url(
        &self,
        repository: &str,
        commit: &str,
        path: &str,
    ) -> String {
        self.url(repository.split('/').chain(["resolve", commit]).chain(path.split('/'))).into()
    }

    fn url<'a>(
        &self,
        segments: impl Iterator<Item = &'a str>,
    ) -> Url {
        let mut url = self.endpoint.clone();
        url.path_segments_mut().expect("the endpoint was checked to be a base URL").pop_if_empty().extend(segments);
        url
    }
}
