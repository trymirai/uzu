use std::time::Duration;

use bon::bon;
use download_manager::BearerToken;
use reqwest::{Client, Url, header::AUTHORIZATION};
use shoji::types::basic::{File, Hash, HashMethod, Repository};

use super::{api::HUGGING_FACE_URL, hugging_face_model::HuggingFaceModel};
use crate::{helpers::same_origin, registry::RegistryError};

pub struct HuggingFace {
    client: Client,
    endpoint: Url,
    token: Option<BearerToken>,
}

#[bon]
impl HuggingFace {
    #[builder]
    pub fn new(
        #[builder(default = HUGGING_FACE_URL.to_string(), into)] endpoint: String,
        token: Option<BearerToken>,
    ) -> Result<Self, RegistryError> {
        let client = Client::builder().build().map_err(|error| RegistryError::UnableToCreate {
            message: error.to_string(),
        })?;
        let endpoint = Url::parse(&endpoint).map_err(|error| RegistryError::UnableToCreate {
            message: error.to_string(),
        })?;
        Ok(Self {
            client,
            endpoint,
            token,
        })
    }

    pub fn serves(
        &self,
        files: &[File],
    ) -> bool {
        !files.is_empty() && files.iter().all(|file| same_origin(&file.url, self.endpoint.as_str()))
    }

    pub async fn files(
        &self,
        repository: &Repository,
    ) -> Result<Vec<File>, RegistryError> {
        let revision = repository.commit_hash.as_deref().ok_or_else(|| RegistryError::UnableToGetModels {
            message: format!("{} has no revision", repository.identifier),
        })?;
        let mut metadata_url = self
            .url(["api", "models"].into_iter().chain(repository.identifier.split('/')).chain(["revision", revision]))?;
        metadata_url.set_query(Some("blobs=true"));
        let mut request = self.client.get(metadata_url).timeout(Duration::from_secs(30));
        if let Some(token) = &self.token {
            request = request.header(AUTHORIZATION, token.header_value());
        }
        #[cfg(not(target_os = "watchos"))]
        let response = request.send().await;
        #[cfg(target_os = "watchos")]
        let response = match request.build() {
            Ok(request) => Ok(nagare::api::url_session_execute(request).await.map_err(|error| {
                RegistryError::UnableToGetModels {
                    message: error.to_string(),
                }
            })?),
            Err(error) => Err(error),
        };
        let response = response.and_then(|response| response.error_for_status()).map_err(|error| {
            RegistryError::UnableToGetModels {
                message: error.to_string(),
            }
        })?;
        let model: HuggingFaceModel = response.json().await.map_err(|error| RegistryError::UnableToGetModels {
            message: error.to_string(),
        })?;
        let commit = model.sha.as_str();
        if !is_lower_hex(commit, 40) {
            return Err(RegistryError::UnableToGetModels {
                message: format!("Hugging Face returned invalid commit {commit} for {revision}"),
            });
        }
        let files = model
            .siblings
            .iter()
            .filter(|sibling| repository.paths.as_ref().is_none_or(|paths| paths.contains(&sibling.rfilename)))
            .map(|sibling| {
                let name = &sibling.rfilename;
                if name.contains(['\\', ':']) || name.split('/').any(|segment| matches!(segment, "" | "." | "..")) {
                    return Err(RegistryError::UnableToGetModels {
                        message: format!("invalid file name: {name}"),
                    });
                }
                let (size, hash) = match &sibling.lfs {
                    Some(lfs) => (
                        lfs.size.or(sibling.size),
                        lfs.sha256.as_deref().filter(|digest| is_lower_hex(digest, 64)).map(|digest| Hash {
                            method: HashMethod::Sha256,
                            value: digest.to_string(),
                        }),
                    ),
                    None => (
                        sibling.size,
                        sibling.blob_id.as_deref().filter(|digest| is_lower_hex(digest, 40)).map(|digest| Hash {
                            method: HashMethod::GitBlobSha1,
                            value: digest.to_string(),
                        }),
                    ),
                };
                let Some(size) = size else {
                    return Err(RegistryError::UnableToGetModels {
                        message: format!("Hugging Face is missing size for {name}"),
                    });
                };
                Ok(File {
                    url: self
                        .url(repository.identifier.split('/').chain(["resolve", commit]).chain(name.split('/')))?
                        .into(),
                    name: name.clone(),
                    size: i64::try_from(size).map_err(|_| RegistryError::UnableToGetModels {
                        message: format!("file size overflow for {name}"),
                    })?,
                    hashes: hash.into_iter().collect(),
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        if files.is_empty() {
            return Err(RegistryError::UnableToGetModels {
                message: format!("{} has no files at {revision}", repository.identifier),
            });
        }
        Ok(files)
    }

    fn url<'a>(
        &self,
        segments: impl Iterator<Item = &'a str>,
    ) -> Result<Url, RegistryError> {
        let mut url = self.endpoint.clone();
        url.path_segments_mut()
            .map_err(|_| RegistryError::UnableToGetModels {
                message: "invalid Hugging Face endpoint".to_string(),
            })?
            .clear()
            .extend(segments);
        Ok(url)
    }
}

pub fn is_lower_hex(
    value: &str,
    length: usize,
) -> bool {
    value.len() == length && value.bytes().all(|byte| byte.is_ascii_digit() || matches!(byte, b'a'..=b'f'))
}
