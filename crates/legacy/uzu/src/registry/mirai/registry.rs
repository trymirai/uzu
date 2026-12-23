use std::{
    future::Future,
    io,
    path::{Path, PathBuf},
    pin::Pin,
    sync::Arc,
};

use bon::bon;
use kiban::fs::asyn as fs;
use nagare::api::{Client, Error as ApiError};
use serde::{Deserialize, Serialize};
use shoji::{
    traits::Registry as RegistryTrait,
    types::model::{Model, RegistryProvider},
};

use super::{
    backend::Backend,
    device::CatalogDevice,
    mode::{OfflineReason, RegistryMode},
    request::FetchModels,
    response::Response,
};
use crate::{helpers::Lazy, registry::RegistryError};

pub const REGISTRY_URL: &str = "https://sdk.trymirai.com/api/v1";

const SAVED_CATALOG: &str = "registry.json";
const PROVIDER_OVERRIDE_ENV: &str = "UZU_REGISTRY_PROVIDER";

/// The Mirai model catalog.
///
/// Creating the registry starts the one request for the catalog; whatever needs the catalog waits
/// for it. An answer is saved, and the saved copy stands in when the server gives none. Once the
/// registry has a catalog, from either, it keeps it. While it has none it asks again whenever the
/// catalog is wanted.
pub struct Registry {
    catalog: Lazy<Arc<Catalog>, RegistryError>,
}

struct Catalog {
    models: Vec<Model>,
    mode: RegistryMode,
}

/// Where a catalog is loaded from.
struct Source {
    client: Client,
    request: FetchModels,
    backend: Backend,
    saved_path: PathBuf,
    provider_override: Option<RegistryProvider>,
}

/// The copy of the server's answer kept on disk, shared by every engine using the cache directory.
#[derive(Serialize, Deserialize)]
struct SavedCatalog {
    /// Catalogs differ between engines, so a copy only serves the engine it was requested for.
    backend: Backend,
    response: serde_json::Value,
}

#[bon]
impl Registry {
    #[builder]
    pub fn new(
        api_key: Option<String>,
        backend: Backend,
        #[builder(default)] include_traces: bool,
        /// The directory the catalog is saved in.
        cache_path: PathBuf,
        #[builder(default = REGISTRY_URL.to_string(), into)] registry_url: String,
        provider_override: Option<RegistryProvider>,
    ) -> Result<Self, RegistryError> {
        let provider_override = match provider_override {
            Some(provider) => Some(provider),
            None => env_provider_override()?,
        };
        let client = Client::builder().base_url(registry_url).maybe_bearer_token(api_key).build().map_err(|error| {
            RegistryError::UnableToCreate {
                message: error.to_string(),
            }
        })?;
        let request = FetchModels::builder()
            .device(CatalogDevice::current())
            .backends(vec![backend.clone()])
            .include_traces(include_traces)
            .show_all(cfg!(target_family = "wasm") || std::env::var("UZU_REGISTRY_SHOW_ALL").is_ok())
            .build();
        let source = Arc::new(Source {
            client,
            request,
            backend,
            saved_path: cache_path.join(SAVED_CATALOG),
            provider_override,
        });
        let catalog = Lazy::new(move || {
            let source = source.clone();
            async move { source.load().await.map(Arc::new) }
        });
        Ok(Self {
            catalog,
        })
    }
}

impl Registry {
    /// Whether the catalog came from the server or from the saved copy, once that is decided.
    pub async fn mode(&self) -> Result<RegistryMode, RegistryError> {
        Ok(self.catalog().await?.mode.clone())
    }

    async fn catalog(&self) -> Result<Arc<Catalog>, RegistryError> {
        self.catalog.get().await.unwrap_or_else(|| Err(RegistryError::stopped()))
    }
}

impl RegistryTrait for Registry {
    type Error = RegistryError;

    fn identifier(&self) -> String {
        "mirai".to_string()
    }

    fn models(&self) -> Pin<Box<dyn Future<Output = Result<Vec<Model>, RegistryError>> + Send + '_>> {
        Box::pin(async { Ok(self.catalog().await?.models.clone()) })
    }
}

impl Source {
    async fn load(&self) -> Result<Catalog, RegistryError> {
        load(&self.client, &self.request, &self.backend, &self.saved_path, self.provider_override).await
    }
}

async fn load(
    client: &Client,
    request: &FetchModels,
    backend: &Backend,
    saved_path: &Path,
    provider_override: Option<RegistryProvider>,
) -> Result<Catalog, RegistryError> {
    let reason = match fetch(client, request).await {
        Ok((raw, response)) => {
            let saved = SavedCatalog {
                backend: backend.clone(),
                response: raw,
            };
            if let Err(error) = save(&saved, saved_path).await {
                tracing::warn!(%error, path = %saved_path.display(), "unable to save the registry catalog");
            }
            return Ok(Catalog {
                models: response.models(backend, provider_override),
                mode: RegistryMode::Online {},
            });
        },
        Err(reason) => reason,
    };
    tracing::warn!(?reason, "registry catalog unavailable, using the saved copy");
    match saved(backend, saved_path).await {
        Ok(response) => Ok(Catalog {
            models: response.models(backend, provider_override),
            mode: RegistryMode::Offline {
                reason,
            },
        }),
        Err(saved_error) => {
            let fetch_error = match reason {
                OfflineReason::Unreachable {
                    message,
                } => format!("the registry server is unreachable ({message})"),
                OfflineReason::Failed {
                    message,
                } => format!("fetching the registry failed ({message})"),
            };
            Err(RegistryError::UnableToGetModels {
                message: format!("{fetch_error} and no saved catalog can be used instead ({saved_error})"),
            })
        },
    }
}

async fn fetch(
    client: &Client,
    request: &FetchModels,
) -> Result<(serde_json::Value, Response), OfflineReason> {
    let raw = client.call::<FetchModels>(request).await.map_err(|error| match error {
        ApiError::Timeout | ApiError::Network(_) => OfflineReason::Unreachable {
            message: error.to_string(),
        },
        ApiError::Http {
            ..
        }
        | ApiError::Decode(_) => OfflineReason::Failed {
            message: error.to_string(),
        },
    })?;
    let response = Response::deserialize(&raw).map_err(|error| OfflineReason::Failed {
        message: format!("invalid catalog: {error}"),
    })?;
    Ok((raw, response))
}

async fn saved(
    backend: &Backend,
    path: &Path,
) -> Result<Response, String> {
    let contents = fs::read(path).await.map_err(|error| error.to_string())?;
    let saved: SavedCatalog = serde_json::from_slice(&contents).map_err(|error| error.to_string())?;
    if saved.backend != *backend {
        return Err(format!(
            "it was saved for {} {}, not {} {}",
            saved.backend.identifier, saved.backend.version, backend.identifier, backend.version
        ));
    }
    Response::deserialize(&saved.response).map_err(|error| error.to_string())
}

/// Replaces the saved copy in one step, so a reader sees either the old one or the new one.
async fn save(
    saved: &SavedCatalog,
    path: &Path,
) -> io::Result<()> {
    if let Some(directory) = path.parent() {
        fs::create_dir_all(directory).await?;
    }
    let temporary = path.with_extension(format!("json.{}.tmp", uuid::Uuid::new_v4()));
    let replaced = async {
        fs::write_with_sync_all(&temporary, serde_json::to_vec(saved).map_err(io::Error::other)?).await?;
        fs::rename(&temporary, path).await
    }
    .await;
    if replaced.is_err() {
        let _ = fs::remove_file(&temporary).await;
    }
    replaced
}

fn env_provider_override() -> Result<Option<RegistryProvider>, RegistryError> {
    match std::env::var(PROVIDER_OVERRIDE_ENV) {
        Ok(value) => parse_provider_override(&value),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(error) => Err(RegistryError::UnableToCreate {
            message: format!("invalid {PROVIDER_OVERRIDE_ENV}: {error}"),
        }),
    }
}

fn parse_provider_override(value: &str) -> Result<Option<RegistryProvider>, RegistryError> {
    if value.is_empty() {
        return Ok(None);
    }
    value.parse::<RegistryProvider>().map(Some).map_err(|message| RegistryError::UnableToCreate {
        message: format!("invalid {PROVIDER_OVERRIDE_ENV}: {message}"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn provider_override_accepts_known_providers_and_rejects_others() {
        assert_eq!(parse_provider_override("").unwrap(), None);
        assert_eq!(parse_provider_override("huggingface").unwrap(), Some(RegistryProvider::HuggingFace));
        assert_eq!(parse_provider_override("modelscope").unwrap(), Some(RegistryProvider::ModelScope));
        assert!(parse_provider_override("hf").is_err());
        assert!(parse_provider_override("github").is_err());
    }
}
