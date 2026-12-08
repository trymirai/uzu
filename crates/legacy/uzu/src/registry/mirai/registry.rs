use std::{
    future::Future,
    io,
    path::{Path, PathBuf},
    pin::Pin,
    sync::{Arc, Mutex},
};

use bon::bon;
use download_manager::BearerToken;
use futures::{StreamExt, stream};
use kiban::{
    fs::asyn::{read_to_string, remove_file, rename, write},
    rt::MakeSendFuture,
};
use nagare::api::{Client, Error as ApiError};
use shoji::{
    traits::Registry as RegistryTrait,
    types::model::{Model, ModelAccessibility, ModelSource},
};

use super::{
    api::{HUGGING_FACE_URL, REGISTRY_URL},
    backend::Backend,
    fetch_models::{CatalogDevice, FetchModels},
    hugging_face::{HuggingFace, is_lower_hex},
};
use crate::registry::RegistryError;

const CONCURRENT_RESOLUTIONS: usize = 8;

pub struct Registry {
    device: CatalogDevice,
    backends: Vec<Backend>,
    include_traces: bool,
    cache_path: PathBuf,
    client: Client,
    hugging_face: HuggingFace,
    snapshot: Mutex<Option<(Vec<Model>, bool)>>,
}

#[bon]
impl Registry {
    #[builder]
    pub async fn new(
        api_key: Option<String>,
        huggingface_api_key: Option<BearerToken>,
        backends: Vec<Backend>,
        #[builder(default)] include_traces: bool,
        cache_path: PathBuf,
        #[builder(default = REGISTRY_URL.to_string(), into)] registry_url: String,
        #[builder(default = HUGGING_FACE_URL.to_string(), into)] hugging_face_url: String,
    ) -> Result<Self, RegistryError> {
        let client = Client::builder().base_url(registry_url).maybe_bearer_token(api_key).build().map_err(|error| {
            RegistryError::UnableToCreate {
                message: error.to_string(),
            }
        })?;
        let hugging_face =
            HuggingFace::builder().endpoint(hugging_face_url).maybe_token(huggingface_api_key).build()?;
        // The disk cache is shared by different engine versions. Never publish
        // another toolchain's descriptors or non-Hugging Face entries, even while
        // the catalog is offline.
        let snapshot = Self::load_registry(&cache_path).await.ok().map(|mut models| {
            models.retain(|model| {
                backends.iter().any(|backend| backend.supports_model(model))
                    && is_supported_cached_model(&hugging_face, model)
            });
            prioritize_featured_families(&mut models);
            (models, false)
        });

        Ok(Self {
            device: CatalogDevice::current(),
            backends,
            include_traces,
            cache_path,
            client,
            hugging_face,
            snapshot: Mutex::new(snapshot),
        })
    }
}

impl RegistryTrait for Registry {
    type Error = RegistryError;

    fn identifier(&self) -> String {
        "mirai".to_string()
    }

    fn models(&self) -> Pin<Box<dyn Future<Output = Result<Vec<Model>, RegistryError>> + Send + '_>> {
        Box::pin(async { Ok(self.listing().await?.0) })
    }

    fn listing(&self) -> Pin<Box<dyn Future<Output = Result<(Vec<Model>, bool), RegistryError>> + Send + '_>> {
        Box::pin(async {
            if let Some(listing) = self.cached_listing() {
                return Ok(listing);
            }
            self.refresh_listing(Arc::new(|| {})).await
        })
    }

    fn cached_listing(&self) -> Option<(Vec<Model>, bool)> {
        self.snapshot.lock().expect("Mirai registry snapshot mutex poisoned").clone()
    }

    fn refresh_listing(
        &self,
        on_update: Arc<dyn Fn() + Send + Sync>,
    ) -> Pin<Box<dyn Future<Output = Result<(Vec<Model>, bool), RegistryError>> + Send + '_>> {
        Box::pin(MakeSendFuture::new(async move {
            let cached = self.cached_listing().map(|(models, _)| models).unwrap_or_default();
            if !cached.is_empty() {
                self.publish((cached.clone(), false), &on_update);
            }
            let mut models = self.fetch_models().await.map_err(|error| RegistryError::UnableToGetModels {
                message: error.to_string(),
            })?;
            models.retain(|model| {
                self.backends.iter().any(|backend| backend.supports_model(model)) && is_supported_registry_model(model)
            });
            prioritize_featured_families(&mut models);
            let listing = self.resolve(models, cached, &on_update).await;
            if let Err(error) = self.save_registry(&listing.0).await {
                tracing::warn!(?error, "failed to save Mirai registry");
            }
            self.publish(listing.clone(), &on_update);
            Ok(listing)
        }))
    }
}

impl Registry {
    async fn fetch_models(&self) -> Result<Vec<Model>, ApiError> {
        let request = FetchModels::builder()
            .device(self.device.clone())
            .backends(self.backends.clone())
            .include_traces(self.include_traces)
            .show_all(cfg!(target_family = "wasm") || std::env::var("UZU_REGISTRY_SHOW_ALL").is_ok())
            .build();
        let response = self.client.call::<FetchModels>(&request).await?;
        response.models().ok_or_else(|| ApiError::Decode("response contained no models".to_string()))
    }

    async fn resolve(
        &self,
        models: Vec<Model>,
        cached: Vec<Model>,
        on_update: &Arc<dyn Fn() + Send + Sync>,
    ) -> (Vec<Model>, bool) {
        // Keep the last usable descriptor while a new revision's files resolve.
        // A failed lookup must not remove another already downloaded model.
        let mut resolved: Vec<Option<Model>> = models
            .iter()
            .map(|model| cached.iter().find(|previous| previous.identifier == model.identifier).cloned())
            .collect();
        let snapshot = |resolved: &[Option<Model>]| resolved.iter().flatten().cloned().collect::<Vec<_>>();
        self.publish((snapshot(&resolved), false), on_update);
        let cached = &cached;
        let mut pending = stream::iter(models.into_iter().enumerate())
            .map(|(index, model)| async move { (index, self.resolve_model(model, cached).await) })
            .buffer_unordered(CONCURRENT_RESOLUTIONS);
        let mut complete = true;
        while let Some((index, model)) = pending.next().await {
            if let Some(model) = model {
                resolved[index] = Some(model);
                self.publish((snapshot(&resolved), false), on_update);
            } else {
                complete = false;
            }
        }
        (snapshot(&resolved), complete)
    }

    fn publish(
        &self,
        listing: (Vec<Model>, bool),
        on_update: &Arc<dyn Fn() + Send + Sync>,
    ) {
        *self.snapshot.lock().expect("Mirai registry snapshot mutex poisoned") = Some(listing);
        on_update();
    }

    async fn resolve_model(
        &self,
        mut model: Model,
        cached: &[Model],
    ) -> Option<Model> {
        let ModelAccessibility::OnDevice {
            source:
                ModelSource::Registry {
                    repository,
                    files,
                    ..
                },
        } = &mut model.accessibility
        else {
            return Some(model);
        };
        let Some(repository) = repository.as_mut() else {
            tracing::warn!(model = %model.identifier, "skipping registry model without Hugging Face repository");
            return None;
        };
        if repository.commit_hash.as_deref().is_none_or(str::is_empty) {
            tracing::warn!(model = %model.identifier, "skipping unpinned Hugging Face model");
            return None;
        }
        let pinned_to_commit = repository.commit_hash.as_deref().is_some_and(|revision| is_lower_hex(revision, 40));
        let previous = cached.iter().filter(|_| pinned_to_commit).find_map(|previous| match &previous.accessibility {
            ModelAccessibility::OnDevice {
                source:
                    ModelSource::Registry {
                        repository: Some(previous_repository),
                        files,
                        ..
                    },
            } if previous_repository == repository && self.hugging_face.serves(files) => Some(files.clone()),
            _ => None,
        });
        match previous {
            Some(cached_files) => *files = cached_files,
            None => match self.hugging_face.resolve(repository).await {
                Ok((commit, resolved_files)) => {
                    repository.commit_hash = Some(commit);
                    *files = resolved_files;
                },
                Err(error) => {
                    tracing::warn!(?error, model = %model.identifier, "skipping model with unresolved Hugging Face files");
                    return None;
                },
            },
        }
        Some(model)
    }

    async fn save_registry(
        &self,
        models: &[Model],
    ) -> io::Result<()> {
        let temporary = self.cache_path.join(format!(".registry-{}.json", uuid::Uuid::new_v4()));
        let saved = async {
            let contents = serde_json::to_vec_pretty(models).map_err(io::Error::other)?;
            write(&temporary, contents).await?;
            rename(&temporary, self.cache_path.join("registry.json")).await
        }
        .await;
        if saved.is_err() {
            let _ = remove_file(temporary).await;
        }
        saved
    }

    async fn load_registry(cache_path: &Path) -> Result<Vec<Model>, RegistryError> {
        let contents = read_to_string(cache_path.join("registry.json")).await.map_err(|error| {
            RegistryError::UnableToGetModels {
                message: format!("Unable to read registry: {}", error),
            }
        })?;
        serde_json::from_str(&contents).map_err(|error| RegistryError::UnableToGetModels {
            message: format!("Unable to parse registry: {}", error),
        })
    }
}

fn is_supported_registry_model(model: &Model) -> bool {
    match &model.accessibility {
        ModelAccessibility::OnDevice {
            source: ModelSource::Registry {
                repository,
                ..
            },
        } => repository
            .as_ref()
            .and_then(|repository| repository.commit_hash.as_deref())
            .is_some_and(|rev| !rev.is_empty()),
        _ => true,
    }
}

fn is_supported_cached_model(
    hugging_face: &HuggingFace,
    model: &Model,
) -> bool {
    match &model.accessibility {
        ModelAccessibility::OnDevice {
            source:
                ModelSource::Registry {
                    repository,
                    files,
                    ..
                },
        } => {
            repository
                .as_ref()
                .and_then(|repository| repository.commit_hash.as_deref())
                .is_some_and(|revision| is_lower_hex(revision, 40))
                && hugging_face.serves(files)
        },
        _ => true,
    }
}

const FAMILY_ORDER: &[&str] = &["qwen4", "qwen3.8", "muse-glimmer", "qwen3.6", "qwen3.5", "lfm2.5", "d3-flash"];

fn prioritize_featured_families(models: &mut [Model]) {
    models.sort_by_key(|model| {
        let family_name = model
            .family
            .as_ref()
            .map(|family| family.identifier.rsplit(':').next().unwrap_or(family.identifier.as_str()));
        family_name
            .and_then(|name| FAMILY_ORDER.iter().position(|&expected| expected.eq_ignore_ascii_case(name)))
            .unwrap_or(FAMILY_ORDER.len())
    });
}
