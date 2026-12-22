pub mod bridge;
mod callback;
pub mod config;
mod downloader;
mod downloader_stream;
mod error;
mod model_info;
mod sampling;
#[cfg(test)]
mod tests;

use std::{collections::HashMap, path::PathBuf, sync::Arc};

#[cfg(not(target_family = "wasm"))]
use backend_remote::openai::Backend as OpenAIBackend;
pub use callback::{EngineCallback, EngineCallbackType};
pub use config::EngineConfig;
pub use downloader::Downloader;
pub use downloader_stream::DownloaderStream;
pub use error::EngineError;
use futures::future::join_all;
use indexmap::IndexSet;
use kiban::rt::RuntimeHandle;
pub use model_info::ChatModelInfo;
use nagare::{
    chat::{ChatInstance, ChatSession},
    decision::DecisionSession,
};
#[cfg(not(target_family = "wasm"))]
use nagare::{classification::ClassificationSession, text_to_speech::TextToSpeechSession};
use shoji::{
    traits::{Backend, Registry},
    types::{
        model::{Checkpoint, Model, ModelFamily, ModelIdentifier, ModelRegistry, ModelVendor},
        session::chat::ChatConfig,
    },
};
use tokio_stream::{StreamExt, wrappers::BroadcastStream};

#[cfg(not(target_family = "wasm"))]
use crate::registry::openai::{Config as OpenAIConfig, Registry as OpenAIRegistry};
use crate::{
    engine::bridge::UzuLlmBackend,
    helpers::SharedAccess,
    registry::{
        RegistryError, Snapshot,
        local::{Config as LocalRegistryConfig, Registry as LocalRegistry},
        mirai::{Backend as MiraiBackend, REGISTRY_URL, Registry as MiraiRegistry, RegistryMode},
    },
    storage::{
        BearerToken, Config as StorageConfig, DownloadState, HUGGING_FACE_URL, MODELSCOPE_URL, Storage, StorageError,
    },
};

type SharedRegistry = Arc<dyn Registry<Error = RegistryError>>;

#[mirai_bindings::export(Class)]
#[derive(Clone)]
pub struct Engine {
    /// Each starts listing its models when it is added, and answers from the listing it got.
    registries: SharedAccess<Vec<SharedRegistry>>,
    mirai: Option<Arc<MiraiRegistry>>,
    storage: Option<Arc<Storage>>,
    measure_energy: bool,
    backends: SharedAccess<HashMap<String, Arc<dyn Backend>>>,
    callback: SharedAccess<Option<Arc<EngineCallback>>>,
}

impl Engine {
    /// Creates the engine without waiting for any model catalog: registries start listing their
    /// models here, and whatever needs a listing waits for it. A registry keeps the listing it
    /// got for as long as the engine lives; one that got none tries again when next asked.
    pub async fn new(config: EngineConfig) -> Result<Self, EngineError> {
        Self::new_with_endpoints(config, REGISTRY_URL, HUGGING_FACE_URL, MODELSCOPE_URL).await
    }

    async fn new_with_endpoints(
        config: EngineConfig,
        registry_url: &str,
        hugging_face_url: &str,
        modelscope_url: &str,
    ) -> Result<Self, EngineError> {
        let runtime_handle = RuntimeHandle::try_current().map_err(|error| EngineError::TokioError {
            message: error.to_string(),
        })?;

        let discover_catalogs = config.base_path.is_some();
        let managed_path = config.base_path.filter(|_| config.use_mirai_registry).map(PathBuf::from);

        let uzu_backend = UzuLlmBackend::new();
        let uzu_backend_identifier = uzu_backend.identifier();
        let uzu_backend_version = uzu_backend.version();
        let mut backends: HashMap<String, Arc<dyn Backend>> = HashMap::new();
        backends.insert(uzu_backend_identifier.clone(), Arc::new(uzu_backend));
        let mut registries: Vec<SharedRegistry> = Vec::new();

        let mut mirai = None;
        let mut storage = None;
        if let Some(managed_path) = managed_path {
            // The storage comes first: it refuses a directory in a format this engine does not
            // know, and then nothing else may touch the directory either.
            let models = Arc::new(
                Storage::new(
                    runtime_handle,
                    StorageConfig {
                        base_path: managed_path.clone(),
                        mode: config.storage_mode,
                        download_manager_type: config.download_manager_type,
                        huggingface_url: hugging_face_url.to_string(),
                        huggingface_api_key: config.huggingface_api_key.map(BearerToken::from),
                        modelscope_url: modelscope_url.to_string(),
                    },
                )
                .await?,
            );
            let registry = Arc::new(
                MiraiRegistry::builder()
                    .maybe_api_key(config.mirai_api_key)
                    .backend(MiraiBackend {
                        identifier: uzu_backend_identifier.clone(),
                        version: uzu_backend_version.clone(),
                    })
                    .cache_path(managed_path)
                    .registry_url(registry_url)
                    .build()?,
            );
            registries.push(registry.clone());
            kiban::rt::spawn({
                let (registry, models) = (registry.clone(), Arc::downgrade(&models));
                async move {
                    // Only a catalog says which of the stored models this engine has a use for.
                    if let Ok(listed) = registry.models().await
                        && let Some(models) = models.upgrade()
                    {
                        models.retain(&listed).await;
                    }
                }
            });
            mirai = Some(registry);
            storage = Some(models);
        }

        if let Some(local_path) = config.local_path.filter(|_| discover_catalogs) {
            let local_registry = LocalRegistry::new(LocalRegistryConfig::new(
                uzu_backend_identifier.clone(),
                uzu_backend_version.clone(),
                local_path,
            ))
            .await?;
            registries.push(Arc::new(Snapshot::new(Box::new(local_registry))));
        }

        #[cfg(not(target_family = "wasm"))]
        {
            let mut openai_configs: Vec<OpenAIConfig> = vec![];
            if config.allow_ollama_usage {
                openai_configs.push(OpenAIConfig::ollama());
            }
            if config.allow_lmstudio_usage {
                openai_configs.push(OpenAIConfig::lmstudio());
            }
            if let Some(openai_api_key) = config.openai_api_key {
                openai_configs.push(OpenAIConfig::openai(openai_api_key));
            }
            if let Some(anthropic_api_key) = config.anthropic_api_key {
                openai_configs.push(OpenAIConfig::anthropic(anthropic_api_key));
            }
            if let Some(gemini_api_key) = config.gemini_api_key {
                openai_configs.push(OpenAIConfig::gemini(gemini_api_key));
            }
            if let Some(xai_api_key) = config.xai_api_key {
                openai_configs.push(OpenAIConfig::xai(xai_api_key));
            }
            if let Some(baseten_api_key) = config.baseten_api_key {
                openai_configs.push(OpenAIConfig::baseten(baseten_api_key));
            }
            if let Some(openrouter_api_key) = config.openrouter_api_key {
                openai_configs.push(OpenAIConfig::openrouter(openrouter_api_key));
            }
            for config in openai_configs {
                if discover_catalogs {
                    registries.push(Arc::new(Snapshot::new(Box::new(OpenAIRegistry::new(config.clone())?))));
                }
                let backend = OpenAIBackend::new(config.into()).map_err(|_| EngineError::UnableToCreateBackend {})?;
                backends.insert(backend.identifier(), Arc::new(backend));
            }
        }

        let engine = Self {
            registries: SharedAccess::new(registries),
            mirai,
            storage,
            measure_energy: config.measure_energy,
            backends: SharedAccess::new(backends),
            callback: SharedAccess::new(None),
        };
        engine.spawn_storage_listener();
        Ok(engine)
    }

    pub fn toolchain_version() -> String {
        uzu_engine::TOOLCHAIN_VERSION.to_string()
    }

    pub fn version() -> String {
        uzu_engine::VERSION.to_string()
    }
}

#[mirai_bindings::export(Implementation)]
impl Engine {
    #[mirai_bindings::export(Method(Factory))]
    pub async fn create(config: EngineConfig) -> Result<Self, EngineError> {
        Self::new(config).await
    }
}

#[mirai_bindings::export(Implementation)]
impl Engine {
    /// Registers a callback that runs whenever the download state of a model changes.
    #[mirai_bindings::export(Method)]
    pub async fn register_callback(
        &self,
        callback: &EngineCallback,
    ) -> Result<(), EngineError> {
        self.callback.lock().await.replace(Arc::new(callback.clone()));
        Ok(())
    }
}

impl Engine {
    /// Adds a registry. It is asked for its models now, and the listing it gives is kept.
    pub async fn add_registry(
        &self,
        registry: Box<dyn Registry<Error = RegistryError>>,
    ) -> Result<(), EngineError> {
        let mut registries = self.registries.lock().await;
        let identifier = registry.identifier();
        if registries.iter().any(|registered| registered.identifier() == identifier) {
            return Err(RegistryError::UnableToAddRegistry {
                identifier,
            }
            .into());
        }
        registries.push(Arc::new(Snapshot::new(registry)));
        Ok(())
    }

    pub async fn add_backend(
        &self,
        backend: Arc<dyn Backend>,
    ) {
        self.backends.lock().await.insert(backend.identifier(), backend);
    }
}

#[mirai_bindings::export(Implementation)]
impl Engine {
    #[mirai_bindings::export(Method)]
    pub async fn remove_registry(
        &self,
        registry_identifier: String,
    ) -> Result<(), EngineError> {
        self.registries.lock().await.retain(|registry| registry.identifier() != registry_identifier);
        Ok(())
    }

    #[mirai_bindings::export(Method)]
    pub async fn remove_backend(
        &self,
        identifier: String,
    ) {
        self.backends.lock().await.remove(&identifier);
    }
}

#[mirai_bindings::export(Implementation)]
impl Engine {
    /// Whether the Mirai catalog came from the registry server or from the copy saved by an
    /// earlier run, and why. `None` when the engine does not use the Mirai registry.
    /// Fails when the server gave no catalog and there is no saved copy to use instead; asking
    /// again then tries again.
    #[mirai_bindings::export(Method(Getter))]
    pub async fn registry_mode(&self) -> Result<Option<RegistryMode>, EngineError> {
        match &self.mirai {
            Some(registry) => Ok(Some(registry.mode().await?)),
            None => Ok(None),
        }
    }

    /// The models of every registry. A registry that failed to list its models contributes none;
    /// when every registry failed, so does this. Calling this again asks the registries that
    /// failed once more, and only those.
    #[mirai_bindings::export(Method(Getter))]
    pub async fn models(&self) -> Result<Vec<Model>, EngineError> {
        let registries = self.registries.lock().await.clone();
        let listings = join_all(registries.iter().map(|registry| registry.models())).await;
        let failed = !listings.is_empty() && listings.iter().all(Result::is_err);
        let mut models = Vec::new();
        for listing in listings {
            match listing {
                Ok(listing) => models.extend(listing),
                Err(error) if failed => return Err(error.into()),
                Err(_) => {},
            }
        }
        Ok(models)
    }

    #[mirai_bindings::export(Method(Getter))]
    pub async fn models_on_device(&self) -> Result<Vec<Model>, EngineError> {
        Ok(self.models().await?.into_iter().filter(|model| model.is_on_device()).collect())
    }

    #[mirai_bindings::export(Method(Getter))]
    pub async fn models_remote(&self) -> Result<Vec<Model>, EngineError> {
        Ok(self.models().await?.into_iter().filter(|model| model.is_remote()).collect())
    }

    #[mirai_bindings::export(Method(Getter))]
    pub async fn models_downloadable(&self) -> Result<Vec<Model>, EngineError> {
        Ok(self.models().await?.into_iter().filter(|model| model.is_downloadable()).collect())
    }

    #[mirai_bindings::export(Method(Getter))]
    pub async fn models_for_chat(&self) -> Result<Vec<Model>, EngineError> {
        Ok(self.models().await?.into_iter().filter(|model| model.is_chat_capable()).collect())
    }

    #[mirai_bindings::export(Method(Getter))]
    pub async fn models_for_classification(&self) -> Result<Vec<Model>, EngineError> {
        Ok(self.models().await?.into_iter().filter(|model| model.is_classification_capable()).collect())
    }

    #[mirai_bindings::export(Method(Getter))]
    pub async fn models_for_text_to_speech(&self) -> Result<Vec<Model>, EngineError> {
        Ok(self.models().await?.into_iter().filter(|model| model.is_text_to_speech_capable()).collect())
    }

    #[mirai_bindings::export(Method(Getter))]
    pub async fn models_for_translation(&self) -> Result<Vec<Model>, EngineError> {
        Ok(self.models().await?.into_iter().filter(|model| model.is_translation_capable()).collect())
    }

    #[mirai_bindings::export(Method(Getter))]
    pub async fn models_for_speculation(&self) -> Result<Vec<Model>, EngineError> {
        Ok(self.models().await?.into_iter().filter(|model| model.is_speculation_capable()).collect())
    }

    #[mirai_bindings::export(Method(Getter))]
    pub async fn model_registries(&self) -> Result<Vec<ModelRegistry>, EngineError> {
        let registries: Vec<_> = self
            .models()
            .await?
            .into_iter()
            .map(|model| model.registry.clone())
            .collect::<IndexSet<_>>()
            .into_iter()
            .collect();
        Ok(registries)
    }

    #[mirai_bindings::export(Method(Getter))]
    pub async fn model_vendors(&self) -> Result<Vec<ModelVendor>, EngineError> {
        let vendors: Vec<_> = self
            .model_families()
            .await?
            .into_iter()
            .map(|family| family.vendor.clone())
            .collect::<IndexSet<_>>()
            .into_iter()
            .collect();
        Ok(vendors)
    }

    #[mirai_bindings::export(Method)]
    pub async fn models_by_vendor(
        &self,
        vendor_identifier: String,
    ) -> Result<Vec<Model>, EngineError> {
        Ok(self
            .models()
            .await?
            .into_iter()
            .filter(|model| {
                model.family.as_ref().map(|family| family.vendor.identifier == vendor_identifier).unwrap_or(false)
            })
            .collect())
    }

    #[mirai_bindings::export(Method(Getter))]
    pub async fn model_families(&self) -> Result<Vec<ModelFamily>, EngineError> {
        let families: Vec<_> = self
            .models()
            .await?
            .into_iter()
            .filter_map(|model| model.family.clone())
            .collect::<IndexSet<_>>()
            .into_iter()
            .collect();
        Ok(families)
    }

    #[mirai_bindings::export(Method)]
    pub async fn models_by_family(
        &self,
        family_identifier: String,
    ) -> Result<Vec<Model>, EngineError> {
        Ok(self
            .models()
            .await?
            .into_iter()
            .filter(|model| model.family.as_ref().map(|family| family.identifier == family_identifier).unwrap_or(false))
            .collect())
    }
}

#[mirai_bindings::export(Implementation)]
impl Engine {
    /// The model a registry lists under this identifier, such as `trymirai/Qwen3.5-0.8B-M`.
    #[mirai_bindings::export(Method)]
    pub async fn model(
        &self,
        identifier: String,
    ) -> Result<Option<Model>, EngineError> {
        unique_model(&identifier, self.models().await?.into_iter().filter(|model| model.identifier == identifier))
    }

    /// Resolves what a person typed: a model identifier or a model directory.
    #[mirai_bindings::export(Method)]
    pub async fn resolve_model(
        &self,
        reference: String,
    ) -> Result<Option<Model>, EngineError> {
        let by_path = self.model_by_path(reference.clone()).await?;
        let models = match (self.models().await, &by_path) {
            (Ok(models), _) => models,
            // A directory can be opened without any catalog.
            (Err(_), Some(_)) => Vec::new(),
            (Err(error), None) => return Err(error),
        };
        // A directory that a registry also lists under its name is one model, not two.
        let listed = models
            .iter()
            .filter(|model| model.identifier == reference && by_path.as_ref() != Some(model))
            .cloned()
            .collect::<Vec<_>>();
        unique_model(&reference, listed.into_iter().chain(by_path))
    }

    /// The model in the directory at `path`, which the caller keeps in place while using it.
    #[mirai_bindings::export(Method)]
    pub async fn model_by_path(
        &self,
        path: String,
    ) -> Result<Option<Model>, EngineError> {
        if !kiban::fs::asyn::is_dir(&path).await {
            return Ok(None);
        }
        let backend = UzuLlmBackend::new();
        let model =
            LocalRegistry::model_at_path(std::path::Path::new(&path), backend.identifier(), backend.version()).await?;
        Ok(Some(model))
    }
}

#[mirai_bindings::export(Implementation)]
impl Engine {
    /// Controls the copy of a downloadable model on this device.
    #[mirai_bindings::export(Method)]
    pub fn downloader(
        &self,
        model: &Model,
    ) -> Result<Downloader, EngineError> {
        if !model.is_downloadable() {
            return Err(StorageError::UnsupportedModel {
                identifier: model.identifier.clone(),
            }
            .into());
        }
        Ok(Downloader::new(model.clone(), self.storage()?.clone()))
    }

    /// Makes sure the model is being downloaded and follows it until it is ready or the download
    /// stops. Models that need no download yield nothing.
    #[mirai_bindings::export(Method)]
    pub async fn download(
        &self,
        model: &Model,
    ) -> Result<DownloaderStream, EngineError> {
        if !model.is_downloadable() {
            return Ok(DownloaderStream::empty());
        }
        let downloader = self.downloader(model)?;
        let progress = downloader.progress().await?;
        downloader.start().await?;
        Ok(progress)
    }

    #[mirai_bindings::export(Method)]
    pub async fn download_state(
        &self,
        model: &Model,
    ) -> Result<DownloadState, EngineError> {
        self.downloader(model)?.state().await
    }

    /// Stops every download and deletion in progress, and returns once each download has saved
    /// what it fetched. A process that exits while a download runs should wait for this first:
    /// a download that is cut off continues from the last point it happened to save, which on
    /// [`DownloadManagerType::Native`](crate::storage::DownloadManagerType) is its beginning.
    #[mirai_bindings::export(Method)]
    pub async fn stop_downloads(&self) {
        if let Some(storage) = &self.storage {
            storage.stop_all().await;
        }
    }

    /// The download state of every downloadable model the registries list.
    #[mirai_bindings::export(Method(Getter))]
    pub async fn download_states(&self) -> Result<HashMap<ModelIdentifier, DownloadState>, EngineError> {
        let Some(storage) = &self.storage else {
            return Ok(HashMap::new());
        };
        let models = self.models_downloadable().await?;
        let states = join_all(models.iter().map(|model| storage.state(model))).await;
        Ok(models.into_iter().zip(states).filter_map(|(model, state)| Some((model.identifier, state.ok()?))).collect())
    }
}

#[mirai_bindings::export(Implementation)]
impl Engine {
    #[mirai_bindings::export(Method)]
    pub async fn chat(
        &self,
        model: Model,
        config: ChatConfig,
    ) -> Result<ChatSession, EngineError> {
        let instance = self.chat_instance(model, config).await?;
        self.chat_with_instance(&instance).await
    }

    #[mirai_bindings::export(Method)]
    pub async fn chat_instance(
        &self,
        model: Model,
        config: ChatConfig,
    ) -> Result<ChatInstance, EngineError> {
        let backend = self.model_backend(&model).await?;
        let checkpoint = self.session_checkpoint(&model).await?;
        Ok(ChatInstance::new(backend, config, model, checkpoint).await?)
    }

    #[mirai_bindings::export(Method)]
    pub async fn chat_with_instance(
        &self,
        instance: &ChatInstance,
    ) -> Result<ChatSession, EngineError> {
        let session = ChatSession::with_instance_and_energy(instance, self.measure_energy).await?;
        Ok(session)
    }

    #[cfg(not(target_family = "wasm"))]
    #[mirai_bindings::export(Method)]
    pub async fn classification(
        &self,
        model: Model,
    ) -> Result<ClassificationSession, EngineError> {
        let backend = self.model_backend(&model).await?;
        let checkpoint = self.session_checkpoint(&model).await?;
        Ok(ClassificationSession::new(backend, model, checkpoint).await?)
    }

    #[mirai_bindings::export(Method)]
    pub async fn decision(
        &self,
        model: Model,
    ) -> Result<DecisionSession, EngineError> {
        let backend = self.model_backend(&model).await?;
        let checkpoint = self.session_checkpoint(&model).await?;
        Ok(DecisionSession::with_energy(backend, model, checkpoint, self.measure_energy).await?)
    }

    #[cfg(not(target_family = "wasm"))]
    #[mirai_bindings::export(Method)]
    pub async fn text_to_speech(
        &self,
        model: Model,
    ) -> Result<TextToSpeechSession, EngineError> {
        let backend = self.model_backend(&model).await?;
        let checkpoint = self.session_checkpoint(&model).await?;
        Ok(TextToSpeechSession::new(backend, model, checkpoint).await?)
    }
}

impl Engine {
    /// Download state changes of every model, keyed by model identifier.
    /// The stream ends at once when the engine has no managed storage.
    pub fn storage_subscribe(&self) -> BroadcastStream<(ModelIdentifier, DownloadState)> {
        match &self.storage {
            Some(storage) => storage.subscribe(),
            None => BroadcastStream::new(tokio::sync::broadcast::channel(1).1),
        }
    }

    /// The files of an on-device model. A downloaded model stays in place for as long as the
    /// checkpoint is alive: deleting it, or replacing it with another build, waits for that.
    /// A downloadable model must be downloaded first.
    pub async fn checkpoint(
        &self,
        model: &Model,
    ) -> Result<Checkpoint, EngineError> {
        match model.filesystem_path() {
            Some(path) => Ok(Checkpoint::unmanaged(path)),
            None if model.is_downloadable() => Ok(self.storage()?.checkout(model).await?),
            None => Err(EngineError::ModelConfig {
                message: format!("{} is not an on-device model", model.identifier),
            }),
        }
    }

    /// What a session on the model reads its files from. Remote models have no files.
    async fn session_checkpoint(
        &self,
        model: &Model,
    ) -> Result<Option<Checkpoint>, EngineError> {
        match model.is_on_device() {
            true => Ok(Some(self.checkpoint(model).await?)),
            false => Ok(None),
        }
    }

    /// [`checkpoint`](Self::checkpoint) for reading model metadata: absent, rather than waited
    /// for or failed on, when the model's files are not there to read right now.
    async fn checkpoint_if_available(
        &self,
        model: &Model,
    ) -> Option<Checkpoint> {
        if !model.is_on_device() {
            return None;
        }
        match model.filesystem_path() {
            Some(path) => Some(Checkpoint::unmanaged(path)),
            None => self.storage.as_ref()?.try_checkout(model).await,
        }
    }

    fn storage(&self) -> Result<&Arc<Storage>, EngineError> {
        Ok(self.storage.as_ref().ok_or(StorageError::Disabled {})?)
    }

    async fn model_backend(
        &self,
        model: &Model,
    ) -> Result<Arc<dyn Backend>, EngineError> {
        let descriptor = model.backends.first().ok_or(EngineError::BackendNotFound {})?;
        self.backends.lock().await.get(&descriptor.identifier).cloned().ok_or(EngineError::BackendNotFound {})
    }

    fn spawn_storage_listener(&self) {
        let mut updates = self.storage_subscribe();
        let callback = self.callback.clone();
        kiban::rt::spawn(async move {
            // A lagged subscriber missed updates; the callback carries none, so it is simply told again.
            while updates.next().await.is_some() {
                if let Some(callback) = callback.lock().await.as_ref().cloned() {
                    callback.on_event();
                };
            }
        });
    }
}

fn unique_model(
    reference: &str,
    mut models: impl Iterator<Item = Model>,
) -> Result<Option<Model>, EngineError> {
    let model = models.next();
    if models.next().is_some() {
        return Err(EngineError::AmbiguousModel {
            reference: reference.to_string(),
            message: "it matches several models".to_string(),
        });
    }
    Ok(model)
}
