use std::{
    any::{Any, TypeId},
    collections::HashMap,
    path::PathBuf,
    pin::Pin,
    sync::{Arc, Mutex, PoisonError},
};

use shoji::{
    traits::{
        Backend as LlmBackend,
        backend::{
            Error as BackendError,
            chat_token::{Backend as ChatTokenBackend, Instance as ChatTokenInstance},
            classification::{Backend as ClassificationBackend, Config, Instance as ClassificationInstance},
            decision::{Config as DecisionConfig, DecisionBackend, DecisionInstance},
        },
    },
    types::session::chat::ChatConfig,
};
use tokio::sync::OnceCell;
use uzu_engine::{
    TOOLCHAIN_VERSION,
    backends::{Backend, BackendSelection, select_backend},
    engine::Engine,
};

use crate::engine::bridge::{
    chat_token_backend::UzuChatTokenBackendInstance, classification_backend::UzuClassificationBackendInstance,
    decision_backend::UzuDecisionBackendInstance,
};

struct EngineRegistry {
    pipeline_cache_dir: Option<PathBuf>,
    engines: Mutex<HashMap<TypeId, Arc<OnceCell<Arc<dyn Any + Send + Sync>>>>>,
}

impl EngineRegistry {
    fn new(pipeline_cache_dir: Option<PathBuf>) -> Self {
        Self {
            pipeline_cache_dir,
            engines: Mutex::new(HashMap::new()),
        }
    }

    async fn get_or_init<B: Backend>(&self) -> Result<Arc<Engine<B>>, BackendError> {
        let slot = {
            let mut engines = self.engines.lock().unwrap_or_else(PoisonError::into_inner);
            Arc::clone(engines.entry(TypeId::of::<B>()).or_insert_with(|| Arc::new(OnceCell::new())))
        };
        let erased = slot
            .get_or_try_init(|| async {
                let engine = Engine::<B>::new(self.pipeline_cache_dir.as_deref())
                    .await
                    .map_err(|err| BackendError::from(err.to_string()))?;
                let erased: Arc<dyn Any + Send + Sync> = engine;
                Ok::<Arc<dyn Any + Send + Sync>, BackendError>(erased)
            })
            .await?;
        let engine = Arc::clone(erased)
            .downcast::<Engine<B>>()
            .map_err(|_| BackendError::from("mismatched backend engine instance"))?;
        Ok(engine)
    }
}

struct ChatTokenInstanceSelection {
    registry: Arc<EngineRegistry>,
    reference: String,
    config: ChatConfig,
}

impl BackendSelection for ChatTokenInstanceSelection {
    type Output = Box<dyn ChatTokenInstance>;
    type Error = BackendError;

    async fn select<B: Backend>(self) -> Result<Self::Output, Self::Error> {
        let engine = self.registry.get_or_init::<B>().await?;
        UzuChatTokenBackendInstance::<B>::new(engine, self.reference, self.config)
            .await
            .map(|instance| Box::new(instance) as Box<dyn ChatTokenInstance>)
    }
}

struct ClassificationInstanceSelection {
    registry: Arc<EngineRegistry>,
    reference: String,
}

impl BackendSelection for ClassificationInstanceSelection {
    type Output = Box<dyn ClassificationInstance>;
    type Error = BackendError;

    async fn select<B: Backend>(self) -> Result<Self::Output, Self::Error> {
        let engine = self.registry.get_or_init::<B>().await?;
        UzuClassificationBackendInstance::<B>::new(engine, self.reference)
            .await
            .map(|instance| Box::new(instance) as Box<dyn ClassificationInstance>)
    }
}

struct DecisionInstanceSelection {
    registry: Arc<EngineRegistry>,
    reference: String,
}

impl BackendSelection for DecisionInstanceSelection {
    type Output = Box<dyn DecisionInstance>;
    type Error = BackendError;

    async fn select<B: Backend>(self) -> Result<Self::Output, Self::Error> {
        let engine = self.registry.get_or_init::<B>().await?;
        UzuDecisionBackendInstance::<B>::new(engine, self.reference)
            .await
            .map(|instance| Box::new(instance) as Box<dyn DecisionInstance>)
    }
}

pub struct UzuLlmBackend {
    registry: Arc<EngineRegistry>,
}

impl UzuLlmBackend {
    pub fn new(pipeline_cache_dir: Option<PathBuf>) -> Self {
        Self {
            registry: Arc::new(EngineRegistry::new(pipeline_cache_dir)),
        }
    }
}

impl LlmBackend for UzuLlmBackend {
    fn identifier(&self) -> String {
        "uzu".to_string()
    }

    fn version(&self) -> String {
        TOOLCHAIN_VERSION.to_string()
    }

    fn as_chat_via_token_capable(&self) -> Option<&dyn ChatTokenBackend> {
        Some(self)
    }

    fn as_classification_capable(&self) -> Option<&dyn ClassificationBackend> {
        Some(self)
    }

    fn as_decision_capable(&self) -> Option<&dyn DecisionBackend> {
        Some(self)
    }
}

impl ChatTokenBackend for UzuLlmBackend {
    fn instance<'a>(
        &'a self,
        reference: String,
        config: ChatConfig,
    ) -> Pin<Box<dyn Future<Output = Result<Box<dyn ChatTokenInstance>, BackendError>> + Send + 'a>> {
        let registry = Arc::clone(&self.registry);
        Box::pin(async move {
            let instance = select_backend(
                ChatTokenInstanceSelection {
                    registry,
                    reference,
                    config,
                },
                BackendError::from("Unable to open any backend"),
            )
            .await?;
            Ok(instance)
        })
    }
}

impl ClassificationBackend for UzuLlmBackend {
    fn instance(
        &self,
        reference: String,
        _config: Config,
    ) -> Pin<Box<dyn Future<Output = Result<Box<dyn ClassificationInstance>, BackendError>> + Send + '_>> {
        let registry = Arc::clone(&self.registry);
        Box::pin(async move {
            let instance = select_backend(
                ClassificationInstanceSelection {
                    registry,
                    reference,
                },
                BackendError::from("Unable to open any backend"),
            )
            .await?;
            Ok(instance)
        })
    }
}

impl DecisionBackend for UzuLlmBackend {
    fn instance(
        &self,
        reference: String,
        _config: DecisionConfig,
    ) -> Pin<Box<dyn Future<Output = Result<Box<dyn DecisionInstance>, BackendError>> + Send + '_>> {
        let registry = Arc::clone(&self.registry);
        Box::pin(async move {
            let instance = select_backend(
                DecisionInstanceSelection {
                    registry,
                    reference,
                },
                BackendError::from("Unable to open any backend"),
            )
            .await?;
            Ok(instance)
        })
    }
}
