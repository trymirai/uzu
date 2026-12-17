use std::{future::Future, pin::Pin, sync::Arc};

use shoji::{traits::Registry, types::model::Model};

use crate::{helpers::Lazy, registry::RegistryError};

/// The one listing of a registry: requested when the snapshot is created, and kept for good once
/// the registry has given one. A registry that failed to list its models is asked again the next
/// time the listing is wanted.
pub struct Snapshot {
    identifier: String,
    models: Lazy<Vec<Model>, RegistryError>,
}

impl Snapshot {
    pub fn new(registry: Box<dyn Registry<Error = RegistryError>>) -> Self {
        let registry: Arc<dyn Registry<Error = RegistryError>> = Arc::from(registry);
        let identifier = registry.identifier();
        let models = Lazy::new(move || {
            let registry = registry.clone();
            async move {
                let models = registry.models().await;
                if let Err(error) = &models {
                    tracing::warn!(%error, registry = %registry.identifier(), "registry failed to list models");
                }
                models
            }
        });
        Self {
            identifier,
            models,
        }
    }
}

impl Registry for Snapshot {
    type Error = RegistryError;

    fn identifier(&self) -> String {
        self.identifier.clone()
    }

    fn models(&self) -> Pin<Box<dyn Future<Output = Result<Vec<Model>, RegistryError>> + Send + '_>> {
        Box::pin(async { self.models.get().await.unwrap_or_else(|| Err(RegistryError::stopped())) })
    }
}
