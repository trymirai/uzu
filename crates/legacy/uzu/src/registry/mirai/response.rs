use std::collections::HashSet;

use hanashi::chat::EncodingConfig;
use serde::{Deserialize, Deserializer};
use shoji::types::{
    basic::{Metadata, Value},
    model::{
        Model, ModelAccessibility, ModelBackend, ModelFamily, ModelProperties, ModelQuantization, ModelRegistry,
        ModelSource, ModelSpecialization, ModelVendor, RegistryProvider,
    },
};

use super::backend::Backend;
use crate::storage::is_commit_hash;

/// The catalog as the registry server sends it. Its own model identifiers and its notion of
/// toolchains stop here: models leave named by their repository and pinned to a commit.
#[derive(Deserialize)]
pub struct Response {
    models: Vec<serde_json::Value>,
    metadatas: Vec<Metadata>,
}

impl Response {
    /// The models `backend` can run. Entries that are malformed or meant for another engine are left out.
    pub fn models(
        &self,
        backend: &Backend,
        provider_override: Option<RegistryProvider>,
    ) -> Vec<Model> {
        let mut identifiers = HashSet::new();
        let mut models = Vec::new();
        for entry in &self.models {
            let name = entry.get("id").and_then(serde_json::Value::as_str).unwrap_or("<unnamed>").to_string();
            let model = serde_json::from_value::<ResponseModel>(entry.clone())
                .map_err(|error| error.to_string())
                .and_then(|model| model.into_model(&self.metadatas, backend, provider_override));
            match model {
                Ok(model) if identifiers.insert(model.identifier.clone()) => models.push(model),
                Ok(model) => {
                    tracing::warn!(entry = %name, model = %model.identifier, "skipping duplicate registry model");
                },
                Err(reason) => tracing::warn!(entry = %name, %reason, "skipping registry model"),
            }
        }
        models
    }
}

#[derive(Deserialize)]
struct ResponseModel {
    id: String,
    registry: Described,
    backends: Vec<ResponseBackend>,
    family: Option<Family>,
    properties: Option<Properties>,
    quantization: Option<Quantization>,
    specializations: Vec<ModelSpecialization>,
    accessibility: Accessibility,
    #[serde(rename = "encodings", default, deserialize_with = "deserialize_encoding")]
    encoding: Option<Value>,
}

#[derive(Deserialize)]
struct Described {
    id: String,
    metadata_id: String,
}

#[derive(Deserialize)]
struct ResponseBackend {
    id: String,
    version: String,
    metadata_id: String,
}

#[derive(Deserialize)]
struct Family {
    id: String,
    vendor: Described,
    metadata_id: String,
}

#[derive(Deserialize)]
struct Properties {
    id: String,
    size: i64,
    version: Option<String>,
    metadata_id: String,
}

#[derive(Deserialize)]
struct Quantization {
    id: String,
    method: String,
    bits_per_weight: u32,
    vendor: Described,
    metadata_id: String,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Accessibility {
    Local {
        reference: Reference,
    },
    Remote {},
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Reference {
    Mirai {
        toolchain_version: String,
        repository: Option<Repository>,
    },
}

#[derive(Deserialize)]
struct Repository {
    identifier: String,
    commit_hash: Option<String>,
    #[serde(rename = "type", default)]
    provider: RegistryProvider,
}

fn deserialize_encoding<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Option<Value>, D::Error> {
    let encodings = Vec::<Value>::deserialize(deserializer)?;
    Ok(EncodingConfig::select(&encodings))
}

impl ResponseModel {
    fn into_model(
        self,
        metadatas: &[Metadata],
        backend: &Backend,
        provider_override: Option<RegistryProvider>,
    ) -> Result<Model, String> {
        let metadata = |identifier: &str| {
            metadatas
                .iter()
                .find(|metadata| metadata.identifier == identifier)
                .cloned()
                .ok_or_else(|| format!("metadata {identifier} is missing"))
        };
        let vendor = |vendor: &Described| {
            Ok::<_, String>(ModelVendor {
                identifier: vendor.id.clone(),
                metadata: metadata(&vendor.metadata_id)?,
            })
        };

        let (identifier, accessibility) = match self.accessibility {
            Accessibility::Remote {} => (self.id, ModelAccessibility::Remote {}),
            Accessibility::Local {
                reference:
                    Reference::Mirai {
                        toolchain_version,
                        repository,
                    },
            } => {
                let built_for_backend = toolchain_version == backend.version
                    && self
                        .backends
                        .first()
                        .is_some_and(|first| first.id == backend.identifier && first.version == backend.version);
                if !built_for_backend {
                    return Err(format!("built for toolchain {toolchain_version}"));
                }
                let repository = repository.ok_or("it has no repository")?;
                let commit_hash = repository.commit_hash.filter(|commit| is_commit_hash(commit));
                let provider = provider_override.unwrap_or(repository.provider);
                (
                    repository.identifier,
                    ModelAccessibility::OnDevice {
                        source: ModelSource::Registry {
                            commit_hash: commit_hash.ok_or("its repository is not pinned to a commit")?,
                            provider,
                        },
                    },
                )
            },
        };

        Ok(Model {
            identifier,
            registry: ModelRegistry {
                identifier: self.registry.id,
                metadata: metadata(&self.registry.metadata_id)?,
            },
            backends: self
                .backends
                .into_iter()
                .map(|backend| {
                    Ok(ModelBackend {
                        metadata: metadata(&backend.metadata_id)?,
                        identifier: backend.id,
                        version: backend.version,
                    })
                })
                .collect::<Result<_, String>>()?,
            family: self
                .family
                .map(|family| {
                    Ok::<_, String>(ModelFamily {
                        vendor: vendor(&family.vendor)?,
                        metadata: metadata(&family.metadata_id)?,
                        identifier: family.id,
                    })
                })
                .transpose()?,
            properties: self
                .properties
                .map(|properties| {
                    Ok::<_, String>(ModelProperties {
                        metadata: metadata(&properties.metadata_id)?,
                        identifier: properties.id,
                        size: properties.size,
                        version: properties.version,
                    })
                })
                .transpose()?,
            quantization: self
                .quantization
                .map(|quantization| {
                    Ok::<_, String>(ModelQuantization {
                        vendor: vendor(&quantization.vendor)?,
                        metadata: metadata(&quantization.metadata_id)?,
                        identifier: quantization.id,
                        method: quantization.method,
                        bits_per_weight: quantization.bits_per_weight,
                    })
                })
                .transpose()?,
            specializations: self.specializations,
            accessibility,
            encoding: self.encoding,
        })
    }
}
