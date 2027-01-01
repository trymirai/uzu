use std::{
    io,
    path::{Path, PathBuf},
    sync::Arc,
};

use derive_more::Debug;
use thiserror::Error;
use tokenizers::Tokenizer;

use crate::{
    backends::common::{Backend, Context, DeviceCapabilities, Kernels, kernel::ContextRingUpdateKernel},
    config::{model::language_model::LanguageModelConfig, vision::VisionConfig},
    data_type::DataType,
    encodable_block::{
        decoder::{Decoder, DecoderError},
        sampling::{Sampling, SamplingMethod},
        vision::model::{VisionLoadError, VisionModel},
    },
    engine::Engine,
    safetensors::{ParameterLoader, ParameterLoaderError},
    speculators::dflash_tfm::{DFlashSpeculatorLoadError, DFlashTfmSpeculator},
    utils::file,
};
pub use crate::{config::model::generation::GenerationConfig, utils::strict_serde::Unsupported};

pub mod grammar;
pub mod state;
pub mod stream;

enum Vision<B: Backend> {
    Loaded(VisionModel<B>),
    /// Phones read the vision model for each prompt with images, and drop it once they are encoded.
    OnDisk {
        config: VisionConfig,
        model_path: PathBuf,
    },
}

pub struct LanguageModel<B: Backend> {
    engine: Arc<Engine<B>>,
    decoder: Decoder<B>,
    speculator: Option<DFlashTfmSpeculator<B>>,
    sampling: Sampling<B>,
    context_ring_update: <B::Kernels as Kernels<B>>::ContextRingUpdateKernel,
    generation_config: GenerationConfig,
    tokenizer: Arc<Tokenizer>,
    vision: Option<Vision<B>>,
    vocab_size: usize,
}

#[derive(Debug, Error)]
pub enum EngineLoadLanguageModelError<B: Backend> {
    #[error("I/O error: {0}")]
    IO(#[from] io::Error),
    #[error("Serde error: {0}")]
    Serde(#[from] serde_json::Error),
    #[error("ParameterLoader error: {0}")]
    ParameterLoader(#[from] ParameterLoaderError<B>),
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("Decoder error: {0}")]
    Decoder(#[from] DecoderError<B>),
    #[error("Speculator error: {0}")]
    Speculator(#[from] DFlashSpeculatorLoadError<B>),
    #[error("Tokenizer error: {0}")]
    Tokenizer(#[from] tokenizers::Error),
    #[error("Image prefill does not support decoders with per-layer embeddings")]
    UnsupportedVisionPerLayerEmbedding,
    #[error("Image prefill does not support mixing multimodal and other RoPE types across decoder layers")]
    UnsupportedVisionRoPEMixing,
    #[error("Vision error: {0}")]
    Vision(#[from] VisionLoadError<B>),
}

impl<B: Backend> Engine<B> {
    pub async fn load_language_model(
        self: &Arc<Self>,
        model_path: &Path,
    ) -> Result<LanguageModel<B>, EngineLoadLanguageModelError<B>> {
        let config: LanguageModelConfig = serde_json::from_slice(&file::read(model_path.join("config.json")).await?)?;
        if config.vision_config.is_some() && config.decoder_config.ple_model_config.is_some() {
            return Err(EngineLoadLanguageModelError::UnsupportedVisionPerLayerEmbedding);
        }

        let layer_configs = &config.decoder_config.transformer_config.layer_configs;
        let mut ropes = layer_configs.iter().filter_map(|layer| layer.rope_config.as_ref());
        let has_mixed_rope = ropes.next().is_some_and(|first| {
            let is_first_multimodal = first.frequency_pairs_per_axis().is_some();
            ropes.any(|rope| rope.frequency_pairs_per_axis().is_some() != is_first_multimodal)
        });
        if config.vision_config.is_some() && has_mixed_rope {
            return Err(EngineLoadLanguageModelError::UnsupportedVisionRoPEMixing);
        }

        let weight_loader = ParameterLoader::new(model_path.join("model.safetensors"), &*self.context).await?;

        // TODO
        let speculator_path = model_path.join("speculator");
        let speculator_path = file::exists(&speculator_path).await.then_some(speculator_path);
        let resolved_speculator = match speculator_path.as_deref() {
            Some(speculator_path) => DFlashTfmSpeculator::<B>::resolve(speculator_path, &*self.context).await?,
            None => None,
        };

        let tokenizer = Arc::new(Tokenizer::from_bytes(file::read(model_path.join("tokenizer.json")).await?)?);

        let data_type = DataType::BF16;

        let decoder = Decoder::new(
            data_type,
            &config.decoder_config,
            resolved_speculator.as_ref().map(|spec| spec.tree_budget()),
            resolved_speculator.as_ref().map(|spec| spec.hidden_capture()),
            resolved_speculator.as_ref().is_some_and(|spec| spec.looks_up_gpu_tokens()),
            &weight_loader.tree().subtree("decoder"),
            self.context.as_ref(),
        )
        .await?;

        let speculator = match resolved_speculator {
            Some(resolved) => {
                Some(DFlashTfmSpeculator::load(resolved, decoder.embedding(), self.context.clone()).await?)
            },
            None => None,
        };

        let sampling = Sampling::new(config.decoder_config.vocab_size, data_type);

        let context_ring_update = <B::Kernels as Kernels<B>>::ContextRingUpdateKernel::new(&self.context)
            .map_err(EngineLoadLanguageModelError::Backend)?;

        let vision = if let Some(vision_config) = config.vision_config {
            let vision_model = VisionModel::new(
                data_type,
                vision_config,
                &weight_loader.tree().subtree("vision_encoder"),
                decoder.embedding().model_dim(),
                self.context.as_ref(),
            )
            .await?;
            Some(if cfg!(target_os = "ios") {
                Vision::OnDisk {
                    config: vision_model.config,
                    model_path: model_path.to_path_buf(),
                }
            } else {
                Vision::Loaded(vision_model)
            })
        } else {
            None
        };

        weight_loader.assert_all_tensors_read()?;

        let generation_config = config.generation_config;
        let vocab_size = config.decoder_config.vocab_size as usize;

        Ok(LanguageModel {
            engine: self.clone(),
            decoder,
            speculator,
            sampling,
            context_ring_update,
            generation_config,
            tokenizer,
            vision,
            vocab_size,
        })
    }
}

impl<B: Backend> LanguageModel<B> {
    pub fn max_context_length(&self) -> Option<u32> {
        let decoder_limit = self.decoder.max_context_length();
        let speculator_limit = self.speculator.as_ref().map(DFlashTfmSpeculator::max_context_length);
        match (decoder_limit, speculator_limit) {
            (Some(decoder_limit), Some(speculator_limit)) => Some(decoder_limit.min(speculator_limit)),
            (limit, None) | (None, limit) => limit,
        }
    }

    pub fn recommended_context_length(&self) -> Option<u32> {
        let max_context_length = self.max_context_length();

        // TODO: This is not the correct way to do it, there should be a real memory model
        if self.engine.context.device_capabilities().contains(DeviceCapabilities::SPARSE_BUFFERS) {
            // We just assume that all mixers use sparse if it's available to make max context free until it's actually used
            // Currenlty true for all mixers in uzu:
            // - full attention uses sparse if it's available to make max context free until it's actually used
            // - sliding window attention is bound, usually well below the recommended max context size on non-sparse (but can be made to use sparse if we care about it enough)
            // - short conv/delta net are constant state size
            max_context_length
        } else if let Some(max_context_length) = max_context_length {
            // If sparse buffers aren't supported and model has finite maximum context length we assume that kv cache is expensive enough that we should probably clamp it to
            // something reasonable-ish for the platform. This is very primitive but works I guess...
            let platform_recommended_context_length = if cfg!(target_os = "ios") {
                8192
            } else {
                16384
            };

            Some(u32::min(max_context_length, platform_recommended_context_length))
        } else {
            // We just assume that unlimited context means constant state size on all mixers and is thus free
            None
        }
    }

    pub fn default_sampling_method(&self) -> SamplingMethod {
        self.generation_config.default_sampling_method()
    }

    pub fn generation_config(&self) -> &GenerationConfig {
        &self.generation_config
    }

    pub fn tokenizer(&self) -> &Arc<Tokenizer> {
        &self.tokenizer
    }

    pub fn vision_config(&self) -> Option<&VisionConfig> {
        self.vision.as_ref().map(|vision| match vision {
            Vision::Loaded(vision_model) => &vision_model.config,
            Vision::OnDisk {
                config,
                ..
            } => config,
        })
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "../../../unit/engine/language_model/logits_test.rs"]
mod tests;

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "../../../unit/engine/language_model/forward_pass_bench.rs"]
mod forward_pass_bench;
