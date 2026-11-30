mod context;
mod error;

use std::{num::NonZero, sync::Arc};

use context::PlayerContext;
pub use error::PlayerError;
use shoji::types::basic::PcmBatch;

#[bindings::export(Class)]
#[derive(Clone)]
pub struct Player {
    context: Arc<PlayerContext>,
}

impl Player {
    pub fn new() -> Result<Self, PlayerError> {
        Ok(Self {
            context: Arc::new(PlayerContext::new()?),
        })
    }
}

#[bindings::export(Implementation)]
impl Player {
    #[bindings::export(Method(Factory))]
    pub async fn create() -> Result<Self, PlayerError> {
        Self::new()
    }

    #[bindings::export(Method)]
    pub fn append_pcm_batch(
        &self,
        batch: PcmBatch,
    ) -> Result<(), PlayerError> {
        let sample_rate = NonZero::new(batch.sample_rate).ok_or_else(|| PlayerError::InvalidPcmBatch {
            message: "Sample rate must be greater than zero".to_string(),
        })?;
        let channels = NonZero::new(u16::try_from(batch.channels).map_err(|_| PlayerError::InvalidPcmBatch {
            message: "Channels must fit into u16".to_string(),
        })?)
        .ok_or_else(|| PlayerError::InvalidPcmBatch {
            message: "Channels must be greater than zero".to_string(),
        })?;
        let channel_count = channels.get() as usize;

        if !batch.samples.len().is_multiple_of(channel_count) {
            return Err(PlayerError::InvalidPcmBatch {
                message: "Sample count must be divisible by channel count".to_string(),
            });
        }

        let samples = batch.samples.into_iter().map(|sample| sample.clamp(-1.0, 1.0) as f32).collect::<Vec<_>>();
        self.context.append(channels, sample_rate, samples);
        Ok(())
    }

    #[bindings::export(Method)]
    pub fn stop(&self) {
        self.context.stop();
    }
}
