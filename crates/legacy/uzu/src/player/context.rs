use std::num::NonZero;

use crate::player::PlayerError;

#[cfg(not(target_os = "watchos"))]
pub struct PlayerContext {
    _output: rodio::MixerDeviceSink,
    player: rodio::Player,
}

#[cfg(not(target_os = "watchos"))]
impl PlayerContext {
    pub fn new() -> Result<Self, PlayerError> {
        let mut output = rodio::DeviceSinkBuilder::open_default_sink().map_err(|error| PlayerError::RodioError {
            message: error.to_string(),
        })?;
        output.log_on_drop(false);

        let player = rodio::Player::connect_new(output.mixer());
        Ok(Self {
            _output: output,
            player,
        })
    }

    pub fn append(
        &self,
        channels: NonZero<u16>,
        sample_rate: NonZero<u32>,
        samples: Vec<f32>,
    ) {
        self.player.append(rodio::buffer::SamplesBuffer::new(channels, sample_rate, samples));
        self.player.play();
    }

    pub fn stop(&self) {
        self.player.stop();
    }
}

#[cfg(target_os = "watchos")]
pub enum PlayerContext {}

#[cfg(target_os = "watchos")]
impl PlayerContext {
    pub fn new() -> Result<Self, PlayerError> {
        Err(PlayerError::UnsupportedPlatform {})
    }

    pub fn append(
        &self,
        _channels: NonZero<u16>,
        _sample_rate: NonZero<u32>,
        _samples: Vec<f32>,
    ) {
        match *self {}
    }

    pub fn stop(&self) {
        match *self {}
    }
}
