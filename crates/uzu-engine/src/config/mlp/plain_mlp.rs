use uzu_engine_macros::uzu_config;

use crate::config::activation::AnyActivation;

/// Up projection, activation, down projection; no gate and no biases.
#[uzu_config(super::MLPConfig)]
pub struct PlainMLPConfig {
    pub activation: AnyActivation,
}
