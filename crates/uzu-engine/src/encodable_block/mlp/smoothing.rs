//! Configuration of the tree expert rule for speculative verification passes (see
//! [`crate::backends::common::kernel::moe::MoeKernel::encode_tree_set`]).
//!
//! The rule is off unless `UZU_MOE_SMOOTHING` holds a JSON object `{"mass_floor": 0.9}`: in every layer one set of
//! routed experts for all tree nodes, grown until the nodes keep `mass_floor` of their acceptance-weighted mixtures.
//! `"mode": "measure"` chooses and counts the sets without changing the routes.

use std::sync::OnceLock;

use serde::Deserialize;

use crate::backends::common::kernel::moe::MoeTreeSetParameters;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MoeSmoothingMode {
    #[default]
    Apply,
    Measure,
}

#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MoeSmoothingConfig {
    pub mass_floor: f32,
    #[serde(default)]
    pub mode: MoeSmoothingMode,
}

impl MoeSmoothingConfig {
    /// The configuration in `UZU_MOE_SMOOTHING`, read once per process.
    pub fn from_env() -> Option<&'static Self> {
        static CONFIG: OnceLock<Option<MoeSmoothingConfig>> = OnceLock::new();
        CONFIG
            .get_or_init(|| {
                let value = std::env::var_os("UZU_MOE_SMOOTHING")?;
                let config = Self::parse(value.as_encoded_bytes())
                    .unwrap_or_else(|error| panic!("UZU_MOE_SMOOTHING is not a valid configuration: {error}"));
                Some(config)
            })
            .as_ref()
    }

    /// A configuration from its JSON text (see the module documentation).
    pub fn parse(json: &[u8]) -> Result<Self, String> {
        let config: Self = serde_json::from_slice(json).map_err(|error| error.to_string())?;
        if !(0.0..=1.0).contains(&config.mass_floor) {
            return Err(format!("mass_floor is a share of the mixtures, in [0, 1], got {}", config.mass_floor));
        }
        Ok(config)
    }

    /// The rule's parameters, the same in every layer.
    pub fn parameters(&self) -> MoeTreeSetParameters {
        MoeTreeSetParameters {
            mass_floor: self.mass_floor,
            apply: self.mode == MoeSmoothingMode::Apply,
        }
    }
}

#[cfg(test)]
#[path = "../../../unit/encodable_block/mlp/smoothing_test.rs"]
mod tests;
