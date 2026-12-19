//! Configuration of the tree expert rule for speculative verification passes (see
//! [`crate::backends::common::kernel::moe::MoeKernel::encode_tree_set`]).
//!
//! The rule is off unless `UZU_MOE_SMOOTHING` holds a JSON object in one of two forms:
//! - `{"mass_floor": 0.9}`: the mass-floor rule ([`MoeTreeSetParameters::mass_floor`]), the same in every layer: one set
//!   for all tree nodes, grown with logarithmic gains until the nodes keep `mass_floor` of their acceptance-weighted
//!   mixtures;
//! - `{"edge": 0.115, "middle": 0.075}`: the threshold rule ([`MoeTreeSetParameters::thresholds`]): layers within
//!   `edge_layers` (default 10) of either end of the model get the `edge` threshold and the rest `middle`; `thresholds`
//!   gives one threshold per layer instead; `max_set` (default 64) caps the set size.
//!
//! In either form `"mode": "measure"` chooses and counts the sets without changing the routes.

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

const DEFAULT_EDGE_LAYERS: u32 = 10;
const DEFAULT_MAX_SET: u32 = 64;

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MoeSmoothingConfig {
    #[serde(default)]
    pub mass_floor: Option<f32>,
    #[serde(default)]
    pub thresholds: Option<Vec<f32>>,
    #[serde(default)]
    pub edge: Option<f32>,
    #[serde(default)]
    pub middle: Option<f32>,
    #[serde(default)]
    pub edge_layers: Option<u32>,
    #[serde(default)]
    pub max_set: Option<u32>,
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

    /// A configuration from its JSON text: exactly one of the two forms of the module documentation.
    pub fn parse(json: &[u8]) -> Result<Self, String> {
        let config: Self = serde_json::from_slice(json).map_err(|error| error.to_string())?;
        let thresholds = config.thresholds.is_some() || config.edge.is_some() || config.middle.is_some();
        match config.mass_floor {
            Some(_) if thresholds || config.edge_layers.is_some() || config.max_set.is_some() => {
                Err("mass_floor is a rule of its own: no thresholds, edge_layers or max_set with it".to_string())
            },
            Some(floor) if !(0.0..=1.0).contains(&floor) => {
                Err(format!("mass_floor is a share of the mixtures, in [0, 1], got {floor}"))
            },
            None if !thresholds => Err("give mass_floor, or thresholds, edge or middle".to_string()),
            None if config.thresholds.is_some() && (config.edge.is_some() || config.middle.is_some()) => {
                Err("thresholds replaces edge and middle: give one or the other".to_string())
            },
            _ => Ok(config),
        }
    }

    /// The rule's parameters in layer `layer_index` of `num_layers`, or `None` if the layer keeps its own routes (a
    /// threshold rule without a threshold for the layer's group).
    pub fn layer(
        &self,
        layer_index: u32,
        num_layers: u32,
    ) -> Option<MoeTreeSetParameters> {
        let apply = self.mode == MoeSmoothingMode::Apply;
        if let Some(floor) = self.mass_floor {
            return Some(MoeTreeSetParameters::mass_floor(floor, apply));
        }
        let edge_layers = self.edge_layers.unwrap_or(DEFAULT_EDGE_LAYERS);
        let threshold = match &self.thresholds {
            Some(thresholds) => {
                assert_eq!(thresholds.len(), num_layers as usize, "UZU_MOE_SMOOTHING needs one threshold per layer");
                thresholds[layer_index as usize]
            },
            None if layer_index < edge_layers || layer_index + edge_layers >= num_layers => self.edge?,
            None => self.middle?,
        };
        Some(MoeTreeSetParameters::thresholds(threshold, self.max_set.unwrap_or(DEFAULT_MAX_SET), apply))
    }
}

#[cfg(test)]
#[path = "../../../unit/encodable_block/mlp/smoothing_test.rs"]
mod tests;
