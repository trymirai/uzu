//! Configuration of the tree expert rule for speculative verification passes (see
//! [`crate::backends::common::kernel::moe::MoeKernel::encode_tree_set`]).
//!
//! The rule is off unless `UZU_MOE_SMOOTHING` holds a JSON object, for example
//! `{"edge": 0.01, "middle": 0.004}`: layers within `edge_layers` (default 10) of either end of the model get the `edge`
//! threshold and the rest get `middle`. `thresholds` gives one threshold per layer instead. `max_set` (default 64) caps
//! the set size; `"mode": "measure"` chooses and counts the sets without changing the routes.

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

fn default_edge_layers() -> u32 {
    10
}

fn default_max_set() -> u32 {
    64
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MoeSmoothingConfig {
    #[serde(default)]
    pub thresholds: Option<Vec<f32>>,
    #[serde(default)]
    pub edge: Option<f32>,
    #[serde(default)]
    pub middle: Option<f32>,
    #[serde(default = "default_edge_layers")]
    pub edge_layers: u32,
    #[serde(default = "default_max_set")]
    pub max_set: u32,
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
                let config: Self = serde_json::from_slice(value.as_encoded_bytes())
                    .unwrap_or_else(|error| panic!("UZU_MOE_SMOOTHING is not a valid configuration: {error}"));
                Some(config)
            })
            .as_ref()
    }

    /// The rule's parameters in layer `layer_index` of `num_layers`, or `None` if the layer keeps its own routes.
    pub fn layer(
        &self,
        layer_index: u32,
        num_layers: u32,
    ) -> Option<MoeTreeSetParameters> {
        let threshold = match &self.thresholds {
            Some(thresholds) => {
                assert_eq!(thresholds.len(), num_layers as usize, "UZU_MOE_SMOOTHING needs one threshold per layer");
                thresholds[layer_index as usize]
            },
            None if layer_index < self.edge_layers || layer_index + self.edge_layers >= num_layers => self.edge?,
            None => self.middle?,
        };
        Some(MoeTreeSetParameters {
            threshold,
            max_set: self.max_set,
            apply: self.mode == MoeSmoothingMode::Apply,
        })
    }
}

#[cfg(test)]
#[path = "../../../unit/encodable_block/mlp/smoothing_test.rs"]
mod tests;
