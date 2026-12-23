use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::types::session::classification::ClassificationStats;

#[mirai_bindings::export(Structure)]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClassificationOutputProbabilities {
    pub values: HashMap<String, f64>,
}

#[mirai_bindings::export(Structure(Class))]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClassificationOutput {
    pub logits: Vec<f64>,
    pub probabilities: ClassificationOutputProbabilities,
    pub stats: ClassificationStats,
}
