use uzu_engine_macros::uzu_test;

use super::supports_fused_norms;
#[cfg(backend = "metal")]
use crate::{backends::common::Context, tests::helpers::create_context};
use crate::{backends::common::DeviceCapabilities, config::confidence_head::ConfidenceHeadConfig};

/// The configuration of the shipped heads.
fn head_config() -> ConfidenceHeadConfig {
    serde_json::from_value(serde_json::json!({
        "model_dim": 64,
        "pool_hidden_dim": 16,
        "edge_hidden_dim": 128,
        "logit_cap": 50.0,
        "max_depth": 7,
        "norm_config": {
            "epsilon": 1e-5, "scale_offset": null, "upcast_mode": "full_layer",
            "subtract_mean": true, "has_scale": true, "has_biases": true,
        },
        "tree_attention_config": {"model_dim": 256, "num_layers": 4, "num_heads": 4, "hidden_dim": 512},
    }))
    .unwrap()
}

#[uzu_test]
fn fused_norms_need_the_matrix_unit() {
    // Spec: the fused kernels lay out their matrix tiles for the MXU; other GPUs read the same tiles in another order
    // and return noise, so a device that does not report the unit runs the separate layers, whatever else it can do.
    let head = head_config();
    let block = head.tree_attention_config.as_ref().unwrap();
    assert!(supports_fused_norms(DeviceCapabilities::MATRIX_UNIT, &head, block));
    assert!(!supports_fused_norms(DeviceCapabilities::all() - DeviceCapabilities::MATRIX_UNIT, &head, block));
    assert!(!supports_fused_norms(DeviceCapabilities::empty(), &head, block));
}

#[cfg(backend = "metal")]
#[uzu_test]
fn metal_reports_the_matrix_unit_of_the_device() {
    let context = create_context::<crate::backends::metal::Metal>();
    assert_eq!(context.device_capabilities().contains(DeviceCapabilities::MATRIX_UNIT), context.supports_mxu);
}
