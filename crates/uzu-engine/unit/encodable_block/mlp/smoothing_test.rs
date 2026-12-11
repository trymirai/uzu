use uzu_engine_macros::uzu_test;

use super::*;

fn parse(json: &str) -> MoeSmoothingConfig {
    serde_json::from_str(json).unwrap()
}

#[uzu_test]
fn edge_and_middle_thresholds_split_the_layers() {
    let config = parse(r#"{"edge": 0.01, "middle": 0.004}"#);
    let thresholds: Vec<f32> = (0..40).map(|layer| config.layer(layer, 40).unwrap().threshold).collect();
    // Layers 0-9 and 30-39 are edges, 10-29 the middle.
    for (layer, threshold) in thresholds.into_iter().enumerate() {
        let expected = if !(10..30).contains(&layer) {
            0.01
        } else {
            0.004
        };
        assert_eq!(threshold, expected, "layer {layer}");
    }
}

#[uzu_test]
fn per_layer_thresholds_and_defaults() {
    let config = parse(r#"{"thresholds": [0.1, 0.2, 0.3], "mode": "measure", "max_set": 32}"#);
    let parameters = config.layer(1, 3).unwrap();
    assert_eq!(
        parameters,
        MoeTreeSetParameters {
            threshold: 0.2,
            max_set: 32,
            apply: false,
        }
    );
    let defaults = parse(r#"{"edge": 0.5, "middle": 0.25}"#);
    assert_eq!(defaults.max_set, 64);
    assert_eq!(defaults.mode, MoeSmoothingMode::Apply);
}

#[uzu_test]
fn a_missing_group_threshold_leaves_its_layers_alone() {
    let config = parse(r#"{"middle": 0.004, "edge_layers": 2}"#);
    assert!(config.layer(0, 8).is_none());
    assert!(config.layer(7, 8).is_none());
    assert_eq!(config.layer(2, 8).unwrap().threshold, 0.004);
}

#[uzu_test]
fn unknown_fields_are_rejected() {
    assert!(serde_json::from_str::<MoeSmoothingConfig>(r#"{"edge": 0.01, "midle": 0.004}"#).is_err());
}
