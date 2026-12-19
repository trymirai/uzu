use uzu_engine_macros::uzu_test;

use super::*;

fn parse(json: &str) -> Result<MoeSmoothingConfig, String> {
    MoeSmoothingConfig::parse(json.as_bytes())
}

#[uzu_test]
fn a_mass_floor_gives_the_mass_floor_rule_in_every_layer() {
    // One number for the whole model; the mode only decides whether the routes change.
    let config = parse(r#"{"mass_floor": 0.9}"#).unwrap();
    for layer in [0, 9, 10, 29, 39] {
        assert_eq!(config.layer(layer, 40), Some(MoeTreeSetParameters::mass_floor(0.9, true)), "layer {layer}");
    }
    let measured = parse(r#"{"mass_floor": 0.7, "mode": "measure"}"#).unwrap();
    assert_eq!(measured.layer(3, 40), Some(MoeTreeSetParameters::mass_floor(0.7, false)));
}

#[uzu_test]
fn edge_and_middle_thresholds_split_the_layers() {
    let config = parse(r#"{"edge": 0.01, "middle": 0.004}"#).unwrap();
    // Layers 0-9 and 30-39 are edges, 10-29 the middle; the cap defaults to 64.
    for layer in 0..40 {
        let expected = if !(10..30).contains(&layer) {
            0.01
        } else {
            0.004
        };
        assert_eq!(
            config.layer(layer, 40),
            Some(MoeTreeSetParameters::thresholds(expected, 64, true)),
            "layer {layer}"
        );
    }
}

#[uzu_test]
fn per_layer_thresholds_and_their_cap() {
    let config = parse(r#"{"thresholds": [0.1, 0.2, 0.3], "mode": "measure", "max_set": 32}"#).unwrap();
    assert_eq!(config.layer(1, 3), Some(MoeTreeSetParameters::thresholds(0.2, 32, false)));
}

#[uzu_test]
fn a_missing_group_threshold_leaves_its_layers_alone() {
    let config = parse(r#"{"middle": 0.004, "edge_layers": 2}"#).unwrap();
    assert!(config.layer(0, 8).is_none());
    assert!(config.layer(7, 8).is_none());
    assert_eq!(config.layer(2, 8), Some(MoeTreeSetParameters::thresholds(0.004, 64, true)));
}

#[uzu_test]
fn the_ends_of_the_floor_are_accepted_and_beyond_them_rejected() {
    // A share of the mixtures lies in [0, 1].
    assert!(parse(r#"{"mass_floor": 0.0}"#).is_ok());
    assert!(parse(r#"{"mass_floor": 1.0}"#).is_ok());
    assert!(parse(r#"{"mass_floor": -0.01}"#).is_err());
    assert!(parse(r#"{"mass_floor": 1.01}"#).is_err());
}

#[uzu_test]
fn mixed_empty_and_unknown_configurations_are_rejected() {
    // One rule at a time, a rule must be named, and nothing is silently ignored.
    assert!(parse(r#"{"mass_floor": 0.9, "edge": 0.01}"#).is_err());
    assert!(parse(r#"{"mass_floor": 0.9, "max_set": 64}"#).is_err());
    assert!(parse(r#"{"thresholds": [0.1], "middle": 0.004}"#).is_err());
    assert!(parse(r#"{"mode": "measure"}"#).is_err());
    assert!(parse(r#"{"edge": 0.01, "midle": 0.004}"#).is_err());
}
