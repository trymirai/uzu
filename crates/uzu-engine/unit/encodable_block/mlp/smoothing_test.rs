use uzu_engine_macros::uzu_test;

use super::*;

fn parse(json: &str) -> Result<MoeSmoothingConfig, String> {
    MoeSmoothingConfig::parse(json.as_bytes())
}

#[uzu_test]
fn a_mass_floor_gives_the_rule_and_the_mode_decides_whether_it_applies() {
    // One number for the whole model; the mode only decides whether the routes change.
    let applied = MoeTreeSetParameters {
        mass_floor: 0.9,
        apply: true,
    };
    assert_eq!(parse(r#"{"mass_floor": 0.9}"#).unwrap().parameters(), applied);
    assert_eq!(parse(r#"{"mass_floor": 0.9, "mode": "apply"}"#).unwrap().parameters(), applied);
    let measured = MoeTreeSetParameters {
        mass_floor: 0.7,
        apply: false,
    };
    assert_eq!(parse(r#"{"mass_floor": 0.7, "mode": "measure"}"#).unwrap().parameters(), measured);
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
fn empty_and_unknown_configurations_are_rejected() {
    // The floor must be given, and nothing is silently ignored.
    assert!(parse(r#"{"mode": "measure"}"#).is_err());
    assert!(parse(r#"{"mass_floor": 0.9, "mode": "count"}"#).is_err());
    assert!(parse(r#"{"mass_floor": 0.9, "max_set": 64}"#).is_err());
    assert!(parse(r#"{"edge": 0.01, "middle": 0.004}"#).is_err());
}
