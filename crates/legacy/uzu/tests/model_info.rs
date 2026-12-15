use shoji::types::{
    basic::{Metadata, ReasoningEffort, Value},
    model::{Model, ModelAccessibility, ModelRegistry},
};
use uzu::engine::{EncodingSupport, ReasoningSupport};

fn support(encoding: &str) -> ReasoningSupport {
    let model = Model {
        identifier: "test".to_string(),
        registry: ModelRegistry {
            identifier: "test".to_string(),
            metadata: Metadata {
                identifier: "test".to_string(),
                name: "test".to_string(),
                description: None,
                icons: Vec::new(),
            },
        },
        backends: Vec::new(),
        family: None,
        properties: None,
        quantization: None,
        specializations: Vec::new(),
        accessibility: ModelAccessibility::Remote {},
        encoding: Some(Value {
            json: encoding.to_string(),
        }),
    };
    EncodingSupport::for_model(&model).unwrap().unwrap().reasoning
}

#[test]
fn model_level_metadata_exposes_only_real_choices_and_actual_default() {
    assert_eq!(
        serde_json::to_value(support(r#"{"type":"hanashi","name":"qwen3.8"}"#)).unwrap(),
        serde_json::json!({"kind":"levels", "efforts":["disabled","low","medium","xhigh"], "defaultEffort":"xhigh"})
    );
    assert_eq!(
        serde_json::to_value(support(r#"{"type":"hanashi","name":"muse-glimmer"}"#)).unwrap(),
        serde_json::json!({"kind":"levels", "efforts":["low","medium","high","xhigh"], "defaultEffort":"high"})
    );
    for encoding in ["hanashi", "harmony"] {
        assert_eq!(
            serde_json::to_value(support(&format!(r#"{{"type":"{encoding}","name":"gpt-oss"}}"#))).unwrap(),
            serde_json::json!({"kind":"levels", "efforts":["low","medium","high"], "defaultEffort":"medium"})
        );
    }
}

#[test]
fn model_toggle_metadata_uses_the_enabled_default() {
    for name in ["qwen3", "qwen3.5", "qwen3.6", "gemma-4"] {
        assert_eq!(
            serde_json::to_value(support(&format!(r#"{{"type":"hanashi","name":"{name}"}}"#))).unwrap(),
            serde_json::json!({"kind":"toggle", "defaultEffort":"default"})
        );
    }
}

#[test]
fn level_mapping_without_default_keeps_the_template_default_unset() {
    let support = ReasoningSupport::Levels {
        efforts: vec![ReasoningEffort::Low, ReasoningEffort::Medium, ReasoningEffort::High],
        default_effort: None,
    };
    assert_eq!(support.effective(None), None);
    assert_eq!(support.effective(Some(ReasoningEffort::Default)), None);
    assert_eq!(support.effective(Some(ReasoningEffort::Medium)), Some(ReasoningEffort::Medium));
    assert_eq!(support.effective(Some(ReasoningEffort::Disabled)), None);
    assert_eq!(support.effective(Some(ReasoningEffort::XHigh)), None);
}

#[test]
fn explicit_levels_are_retained_but_default_is_not_an_override() {
    let support = ReasoningSupport::Levels {
        efforts: vec![ReasoningEffort::Disabled, ReasoningEffort::XHigh],
        default_effort: Some(ReasoningEffort::XHigh),
    };
    assert_eq!(support.effective(None), None);
    assert_eq!(support.effective(Some(ReasoningEffort::Default)), None);
    assert_eq!(support.effective(Some(ReasoningEffort::Disabled)), Some(ReasoningEffort::Disabled));
    assert_eq!(support.effective(Some(ReasoningEffort::XHigh)), Some(ReasoningEffort::XHigh));
}

#[test]
fn toggles_and_fixed_reasoning_modes_only_apply_supported_overrides() {
    let toggle = ReasoningSupport::Toggle {
        default_effort: ReasoningEffort::Default,
    };
    assert_eq!(toggle.effective(None), None);
    assert_eq!(toggle.effective(Some(ReasoningEffort::Default)), None);
    assert_eq!(toggle.effective(Some(ReasoningEffort::High)), None);
    assert_eq!(toggle.effective(Some(ReasoningEffort::Disabled)), Some(ReasoningEffort::Disabled));
    for fixed in [ReasoningSupport::Unsupported, ReasoningSupport::AlwaysOn] {
        assert_eq!(fixed.effective(None), None);
        assert_eq!(fixed.effective(Some(ReasoningEffort::Default)), None);
        assert_eq!(fixed.effective(Some(ReasoningEffort::Disabled)), None);
    }
}

#[test]
fn identical_toggle_modes_do_not_advertise_a_switch() {
    let config = r#"{"type":"hanashi","name":"qwen3.5"}"#;
    let encoding: hanashi::chat::EncodingConfig = serde_json::from_str(config).unwrap();
    let mut capabilities = encoding.capabilities().unwrap();
    for default in [None, Some(ReasoningEffort::Disabled)] {
        assert_eq!(
            ReasoningSupport::new(&capabilities, default),
            ReasoningSupport::Levels {
                efforts: vec![ReasoningEffort::Disabled],
                default_effort: default,
            }
        );
    }
    capabilities.reasoning_efforts.retain(|effort| *effort != ReasoningEffort::Default);
    assert_eq!(
        ReasoningSupport::new(&capabilities, Some(ReasoningEffort::Default)),
        ReasoningSupport::Levels {
            efforts: vec![ReasoningEffort::Disabled],
            default_effort: None,
        }
    );
}
