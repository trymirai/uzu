use hanashi::chat::{EncodingConfig, hanashi::config::HanashiConfig};

#[test]
fn every_bundled_name_is_one_an_encoding_can_give() {
    let names = HanashiConfig::bundled_names();
    assert!(names.contains(&"gemma-4"), "{names:?}");
    assert!(names.contains(&"qwen4"), "{names:?}");

    for name in names {
        let json = format!(r#"{{"type": "hanashi", "name": "{name}"}}"#);
        let encoding = serde_json::from_str::<EncodingConfig>(&json).unwrap_or_else(|error| panic!("{name}: {error}"));
        let EncodingConfig::Hanashi {
            config,
        } = encoding
        else {
            panic!("{name} is not a hanashi encoding");
        };
        config.resolve().unwrap_or_else(|error| panic!("{name}: {error:?}"));
    }
}
