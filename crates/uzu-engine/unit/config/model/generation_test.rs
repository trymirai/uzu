use uzu_engine_macros::uzu_test;

use super::GenerationConfig;

fn parse(banned_tokens: &str) -> GenerationConfig {
    serde_json::from_str(&format!(
        r#"{{"stop_token_ids": [248046], "temperature": 0.6, "top_k": 20, "top_p": 0.95, "min_p": null, "banned_tokens": {banned_tokens},
            "repetition_penalty": null, "presence_penalty": null, "frequency_penalty": null, "suffix_repetition_length": null}}"#
    ))
    .unwrap()
}

#[uzu_test]
fn banned_tokens_are_read_from_the_generation_config() {
    // lalamo exports banned_tokens as a list of token ids (Qwen4: <|endoftext|>, so only <|im_end|> ends a turn)
    assert_eq!(parse("[248044]").banned_tokens.as_deref(), Some(&[248044u64][..]));
    assert_eq!(parse("null").banned_tokens, None);
    assert_eq!(parse("[]").banned_tokens.as_deref(), Some(&[][..]));
}
