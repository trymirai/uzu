use uzu_engine_macros::uzu_test;

use super::GenerationConfig;
use crate::encodable_block::sampling::SamplingMethod;

fn config(
    temperature: Option<f32>,
    top_k: Option<u32>,
    top_p: Option<f32>,
) -> GenerationConfig {
    GenerationConfig {
        stop_token_ids: Box::default(),
        temperature,
        top_k,
        top_p,
        min_p: None,
        banned_tokens: None,
        repetition_penalty: None,
        presence_penalty: None,
        frequency_penalty: None,
        suffix_repetition_length: None,
    }
}

#[uzu_test]
fn zero_top_k_means_no_limit() {
    for (stored, expected) in [(Some(0), None), (None, None), (Some(20), Some(20))] {
        let SamplingMethod::Stochastic {
            top_k,
            ..
        } = config(Some(0.7), stored, Some(0.9)).default_sampling_method()
        else {
            panic!("top_k does not turn sampling off");
        };
        assert_eq!(top_k, expected);
    }
}

#[uzu_test]
fn zero_temperature_or_top_p_is_greedy() {
    for config in [config(Some(0.0), None, None), config(Some(0.7), None, Some(0.0))] {
        assert!(matches!(config.default_sampling_method(), SamplingMethod::Greedy));
    }
}

#[uzu_test]
fn repetition_penalty_always_has_a_length() {
    for (penalty, length, expected) in [
        (Some(1.1), Some(20), (Some(1.1), Some(20))),
        (Some(1.1), None, (Some(1.1), Some(64))),
        (Some(1.1), Some(0), (Some(1.1), Some(64))),
        (Some(1.0), None, (None, None)),
        (None, Some(20), (None, None)),
        (None, None, (None, None)),
    ] {
        let config = GenerationConfig {
            repetition_penalty: penalty,
            suffix_repetition_length: length,
            ..config(Some(0.7), None, None)
        };
        let SamplingMethod::Stochastic {
            repetition_penalty,
            suffix_repetition_length,
            ..
        } = config.default_sampling_method()
        else {
            panic!("a repetition penalty does not turn sampling off");
        };
        assert_eq!((repetition_penalty, suffix_repetition_length), expected, "{penalty:?} {length:?}");
    }
}
