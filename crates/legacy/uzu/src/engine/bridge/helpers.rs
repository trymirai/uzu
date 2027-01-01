use std::pin::Pin;

use futures::{Stream, stream};
use shoji::{
    traits::backend::{
        Error as ShojiBackendError,
        chat_token::{StreamImage, StreamOutput as ChatTokenStreamOutput},
    },
    types::{
        basic::{
            BackendError, ContextLength, Grammar as ShojiGrammar, SamplingMethod as ShojiSamplingMethod,
            SamplingPolicy as ShojiSamplingPolicy,
        },
        session::vision::VisionImage,
    },
};
use tokenizers::Tokenizer;
use uzu_engine::{
    backends::Backend,
    engine::language_model::{
        LanguageModel,
        grammar::{Grammar as UzuGrammar, GrammarConfig, GrammarError},
        stream::{LanguageModelStreamError, SamplingMethod as UzuSamplingMethod},
    },
};

use crate::vision;

pub fn error_to_stream_output<'a>(
    error: BackendError
) -> Pin<Box<dyn Stream<Item = Result<ChatTokenStreamOutput, ShojiBackendError>> + Send + 'a>> {
    Box::pin(stream::once(async move { Err::<ChatTokenStreamOutput, ShojiBackendError>(error.into()) }))
}

pub fn decode_images<B: Backend>(
    model: &LanguageModel<B>,
    images: &[StreamImage],
) -> Result<Vec<VisionImage>, BackendError> {
    if images.is_empty() {
        return Ok(Vec::new());
    }
    if model.vision_config().is_none() {
        return Err(BackendError::other("Model has no vision encoder"));
    }

    images
        .iter()
        .enumerate()
        .map(|(index, image)| {
            vision::decode_image(&image.bytes).map_err(|err| BackendError::other(format!("image {index}: {err}")))
        })
        .collect()
}

pub fn stream_error_to_backend_error<B: Backend>(error: LanguageModelStreamError<B>) -> BackendError {
    match error {
        LanguageModelStreamError::Backend(error) => BackendError::Backend {
            message: error.to_string(),
        },
        LanguageModelStreamError::Capture(error) => BackendError::Capture {
            message: error.to_string(),
        },
        LanguageModelStreamError::Decoder(error) => BackendError::Decoder {
            message: error.to_string(),
        },
        LanguageModelStreamError::NGramEmbeddingRead(error) => BackendError::Decoder {
            message: format!("n-gram embedding read failed: {error}"),
        },
        LanguageModelStreamError::Grammar(error) => BackendError::Grammar {
            message: error.to_string(),
        },
        LanguageModelStreamError::TrieAccept(error) => BackendError::TrieAccept {
            message: error.to_string(),
        },
        LanguageModelStreamError::Speculator(error) => BackendError::Speculator {
            message: error.to_string(),
        },
        LanguageModelStreamError::NoSeedToken => BackendError::NoSeedToken {},
        LanguageModelStreamError::ContextOverflow => BackendError::ContextOverflow {},
        LanguageModelStreamError::Vision(error) => BackendError::other(error),
    }
}

pub fn get_grammar(
    grammar: ShojiGrammar,
    tokenizer: &Tokenizer,
    stop_token_ids: &[i32],
    trigger_token_sequence: Option<Vec<u64>>,
) -> Result<UzuGrammar, GrammarError> {
    let config = match grammar {
        ShojiGrammar::JsonAny {
            ..
        } => GrammarConfig::builtin_json(),
        ShojiGrammar::JsonSchema {
            schema,
        } => GrammarConfig::json_schema_simple(schema),
        ShojiGrammar::Regex {
            pattern,
        } => GrammarConfig::regex(pattern, false),
    };
    UzuGrammar::new(&config, tokenizer, trigger_token_sequence, Some(stop_token_ids))
}

/// Tokenizes a grammar trigger without leading whitespace-only tokens.
/// Tokens combining whitespace with marker text retain their original encoding.
pub fn grammar_trigger_token_sequence(
    trigger: Option<&str>,
    tokenizer: &Tokenizer,
) -> Option<Vec<u64>> {
    let tag = trigger?;
    if tag.trim().is_empty() {
        return None;
    }

    let encoding = tokenizer.encode(tag, false).ok()?;
    let token_ids = encoding.get_ids();
    let leading_whitespace_tokens = token_ids
        .iter()
        .take_while(|&&token_id| {
            tokenizer.decode(&[token_id], false).is_ok_and(|text| !text.is_empty() && text.trim().is_empty())
        })
        .count();
    let token_ids: Vec<u64> =
        token_ids[leading_whitespace_tokens..].iter().map(|token_id| u64::from(*token_id)).collect();
    (!token_ids.is_empty()).then_some(token_ids)
}

/// Returns the end-of-thinking trigger only when it still has to be generated.
/// Toggle-capable models render the trigger into the generation prompt when
/// reasoning is disabled, in which case the grammar must engage immediately.
pub fn grammar_trigger_token_sequence_for_prompt(
    trigger_token_sequence: Option<&[u64]>,
    prompt: &[u64],
    tokenizer: &Tokenizer,
) -> Option<Vec<u64>> {
    let trigger_token_sequence = trigger_token_sequence.filter(|sequence| !sequence.is_empty())?;
    let trailing_tokens = prompt
        .windows(trigger_token_sequence.len())
        .rposition(|window| window == trigger_token_sequence)
        .map(|start| &prompt[start + trigger_token_sequence.len()..]);

    let trigger_is_in_generation_prompt = trailing_tokens.is_some_and(|trailing_tokens| {
        let Ok(trailing_tokens) = trailing_tokens.iter().copied().map(u32::try_from).collect::<Result<Vec<_>, _>>()
        else {
            return false;
        };
        tokenizer.decode(&trailing_tokens, false).is_ok_and(|suffix| suffix.trim().is_empty())
    });

    (!trigger_is_in_generation_prompt).then(|| trigger_token_sequence.to_vec())
}

pub fn get_max_context_length<B: Backend>(
    model: &LanguageModel<B>,
    context_length: ContextLength,
) -> Option<u32> {
    match context_length {
        ContextLength::Default {
            ..
        } => model.recommended_context_length(),
        ContextLength::Maximal {
            ..
        } => model.max_context_length(),
        ContextLength::Custom {
            length,
        } => Some(length.max(0) as u32),
    }
}

pub fn get_sampling_method<B: Backend>(
    model: &LanguageModel<B>,
    sampling_method: &ShojiSamplingPolicy,
) -> Result<UzuSamplingMethod, String> {
    match sampling_method {
        ShojiSamplingPolicy::Default {
            ..
        } => Ok(model.default_sampling_method()),
        ShojiSamplingPolicy::Custom {
            method,
        } => get_custom_sampling_method(method),
    }
}

/// The context ring stores two header words before the tokens and counts all of them in `u32`.
const MAX_SUFFIX_REPETITION_LENGTH: i64 = u32::MAX as i64 - 2;

fn get_custom_sampling_method(method: &ShojiSamplingMethod) -> Result<UzuSamplingMethod, String> {
    match method {
        ShojiSamplingMethod::Greedy {
            ..
        } => Ok(UzuSamplingMethod::Greedy),
        ShojiSamplingMethod::Stochastic {
            temperature,
            top_k,
            top_p,
            min_p,
            repetition_penalty,
            suffix_repetition_length,
        } => {
            // The GPU reads the narrow types, so narrow first and validate what it will read. `top_k` saturates: a
            // limit above `u32::MAX` means the same as `u32::MAX`, while `as` would wrap it to a small one or to zero.
            let temperature = temperature.map(|value| value as f32);
            let top_k = top_k.map(|value| value.clamp(0, u32::MAX.into()) as u32);
            let top_p = top_p.map(|value| value as f32);
            let min_p = min_p.map(|value| value as f32);
            let repetition_penalty = repetition_penalty.map(|value| value as f32);

            if let Some(temperature) = temperature
                && !(temperature.is_normal() && temperature > 0.0)
            {
                return Err(format!(
                    "stochastic sampling needs a finite temperature > 0, got {temperature}, use greedy sampling instead"
                ));
            }
            if let Some(top_k) = top_k
                && top_k < 1
            {
                return Err(format!("top_k must be >= 1, got {top_k}, leave it unset to disable it"));
            }
            if let Some(top_p) = top_p
                && !(top_p > 0.0 && top_p <= 1.0)
            {
                return Err(format!("top_p must be > 0 and <= 1, got {top_p}"));
            }
            if let Some(min_p) = min_p
                && !(0.0..=1.0).contains(&min_p)
            {
                return Err(format!("min_p must be >= 0 and <= 1, got {min_p}"));
            }
            if let Some(repetition_penalty) = repetition_penalty
                && !(repetition_penalty.is_normal() && repetition_penalty > 0.0)
            {
                return Err(format!("repetition_penalty must be finite and > 0, got {repetition_penalty}"));
            }
            if let Some(suffix_repetition_length) = suffix_repetition_length
                && !(1..=MAX_SUFFIX_REPETITION_LENGTH).contains(suffix_repetition_length)
            {
                return Err(format!(
                    "suffix_repetition_length must be >= 1 and <= {MAX_SUFFIX_REPETITION_LENGTH}, \
                     got {suffix_repetition_length}"
                ));
            }
            if repetition_penalty.is_some() && suffix_repetition_length.is_none() {
                return Err("repetition_penalty needs suffix_repetition_length".to_string());
            }
            Ok(UzuSamplingMethod::Stochastic {
                temperature,
                top_k,
                top_p,
                min_p,
                repetition_penalty,
                suffix_repetition_length: suffix_repetition_length.map(|value| value as u32),
            })
        },
    }
}

#[cfg(test)]
mod tests {
    use tokenizers::{
        AddedToken, Tokenizer,
        decoders::fuse::Fuse,
        models::{bpe::BPE, wordlevel::WordLevel},
        pre_tokenizers::byte_level::ByteLevel,
    };

    use super::{ShojiGrammar, get_grammar, grammar_trigger_token_sequence, grammar_trigger_token_sequence_for_prompt};

    fn tokenizer() -> Tokenizer {
        let model = WordLevel::builder()
            .vocab(
                [
                    ("<unk>".to_string(), 0),
                    ("</think>".to_string(), 1),
                    ("\n\n".to_string(), 2),
                    ("next".to_string(), 3),
                ]
                .into_iter()
                .collect(),
            )
            .build()
            .unwrap();
        let mut tokenizer = Tokenizer::new(model);
        tokenizer.with_decoder(Some(Fuse::new()));
        tokenizer
    }

    #[test]
    fn grammar_engages_immediately_when_prompt_closes_reasoning() {
        let tokenizer = tokenizer();

        assert_eq!(grammar_trigger_token_sequence_for_prompt(Some(&[1]), &[1, 2], &tokenizer), None);
    }

    #[test]
    fn grammar_waits_for_trigger_when_only_history_contains_it() {
        let tokenizer = tokenizer();

        assert_eq!(grammar_trigger_token_sequence_for_prompt(Some(&[1]), &[1, 2, 3], &tokenizer), Some(vec![1]));
    }

    // Like Qwen's tokenizer, merge adjacent newlines while keeping the thinking
    // tags as special tokens. No model download is needed to reproduce the bug.
    fn bpe_tokenizer() -> Tokenizer {
        let vocab = [
            ("<unk>", 0),
            ("Ċ", 1),
            ("ĊĊ", 2),
            ("<think>", 3),
            ("</think>", 4),
            ("Y", 5),
            ("E", 6),
            ("S", 7),
            ("N", 8),
            ("O", 9),
            ("{", 10),
            ("}", 11),
            ("<eos>", 12),
            ("Ġ", 13),
            ("ĠY", 14),
        ]
        .map(|(token, id)| (token.to_string(), id));
        let model = BPE::builder()
            .vocab_and_merges(vocab, vec![("Ċ".into(), "Ċ".into()), ("Ġ".into(), "Y".into())])
            .build()
            .unwrap();
        let mut tokenizer = Tokenizer::new(model);
        tokenizer.with_pre_tokenizer(Some(ByteLevel::new(false, false, true)));
        tokenizer.with_decoder(Some(ByteLevel::default()));
        tokenizer.add_special_tokens(&[
            AddedToken::from("<think>", true),
            AddedToken::from("</think>", true),
            AddedToken::from("<eos>", true),
        ]);
        tokenizer
    }

    fn encode(
        tokenizer: &Tokenizer,
        text: &str,
    ) -> Vec<u64> {
        tokenizer.encode(text, false).unwrap().get_ids().iter().map(|id| u64::from(*id)).collect()
    }

    fn grammars() -> [ShojiGrammar; 3] {
        [
            ShojiGrammar::Regex {
                pattern: "(YES|NO)".into(),
            },
            ShojiGrammar::JsonAny {},
            ShojiGrammar::JsonSchema {
                schema: r#"{"type":"object","additionalProperties":false}"#.into(),
            },
        ]
    }

    #[test]
    fn grammar_engages_when_prompt_closes_reasoning_with_merged_newlines() {
        let tokenizer = bpe_tokenizer();
        assert_eq!(encode(&tokenizer, "\n</think>"), [1, 4]);
        let prompt = encode(&tokenizer, "<think>\n\n</think>\n\n");
        assert_eq!(prompt, [3, 2, 4, 2]);
        let trigger = grammar_trigger_token_sequence(Some("\n</think>"), &tokenizer);
        let trigger = grammar_trigger_token_sequence_for_prompt(trigger.as_deref(), &prompt, &tokenizer);
        assert_eq!(trigger, None);

        for config in grammars() {
            let mut grammar = get_grammar(config, &tokenizer, &[12], trigger.clone()).unwrap();
            assert!(grammar.next_bitmask(&mut [0]));
        }
    }

    #[test]
    fn grammar_engages_after_generated_trigger_with_merged_newlines() {
        let tokenizer = bpe_tokenizer();
        let trigger = grammar_trigger_token_sequence(Some("\n</think>"), &tokenizer);
        let prompt = encode(&tokenizer, "<think>\n");
        let trigger = grammar_trigger_token_sequence_for_prompt(trigger.as_deref(), &prompt, &tokenizer);

        for config in grammars() {
            let mut grammar = get_grammar(config, &tokenizer, &[12], trigger.clone()).unwrap();
            assert!(!grammar.next_bitmask(&mut [0]));
            grammar.accept_token(2).unwrap(); // merged newlines during reasoning
            assert!(!grammar.next_bitmask(&mut [0]));
            grammar.accept_token(4).unwrap(); // </think>
            assert!(grammar.next_bitmask(&mut [0]));
            // Speculative rollback across the trigger must restore reasoning.
            grammar.rollback(1);
            assert!(!grammar.next_bitmask(&mut [0]));
            grammar.accept_token(4).unwrap();
            assert!(grammar.next_bitmask(&mut [0]));
        }
    }

    #[test]
    fn grammar_trigger_preserves_multi_token_tags() {
        let tokenizer = bpe_tokenizer();
        let trigger = grammar_trigger_token_sequence(Some("\n</think><think>"), &tokenizer);
        assert_eq!(trigger, Some(vec![4, 3]));
        let prompt = encode(&tokenizer, "<think>\n\n</think><think>\n\n");
        assert_eq!(grammar_trigger_token_sequence_for_prompt(trigger.as_deref(), &prompt, &tokenizer), None);
        let history = encode(&tokenizer, "</think><think>\nYES<think>\n");
        assert_eq!(grammar_trigger_token_sequence_for_prompt(trigger.as_deref(), &history, &tokenizer), trigger);
    }

    #[test]
    fn grammar_trigger_preserves_whitespace_fused_with_marker_text() {
        let tokenizer = bpe_tokenizer();
        let expected = encode(&tokenizer, " YES");
        assert_eq!(expected, [14, 6, 7]);
        assert_ne!(expected, encode(&tokenizer, "YES"));

        // Preserve the fused space even when a separate newline precedes it.
        for tag in [" YES", "\n YES"] {
            let trigger = grammar_trigger_token_sequence(Some(tag), &tokenizer);
            assert_eq!(trigger.as_deref(), Some(expected.as_slice()));

            let prompt = encode(&tokenizer, "<think>\n\n YES\n\n");
            assert_eq!(grammar_trigger_token_sequence_for_prompt(trigger.as_deref(), &prompt, &tokenizer), None);

            let prompt = encode(&tokenizer, "<think>\n");
            let trigger = grammar_trigger_token_sequence_for_prompt(trigger.as_deref(), &prompt, &tokenizer);
            let mut grammar = get_grammar(
                ShojiGrammar::Regex {
                    pattern: "(YES|NO)".into(),
                },
                &tokenizer,
                &[12],
                trigger,
            )
            .unwrap();
            for token in encode(&tokenizer, "\n\n YES") {
                assert!(!grammar.next_bitmask(&mut [0]));
                grammar.accept_token(token).unwrap();
            }
            assert!(grammar.next_bitmask(&mut [0]));
        }
    }

    #[test]
    fn gemma_codec_grammar_waits_for_the_closing_channel_marker() {
        use hanashi::chat::hanashi::config::HanashiConfig;
        use shoji::types::{basic::ReasoningEffort, session::chat::ChatMessage};

        let config = HanashiConfig::Gemma4.resolve().unwrap().rendering;
        let mut tokenizer = bpe_tokenizer();
        tokenizer.add_special_tokens(&[AddedToken::from("<|channel>", true), AddedToken::from("<channel|>", true)]);
        let opening = tokenizer.token_to_id("<|channel>").unwrap() as u64;
        let closing = tokenizer.token_to_id("<channel|>").unwrap() as u64;
        let trigger = grammar_trigger_token_sequence(config.grammar_trigger(&[]), &tokenizer);
        assert_eq!(trigger, Some(vec![closing]));

        for grammar_config in grammars() {
            let mut grammar = get_grammar(grammar_config, &tokenizer, &[12], trigger.clone()).unwrap();
            grammar.accept_token(opening).unwrap();
            assert!(!grammar.next_bitmask(&mut [0]));
            grammar.accept_token(5).unwrap();
            assert!(!grammar.next_bitmask(&mut [0]));
            grammar.accept_token(closing).unwrap();
            assert!(grammar.next_bitmask(&mut [0]));
        }

        let disabled = [ChatMessage::system().with_reasoning_effort(ReasoningEffort::Disabled)];
        let trigger = grammar_trigger_token_sequence(config.grammar_trigger(&disabled), &tokenizer);
        assert_eq!(trigger, None);
        for grammar_config in grammars() {
            let mut grammar = get_grammar(grammar_config, &tokenizer, &[12], trigger.clone()).unwrap();
            assert!(grammar.next_bitmask(&mut [0]));
        }
    }

    #[test]
    fn grammar_trigger_ignores_missing_or_whitespace_only_tags() {
        let tokenizer = bpe_tokenizer();
        for tag in [None, Some(""), Some("\n\n")] {
            assert_eq!(grammar_trigger_token_sequence(tag, &tokenizer), None);
        }
    }
}

#[cfg(test)]
mod sampling_tests {
    use shoji::types::basic::SamplingMethod as ShojiSamplingMethod;
    use uzu_engine::engine::language_model::stream::SamplingMethod as UzuSamplingMethod;

    use super::get_custom_sampling_method;

    fn stochastic(temperature: Option<f64>) -> ShojiSamplingMethod {
        ShojiSamplingMethod::Stochastic {
            temperature,
            top_k: None,
            top_p: Some(0.9),
            min_p: None,
            repetition_penalty: None,
            suffix_repetition_length: None,
        }
    }

    #[test]
    fn stochastic_rejects_non_positive_temperature() {
        // 1e-50 is zero as `f32`, 1e-40 has an infinite reciprocal, and 1e300 is infinite.
        for temperature in [0.0, -0.5, f64::NAN, 1e-50, 1e-40, 1e300] {
            assert!(get_custom_sampling_method(&stochastic(Some(temperature))).is_err(), "temperature {temperature}");
        }
    }

    #[test]
    fn stochastic_accepts_positive_or_unset_temperature() {
        for temperature in [Some(0.7), None] {
            assert!(matches!(
                get_custom_sampling_method(&stochastic(temperature)),
                Ok(UzuSamplingMethod::Stochastic { .. })
            ));
        }
    }

    fn with_repetition(
        repetition_penalty: Option<f64>,
        suffix_repetition_length: Option<i64>,
    ) -> ShojiSamplingMethod {
        ShojiSamplingMethod::Stochastic {
            temperature: Some(0.7),
            top_k: None,
            top_p: Some(0.9),
            min_p: None,
            repetition_penalty,
            suffix_repetition_length,
        }
    }

    #[test]
    fn stochastic_rejects_invalid_repetition_settings() {
        for (penalty, suffix) in [
            (Some(0.0), Some(64)),
            (Some(f64::NAN), Some(64)),
            (Some(1e-50), Some(64)),
            (Some(1.1), Some(0)),
            (Some(1.1), Some(u32::MAX.into())),
            (Some(1.1), Some((1 << 32) + 64)),
            (None, Some(0)),
            (Some(1.1), None),
        ] {
            assert!(get_custom_sampling_method(&with_repetition(penalty, suffix)).is_err(), "{penalty:?} {suffix:?}");
        }
    }

    #[test]
    fn stochastic_accepts_valid_repetition_settings() {
        for (penalty, suffix) in [(Some(1.1), Some(64)), (None, None), (None, Some(64))] {
            assert!(matches!(
                get_custom_sampling_method(&with_repetition(penalty, suffix)),
                Ok(UzuSamplingMethod::Stochastic { .. })
            ));
        }
    }

    fn with_filters(
        top_k: Option<i64>,
        top_p: Option<f64>,
        min_p: Option<f64>,
    ) -> ShojiSamplingMethod {
        ShojiSamplingMethod::Stochastic {
            temperature: Some(0.7),
            top_k,
            top_p,
            min_p,
            repetition_penalty: None,
            suffix_repetition_length: None,
        }
    }

    #[test]
    fn stochastic_rejects_invalid_filters() {
        for (top_k, top_p, min_p) in [
            (Some(0), None, None),
            (Some(-1), None, None),
            (None, Some(0.0), None),
            (None, Some(1e-50), None),
            (None, Some(1.1), None),
            (None, Some(f64::NAN), None),
            (None, None, Some(-0.1)),
            (None, None, Some(1.1)),
            (None, None, Some(f64::NAN)),
        ] {
            assert!(
                get_custom_sampling_method(&with_filters(top_k, top_p, min_p)).is_err(),
                "{top_k:?} {top_p:?} {min_p:?}"
            );
        }
    }

    #[test]
    fn stochastic_saturates_top_k_above_u32() {
        for requested in [1_i64 << 32, (1 << 32) + 1, i64::MAX] {
            let Ok(UzuSamplingMethod::Stochastic {
                top_k,
                ..
            }) = get_custom_sampling_method(&with_filters(Some(requested), None, None))
            else {
                panic!("top_k {requested} is valid");
            };
            assert_eq!(top_k, Some(u32::MAX));
        }
    }

    #[test]
    fn stochastic_accepts_valid_filters() {
        for (top_k, top_p, min_p) in [(Some(1), Some(1.0), Some(0.0)), (None, None, Some(1.0))] {
            assert!(matches!(
                get_custom_sampling_method(&with_filters(top_k, top_p, min_p)),
                Ok(UzuSamplingMethod::Stochastic { .. })
            ));
        }
    }
}
