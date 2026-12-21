// Compared with main (cce956fc), including Nagare's exact-ID fallback.
// All plain replies reused. Qwen3 and Hanashi GPT-OSS missed whitespace
// variants on main. Require those too, with the same canonical suffix.
use std::sync::Arc;

use hanashi::{Encoding as _, chat::hanashi::HanashiEncodingImpl};

use super::{ChatContentBlock, Completion, HanashiConfig, decode, encoding, follow_up, helpers, user};

fn cases() -> [(HanashiConfig, &'static str, &'static str); 14] {
    use HanashiConfig::*;
    [
        (Gemma3, "", "<end_of_turn>"),
        (Gemma4, "", "<turn|>"),
        (Llama32, "", "<|eot_id|>"),
        (Lfm2, "", "<|im_end|>"),
        (Lfm25Instruct, "", "<|im_end|>"),
        (Lfm25Thinking, "", "<|im_end|>"),
        (Qwen3, "", "<|im_end|>"),
        (Qwen3Instruct, "", "<|im_end|>"),
        (Qwen35, "thought\n</think>\n\n", "<|im_end|>"),
        (Qwen38, "thought\n</think>\n\n", "<|im_end|>"),
        (Qwen4, "thought\n</think>\n\n", "<|im_end|>"),
        (MuseGlimmer, " to=user<|message|>", "<|eot|>"),
        (MuseGlimmer15, " to=user<|message|>", "<|eot|>"),
        (GptOss, "<|channel|>final<|message|>", "<|end|>"),
    ]
}

fn fixture_name(config: &HanashiConfig) -> Option<&'static str> {
    use HanashiConfig::*;
    Some(match config {
        Gemma4 => "google_gemma-4-E4B-it",
        Llama32 => "meta-llama_Llama-3.2-1B-Instruct",
        Lfm2 => "LiquidAI_LFM2-1.2B",
        Lfm25Instruct => "LiquidAI_LFM2.5-1.2B-Instruct",
        Lfm25Thinking => "LiquidAI_LFM2.5-1.2B-Thinking",
        Qwen3 => "Qwen_Qwen3-0.6B",
        Qwen3Instruct => "Qwen_Qwen3-4B-Instruct-2507",
        Qwen35 => "Qwen_Qwen3.5-0.8B",
        MuseGlimmer => "meta-models_Muse-Glimmer-30B",
        GptOss => "openai_gpt-oss-20b",
        _ => return None,
    })
}

// Suffixes recorded for "Next" on main. Keep this independent of the
// current renderer so simultaneous changes to both paths cannot mask a miss.
fn main_suffix(config: &HanashiConfig) -> &'static str {
    use HanashiConfig::*;
    match config {
        Gemma3 => "\n<start_of_turn>user\nNext<end_of_turn>\n<start_of_turn>model\n",
        Gemma4 => "\n<|turn>user\nNext<turn|>\n<|turn>model\n",
        Llama32 => {
            "<|start_header_id|>user<|end_header_id|>\n\nNext<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        },
        Lfm2 | Lfm25Instruct | Lfm25Thinking | Qwen3 | Qwen3Instruct => {
            "\n<|im_start|>user\nNext<|im_end|>\n<|im_start|>assistant\n"
        },
        Qwen35 | Qwen38 => "\n<|im_start|>user\nNext<|im_end|>\n<|im_start|>assistant\n<think>\n",
        Qwen4 => "\n<|im_start|>user\nNext<|im_end|>\n<|im_start|>assistant\n<think>",
        MuseGlimmer | MuseGlimmer15 => "<|start|>user<|message|>Next<|eot|><|start|>assistant",
        GptOss => "<|start|>user<|message|>Next<|end|><|start|>assistant",
        _ => panic!("missing main baseline for {config:?}"),
    }
}

fn check_turn(
    config: &HanashiConfig,
    header: &str,
    close: &str,
    reason: Completion,
    make: impl Fn() -> HanashiEncodingImpl,
) {
    // A length-limited reply must append the missing close exactly once
    // before the same next-turn suffix that main produced after a stop.
    let (sampled, missing) = match reason {
        Completion::Stop => (close, ""),
        Completion::Length => ("", close),
    };
    let expected = format!("{missing}{}", main_suffix(config));
    for text in ["OK", "  OK  ", "OK\n\n"] {
        let mut live = make();
        live.encode(vec![user("Hello")]).unwrap();
        decode(&mut live, &format!("{header}{text}{sampled}"));
        let retained = live.state().tokens.clone();
        let next = follow_up(&live);
        let mut edited = next.clone();
        let ChatContentBlock::Text {
            value,
        } = edited[1].content.last_mut().unwrap()
        else {
            unreachable!()
        };
        value.push(' ');
        assert!(live.try_append_after(&edited, reason).unwrap().is_none(), "{config:?} {text:?}");
        let suffix = live
            .try_append_after(&next, reason)
            .unwrap()
            .unwrap_or_else(|| panic!("lost reuse for {config:?} {text:?}"));
        assert!(live.state().tokens.starts_with(&retained), "{config:?}");
        assert_eq!(suffix, live.tokenize(&expected).unwrap(), "{config:?}");
        assert!(live.state().messages.starts_with(&next));
    }
}

fn check_models(reason: Completion) {
    for (config, header, close) in cases() {
        check_turn(&config, header, close, reason, || encoding(config.clone()));
        if let Some(model) = fixture_name(&config)
            && helpers::tokenizer_directory(model).exists()
        {
            let tokenizer = Arc::new(helpers::load_tokenizer(model));
            check_turn(&config, header, close, reason, || {
                HanashiEncodingImpl::new(config.clone(), tokenizer.clone()).unwrap()
            });
        }
    }
}

#[test]
fn completed_turns_preserve_sampled_ids_and_append_only_the_new_turn() {
    check_models(Completion::Stop);
}

#[test]
fn length_uses_the_same_text_normalization_but_appends_the_missing_close() {
    check_models(Completion::Length);
}
