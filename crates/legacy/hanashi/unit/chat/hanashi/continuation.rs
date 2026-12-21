use std::sync::{Arc, atomic::Ordering};

use shoji::types::{basic::ReasoningEffort, session::chat::ChatMessage};
use tokenizers::{
    AddedToken, Tokenizer,
    models::bpe::{BPE, Vocab},
    pre_tokenizers::byte_level::ByteLevel,
};

use crate::{
    Encoding as _,
    chat::{
        Completion, Encoding,
        hanashi::{HanashiEncodingImpl, config::HanashiConfig},
    },
};

fn encoding() -> HanashiEncodingImpl {
    let vocab: Vocab = ByteLevel::alphabet().into_iter().enumerate().map(|(i, c)| (c.to_string(), i as u32)).collect();
    let mut tokenizer = Tokenizer::new(BPE::builder().vocab_and_merges(vocab, vec![]).build().unwrap());
    tokenizer.with_pre_tokenizer(Some(ByteLevel::new(false, false, false)));
    tokenizer.with_decoder(Some(ByteLevel::new(false, false, false)));
    let config = HanashiConfig::Qwen4;
    let markers = config.resolve().unwrap().parsing.framing_config().tokens;
    tokenizer.add_special_tokens(&markers.into_iter().map(|t| AddedToken::from(t, true)).collect::<Vec<_>>());
    tokenizer.add_tokens(&["user", "assistant", "system"].map(|t| AddedToken::from(t, false)));
    HanashiEncodingImpl::new(config, Arc::new(tokenizer)).unwrap()
}

fn initial() -> Vec<ChatMessage> {
    vec![
        ChatMessage::system().with_reasoning_effort(ReasoningEffort::Disabled),
        ChatMessage::user().with_text("Start".into()),
    ]
}

fn next(live: &HanashiEncodingImpl) -> Vec<ChatMessage> {
    let mut h = live.state().messages.clone();
    h.push(ChatMessage::user().with_text("Next".into()));
    h
}

#[test]
fn initial_prefill_verified_append_and_edited_history_each_encode_once() {
    let live = encoding();
    let count_encodings = live.full_encodings.clone();
    let mut session = Encoding::Hanashi(live);
    assert_eq!(session.encode_next(&initial(), None, |_| Some(())).unwrap(), None);
    assert_eq!(count_encodings.load(Ordering::Relaxed), 1);
    for (edited, count) in [(false, 2), (true, 3)] {
        session.decode(session.tokenize("OK\n\n").unwrap()).unwrap();
        let mut h = session.state().messages.clone();
        if edited {
            h[1] = ChatMessage::user().with_text("Edited".into());
        }
        h.push(ChatMessage::user().with_text("Next".into()));
        let reused = session.encode_next(&h, Some(Completion::Length), |_| Some(())).unwrap().is_some();
        assert_eq!(reused, !edited);
        assert_eq!(count_encodings.load(Ordering::Relaxed), count);
        assert!(session.state().messages.starts_with(&h));
    }
}

#[test]
fn missing_record_requires_an_exact_stop_or_a_fresh_prefill() {
    for (sample, completion, expected) in [
        ("OK<|im_end|>", Completion::Stop, true),
        ("OK  <|im_end|>", Completion::Stop, false),
        ("OK", Completion::Length, false),
    ] {
        let mut live = encoding();
        live.encode(initial()).unwrap();
        live.decode(live.tokenize(sample).unwrap()).unwrap();
        let h = next(&live);
        live.prompt = None;
        let count_encodings = live.full_encodings.clone();
        count_encodings.store(0, Ordering::Relaxed);
        let mut session = Encoding::Hanashi(live);
        let reused = session.encode_next(&h, Some(completion), |_| Some(())).unwrap().is_some();
        assert_eq!(reused, expected);
        assert_eq!(count_encodings.load(Ordering::Relaxed), 1);
        let Encoding::Hanashi(mut live) = session else {
            unreachable!()
        };
        assert_eq!(live.prompt.as_ref().unwrap().sample_start, live.state().tokens.len());
        live.decode(live.tokenize("more\n\n").unwrap()).unwrap();
        assert!(live.try_append_after(&next(&live), Completion::Length).unwrap().is_some());
    }
}

#[test]
fn a_late_suffix_mismatch_or_capacity_rejection_preserves_the_full_fallback() {
    let mut live = encoding();
    live.encode(initial()).unwrap();
    live.decode(live.tokenize("OK\n\n").unwrap()).unwrap();
    let h = next(&live);
    let before = live.state().clone();
    let (mut candidate, cut) = live.plan_append(&h, Some(Completion::Length)).unwrap();
    let expected = candidate.state().clone();
    let cut = cut.unwrap();
    assert!(candidate.state.tokens.len() > cut + 2);
    candidate.state.tokens[cut + 2].value.push('!');
    assert!(!live.verify_suffix(&candidate, cut).unwrap());
    assert_eq!(*live.state(), before);

    let count_encodings = live.full_encodings.clone();
    count_encodings.store(0, Ordering::Relaxed);
    let mut session = Encoding::Hanashi(live);
    let mut attempts = 0;
    let reused = session
        .encode_next(&h, Some(Completion::Length), |_| {
            attempts += 1;
            None::<()>
        })
        .unwrap()
        .is_some();
    assert!(!reused);
    assert_eq!(attempts, 1);
    assert_eq!(count_encodings.load(Ordering::Relaxed), 1);
    assert_eq!(*session.state(), expected);
}

#[test]
fn a_shifted_real_pad_or_changed_prior_prompt_is_rejected() {
    let mut live = encoding();
    live.encode(initial()).unwrap();
    live.decode(live.tokenize("OK").unwrap()).unwrap();
    let h = next(&live);
    let record = live.prompt.as_mut().unwrap();
    record.image_pad_offsets.push(2);
    assert!(live.try_append_after(&h, Completion::Length).unwrap().is_none());
    let record = live.prompt.as_mut().unwrap();
    record.image_pad_offsets.clear();
    record.canonical.insert_str(0, "different date");
    assert!(live.try_append_after(&h, Completion::Length).unwrap().is_none());
}

#[test]
fn typed_xml_parameters_compare_json_without_coercing_strings_or_duplicate_fields() {
    use shoji::types::basic::ToolCall;

    for value in [
        serde_json::json!(23),
        serde_json::json!(true),
        serde_json::Value::Null,
        serde_json::json!([1, 2]),
        serde_json::json!({"nested":false}),
    ] {
        let call = ToolCall {
            identifier: None,
            name: "inspect".into(),
            arguments: serde_json::json!({"arg":value}).into(),
        };
        let param = |s: &str| format!("<function=inspect><parameter=arg>{s}</parameter></function>");
        let canonical = param(&value.to_string());
        let sampled = param(&format!("\n{value}\n"));
        assert!(super::frames::same_call(&sampled, &canonical, &call));
        assert!(!super::frames::same_call(&param("0"), &canonical, &call));
        assert!(!super::frames::same_call(&param(r#"{"nested":true,"nested":false}"#), &canonical, &call));
    }
}
