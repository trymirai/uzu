use std::sync::Arc;

use hanashi::{
    Encoding as _,
    chat::hanashi::{HanashiEncodingImpl, config::HanashiConfig},
};
use shoji::{
    traits::backend::chat_token::TokenClass,
    types::{
        basic::{ReasoningEffort, ToolDescription, ToolFunction, ToolNamespace, Value},
        session::chat::{ChatContentBlock, ChatMessage, ChatRole},
    },
};
use tokenizers::{AddedToken, Tokenizer, models::bpe::BPE, pre_tokenizers::byte_level::ByteLevel};

fn encoding(config: HanashiConfig) -> HanashiEncodingImpl {
    encoding_with_eos(config, "<eos>")
}

fn encoding_with_eos(
    config: HanashiConfig,
    eos: &str,
) -> HanashiEncodingImpl {
    encoding_with_markers(config, eos, |_| true)
}

fn encoding_with_markers(
    config: HanashiConfig,
    eos: &str,
    is_special: impl Fn(&str) -> bool,
) -> HanashiEncodingImpl {
    let mut config = config.resolve().unwrap();
    let mut alphabet: Vec<_> = ByteLevel::alphabet().into_iter().collect();
    alphabet.sort_unstable();
    let vocabulary: [(String, u32); 256] = alphabet
        .into_iter()
        .enumerate()
        .map(|(index, value)| (value.to_string(), index as u32))
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    let model = BPE::builder().vocab_and_merges(vocabulary, Vec::new()).build().unwrap();
    let mut tokenizer = Tokenizer::new(model);
    tokenizer.with_pre_tokenizer(Some(ByteLevel::new(false, false, false)));
    tokenizer.with_decoder(Some(ByteLevel::new(false, false, false)));
    tokenizer.add_tokens(
        &["system", "user", "assistant", "tool", "model", "inspect"].map(|value| AddedToken::from(value, false)),
    );
    let mut markers = config.parsing.framing_config().tokens;
    markers.extend(["<bos>".to_string(), eos.to_string()]);
    if let Some(image_pad) = &config.tokens.image_pad_token {
        markers.push(image_pad.clone());
    }
    let (special, ordinary): (Vec<_>, Vec<_>) = markers.into_iter().partition(|marker| is_special(marker));
    tokenizer.add_special_tokens(&special.into_iter().map(|value| AddedToken::from(value, true)).collect::<Vec<_>>());
    tokenizer.add_tokens(&ordinary.into_iter().map(|value| AddedToken::from(value, false)).collect::<Vec<_>>());
    config.tokens.bos_token_id = tokenizer.token_to_id("<bos>");
    config.tokens.eos_token_id = tokenizer.token_to_id(eos);
    HanashiEncodingImpl::new(
        HanashiConfig::Custom {
            config,
        },
        Arc::new(tokenizer),
    )
    .unwrap()
}

fn decode(
    encoding: &mut HanashiEncodingImpl,
    text: &str,
) {
    for id in encoding.tokenize(text).unwrap() {
        // Sample a valid alternative tokenization, as an autoregressive model can.
        if encoding.tokenize("inspect").unwrap() == [id] {
            for character in "inspect".chars() {
                let id = encoding.tokenize(&character.to_string()).unwrap()[0];
                encoding.decode(vec![id]).unwrap();
            }
        } else {
            encoding.decode(vec![id]).unwrap();
        }
    }
}

fn tool_call(options: &str) -> String {
    format!("<tool_call>\n<function=inspect>\n<parameter=options>\n{options}\n</parameter>\n</function>\n</tool_call>")
}

fn history() -> Vec<ChatMessage> {
    vec![
        ChatMessage::system().with_reasoning_effort(ReasoningEffort::Disabled),
        ChatMessage::developer().with_block(ChatContentBlock::Tools {
            namespaces: vec![ToolNamespace {
                name: "functions".to_string(),
                description: None,
                tools: vec![ToolDescription::Function {
                    tool_function: ToolFunction {
                        name: "inspect".to_string(),
                        description: String::new(),
                        parameters: Some(Value::from(serde_json::json!({"type": "object"}))),
                        return_definition: None,
                    },
                }],
            }],
        }),
        ChatMessage::user().with_text("Inspect the repository.".to_string()),
    ]
}

fn add_tool_result(
    encoding: &HanashiEncodingImpl,
    history: &mut Vec<ChatMessage>,
    options: &str,
) {
    let mut assistant = encoding.state().messages.last().unwrap().clone();
    let ChatContentBlock::ToolCall {
        value,
    } = assistant.content.last_mut().unwrap()
    else {
        panic!("expected a tool call");
    };
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&value.arguments.json).unwrap(),
        serde_json::json!({"options": options})
    );
    // Nagare assigns an ID after parsing; it is absent from the sampled encoding.
    value.identifier = Some(format!("call-{}", history.len()));
    let identifier = value.identifier.clone();
    history.push(assistant);
    history.push(ChatMessage::tool().with_block(ChatContentBlock::ToolCallResult {
        identifier,
        name: Some("inspect".to_string()),
        value: Value::from(serde_json::json!("done")),
    }));
}

#[test]
fn muse_glimmer_can_still_call_a_tool_named_commentary() {
    let mut encoding = encoding(HanashiConfig::MuseGlimmer);
    encoding.encode(vec![ChatMessage::user().with_text("Review.".into())]).unwrap();
    decode(
        &mut encoding,
        concat!(
            " to=commentary<|message|><atem:function_calls>\n<atem:invoke name=\"commentary\">\n",
            "</atem:invoke>\n</atem:function_calls><|eot|>"
        ),
    );
    let assistant = encoding.state().messages.last().unwrap();
    assert_eq!(assistant.text(), None);
    assert_eq!(assistant.tool_calls()[0].name, "commentary");
}

#[test]
fn muse_glimmer_15_renders_numeric_reasoning_strengths() {
    let config: HanashiConfig = serde_json::from_str(r#"{"name":"muse-glimmer-1.5"}"#).unwrap();
    assert_eq!(config.default_reasoning_effort().unwrap(), Some(ReasoningEffort::XHigh));
    assert!(!config.capabilities().unwrap().supports_disable_reasoning);
    for (effort, strength) in [
        (None, 512),
        (Some(ReasoningEffort::Default), 512),
        (Some(ReasoningEffort::Low), 8),
        (Some(ReasoningEffort::Medium), 32),
        (Some(ReasoningEffort::High), 256),
        (Some(ReasoningEffort::XHigh), 512),
    ] {
        let mut messages = Vec::new();
        if let Some(effort) = effort {
            messages.push(ChatMessage::system().with_reasoning_effort(effort));
        }
        messages.push(ChatMessage::user().with_text("Explain <|eot|>".into()));
        let prompt = canonical_text(config.clone(), messages);
        assert!(prompt.contains(&format!("Reasoning strength: {strength}.")));
        assert!(prompt.ends_with("<|start|>user<|message|>Explain < |eot|><|eot|><|start|>assistant"));
    }
}

#[test]
fn muse_glimmer_15_commentary_and_tool_call_survive_continuation() {
    let config = HanashiConfig::MuseGlimmer15;
    let mut encoding = encoding(config.clone());
    let mut history = history();
    history[0] = ChatMessage::system().with_reasoning_effort(ReasoningEffort::High);
    encoding.encode(history.clone()).unwrap();
    let completion = concat!(
        " to=self<|message|>Check first.<|eom|>",
        "<|start|>assistant to=commentary<|message|>Checking.<|eom|>",
        "<|start|>assistant to=inspect<|message|>",
        "<atem:function_calls>\n<atem:invoke name=\"inspect\">\n",
        "<atem:parameter name=\"options\">files</atem:parameter>\n",
        "</atem:invoke>\n</atem:function_calls><|eot|>"
    );
    decode(&mut encoding, completion);
    let assistant = encoding.state().messages.last().unwrap();
    assert_eq!(assistant.reasoning().as_deref(), Some("Check first."));
    assert_eq!(assistant.text().as_deref(), Some("Checking."));
    let calls = assistant.tool_calls();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "inspect");
    add_tool_result(&encoding, &mut history, "files");
    let result = concat!(
        "<|start|>tool inspect<|message|><tool_output name=\"inspect\">\ndone\n",
        "</tool_output><|eot|><|start|>assistant"
    );
    assert!(canonical_text(config, history.clone()).ends_with(&format!("{completion}{result}")));
    assert!(encoding.try_append(&history).unwrap().is_some());
    assert!(encoding.state().text().ends_with(result));
    decode(&mut encoding, " to=user<|message|>Done.<|eot|>");
    assert_eq!(encoding.state().messages.last().unwrap().text().as_deref(), Some("Done."));
}

#[test]
fn muse_glimmer_tool_arguments_survive_continuation() {
    let config = HanashiConfig::MuseGlimmer;
    for options in [
        "printf '%s\\n' \"hello\", \"world\"\n",
        "héllo 🙂\n\"quoted\"\\path\n</atem:parametric>\n",
        "{\n  \"b\": 2,\n  \"a\": [1, true, null]\n}",
    ] {
        let mut encoding = encoding(config.clone());
        let mut history = history();
        history[0] = ChatMessage::system().with_reasoning_effort(ReasoningEffort::High);
        encoding.encode(history.clone()).unwrap();
        decode(
            &mut encoding,
            &format!(
                " to=inspect<|message|><atem:function_calls>\n<atem:invoke name=\"inspect\">\n\
                 <atem:parameter name=\"options\">{options}</atem:parameter>\n\
                 </atem:invoke>\n</atem:function_calls><|eot|>"
            ),
        );
        let sampled = encoding.state().tokens.clone();
        add_tool_result(&encoding, &mut history, options);
        let suffix = encoding.try_append(&history).unwrap().expect("must retain the sampled tool call");
        assert!(!suffix.is_empty());
        assert_eq!(&encoding.state().tokens[..sampled.len()], sampled);
        // A fresh session must be able to replay the same call as well.
        assert!(canonical_text(config.clone(), history).contains(options));
    }
}

#[test]
fn formatting_and_sampled_token_ids_survive_repeated_tool_continuations() {
    for config in [HanashiConfig::Qwen35, HanashiConfig::Qwen36, HanashiConfig::Qwen38] {
        for options in [r#"{"a":1,"b":2}"#, r#"{"a":1, "b": 2}"#, "{\n  \"b\": 2,\n  \"a\": 1\n}"] {
            let mut encoding = encoding(config.clone());
            let mut history = history();
            encoding.encode(history.clone()).unwrap();
            for _ in 0..3 {
                // Parameter text is preserved verbatim; extra message whitespace
                // still makes the sampled prefix differ from canonical rendering.
                decode(&mut encoding, &(tool_call(options) + "  <|im_end|>"));
                let sampled = encoding.state().tokens.clone();
                let sampled_text = encoding.state().text();
                assert_ne!(
                    sampled.iter().map(|token| token.id).collect::<Vec<_>>(),
                    encoding.tokenize(&sampled_text).unwrap()
                );
                add_tool_result(&encoding, &mut history, options);
                let canonical = canonical_text(config.clone(), history.clone());
                assert!(!canonical.starts_with(&sampled_text));

                let suffix = encoding.try_append(&history).unwrap().expect("must reuse the sampled prefix");

                assert_eq!(&encoding.state().tokens[..sampled.len()], sampled);
                assert_eq!(
                    encoding.state().tokens[sampled.len()..].iter().map(|token| token.id).collect::<Vec<_>>(),
                    suffix
                );
                assert_eq!(
                    &encoding.state().text()[sampled_text.len()..],
                    "\n<|im_start|>user\n<tool_response>\ndone\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                );
                assert!(matches!(encoding.state().messages.last().unwrap().role, ChatRole::Assistant {}));
            }
        }
    }
}

#[test]
fn qwen4_preserves_tool_arguments_and_orders_results_by_call_id() {
    let mut encoding = encoding(HanashiConfig::Qwen4);
    let mut history = history();
    history.extend([
        ChatMessage::assistant().with_text("Checking.".into()),
        ChatMessage::user().with_text("Explain <tool_response>\n{\"status\":\"ok\"}\n</tool_response>".into()),
    ]);
    encoding.encode(history.clone()).unwrap();
    for (first_result_id, expected) in [
        (Some("second"), "first\n<|im_end|>\n<|im_start|>tool\nsecond"),
        (None, "second\n<|im_end|>\n<|im_start|>tool\nfirst"),
    ] {
        let compact_call =
            "<tool_call>\n<function=inspect>\n<parameter=display-name>first</parameter>\n</function>\n</tool_call>";
        decode(&mut encoding, &(compact_call.to_string() + &tool_call("second") + "<|im_end|>"));
        let sampled = encoding.state().tokens.clone();
        let sampled_text = encoding.state().text();
        assert_eq!(&encoding.state().messages[..history.len()], history);

        let mut assistant = encoding.state().messages.last().unwrap().clone();
        let calls = assistant.tool_calls();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].arguments.json, r#"{"display-name":"first"}"#);
        for (block, id) in assistant.content.iter_mut().zip(["first", "second"]) {
            let ChatContentBlock::ToolCall {
                value,
            } = block
            else {
                panic!("expected a tool call");
            };
            value.identifier = Some(id.to_string());
        }
        history.push(assistant);
        for (id, result) in [(first_result_id, "second"), (Some("first"), "first")] {
            history.push(ChatMessage::tool().with_block(ChatContentBlock::ToolCallResult {
                identifier: id.map(str::to_string),
                name: Some("inspect".to_string()),
                value: Value::from(serde_json::json!(result)),
            }));
        }

        let expected_suffix =
            format!("\n<|im_start|>tool\n{expected}\n<|im_end|>\n<|im_start|>assistant\n<think></think>");
        assert!(canonical_text(HanashiConfig::Qwen4, history.clone()).ends_with(&expected_suffix));
        assert!(encoding.try_append(&history).unwrap().is_some());
        assert_eq!(&encoding.state().tokens[..sampled.len()], sampled);
        assert_eq!(&encoding.state().text()[sampled_text.len()..], expected_suffix);
    }
    decode(&mut encoding, "Done.<|im_end|>");
    assert_eq!(encoding.state().messages.last().unwrap().text().as_deref(), Some("Done."));
}

#[test]
fn structured_tool_results_render_as_json_without_changing_history() {
    for result in [
        serde_json::json!({
            "type": "line",
            "title": "Revenue < forecast: \"2026\"",
            "labels": ["January", "February"],
            "datasets": [{"label": "Revenue", "data": [12.5, 15.0]}],
        }),
        serde_json::json!({"error": "Invalid chart", "retryable": true, "details": null}),
        serde_json::json!([{"x": 1, "y": 2}, null, "point"]),
        serde_json::json!(12.5),
        serde_json::json!(true),
        serde_json::Value::Null,
        serde_json::json!("done"),
    ] {
        let config = HanashiConfig::Qwen38;
        let mut live = encoding(config.clone());
        let mut history = history();
        live.encode(history.clone()).unwrap();
        let options = r#"{"a":1, "b": 2}"#;
        decode(&mut live, &(tool_call(options) + "  <|im_end|>"));
        let sampled = live.state().tokens.clone();
        let sampled_text = live.state().text();
        add_tool_result(&live, &mut history, options);
        let result_index = history.len() - 1;
        let ChatContentBlock::ToolCallResult {
            value,
            ..
        } = &mut history[result_index].content[0]
        else {
            unreachable!();
        };
        *value = Value::from(result.clone());
        let original_result = history[result_index].clone();
        let text = result.as_str().map(str::to_owned).unwrap_or_else(|| result.to_string());
        let response = format!("<tool_response>\n{text}\n</tool_response>");

        live.try_append(&history).unwrap().expect("must continue after a structured tool result");

        assert_eq!(&live.state().tokens[..sampled.len()], sampled);
        assert_eq!(
            &live.state().text()[sampled_text.len()..],
            format!("\n<|im_start|>user\n{response}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        );
        assert_eq!(live.state().messages[result_index], original_result);
        assert_eq!(history[result_index], original_result);

        decode(&mut live, "Done.<|im_end|>");
        assert_eq!(live.state().messages[result_index], original_result);

        let mut replay = encoding(config);
        replay.encode(history).unwrap();
        assert!(replay.state().text().contains(&response));
        assert_eq!(replay.state().messages[result_index], original_result);
    }
}

#[test]
fn edited_history_and_render_context_are_rejected_without_mutation() {
    let mut encoding = encoding(HanashiConfig::Qwen38);
    let mut history = history();
    encoding.encode(history.clone()).unwrap();
    let options = r#"{"a":1, "b": 2}"#;
    decode(&mut encoding, &(tool_call(options) + "<|im_end|>"));
    add_tool_result(&encoding, &mut history, options);
    let original = encoding.state().clone();
    let mut edited = history.clone();
    edited[2] = ChatMessage::user().with_text("Different request.".to_string());
    assert!(encoding.try_append(&edited).unwrap().is_none());
    assert_eq!(*encoding.state(), original);
    let mut edited = history.clone();
    edited[0] = ChatMessage::system().with_reasoning_effort(ReasoningEffort::Default);
    assert!(encoding.try_append(&edited).unwrap().is_none());
    assert_eq!(*encoding.state(), original);
    let mut edited = history.clone();
    let ChatContentBlock::Tools {
        namespaces,
    } = &mut edited[1].content[0]
    else {
        unreachable!()
    };
    let ToolDescription::Function {
        tool_function,
    } = &mut namespaces[0].tools[0];
    tool_function.description = "Changed tool description.".to_string();
    assert!(encoding.try_append(&edited).unwrap().is_none());
    assert_eq!(*encoding.state(), original);
    // A rejected attempt must not poison a later valid continuation.
    assert!(encoding.try_append(&history).unwrap().is_some());
}

#[test]
fn partial_messages_and_unparsed_calls_are_rejected() {
    for tail in [tool_call(r#"{"a":1,"b":2}"#), "<tool_call>broken</tool_call><|im_end|>".to_string()] {
        let mut encoding = encoding(HanashiConfig::Qwen35);
        let mut history = history();
        encoding.encode(history.clone()).unwrap();
        decode(&mut encoding, &tail);
        history.push(encoding.state().messages.last().unwrap().clone());
        history.push(ChatMessage::user().with_text("Continue.".to_string()));
        let original = encoding.state().clone();
        assert!(encoding.try_append(&history).unwrap().is_none());
        assert_eq!(*encoding.state(), original);
    }
}

#[test]
fn different_message_delimiters_and_bos_are_supported() {
    let mut encoding = encoding(HanashiConfig::Gemma3);
    let mut history = vec![ChatMessage::user().with_text("Hello.".to_string())];
    encoding.encode(history.clone()).unwrap();
    decode(&mut encoding, "  Hello!  <end_of_turn>");
    let sampled = encoding.state().tokens.clone();
    history.push(encoding.state().messages.last().unwrap().clone());
    history.push(ChatMessage::user().with_text("Continue.".to_string()));
    let canonical = canonical_text(HanashiConfig::Gemma3, history.clone());
    assert!(!canonical.starts_with(&encoding.state().text()));
    assert!(encoding.try_append(&history).unwrap().is_some());
    assert_eq!(&encoding.state().tokens[..sampled.len()], sampled);
    assert!(encoding.state().text().ends_with("\n<start_of_turn>user\nContinue.<end_of_turn>\n<start_of_turn>model\n"));
}

fn canonical_text(
    config: HanashiConfig,
    history: Vec<ChatMessage>,
) -> String {
    let mut encoding = encoding(config);
    encoding.encode(history).unwrap();
    encoding.state().text()
}

#[test]
fn context_dependent_rewriting_of_previous_reasoning_is_rejected() {
    let mut config = HanashiConfig::Qwen38.resolve().unwrap();
    config.rendering.jinja.template.insert_str(0, "{%- set preserve_thinking = false %}");
    let config = HanashiConfig::Custom {
        config,
    };
    let mut encoding = encoding(config.clone());
    let mut history = vec![
        ChatMessage::system().with_reasoning_effort(ReasoningEffort::Default),
        ChatMessage::user().with_text("Say hello.".to_string()),
    ];
    encoding.encode(history.clone()).unwrap();
    decode(&mut encoding, "Some thought.\n</think>\n\nHello.<|im_end|>");
    history.push(encoding.state().messages.last().unwrap().clone());
    history.push(ChatMessage::user().with_text("Another question.".to_string()));
    let original = encoding.state().clone();
    assert!(original.text().contains("Some thought."));
    assert!(!canonical_text(config, history.clone()).contains("Some thought."));
    assert!(encoding.try_append(&history).unwrap().is_none());
    assert_eq!(*encoding.state(), original);
}

#[test]
fn reasoning_mode_change_that_only_affects_suffix_can_reuse_prefix() {
    let mut encoding = encoding(HanashiConfig::Qwen35);
    let mut history = history();
    encoding.encode(history.clone()).unwrap();
    let options = r#"{"a":1, "b": 2}"#;
    decode(&mut encoding, &(tool_call(options) + "<|im_end|>"));
    add_tool_result(&encoding, &mut history, options);
    history[0] = ChatMessage::system().with_reasoning_effort(ReasoningEffort::Default);
    let sampled = encoding.state().tokens.clone();
    assert!(encoding.try_append(&history).unwrap().is_some());
    assert_eq!(&encoding.state().tokens[..sampled.len()], sampled);
    assert!(encoding.state().text().ends_with("<|im_start|>assistant\n<think>\n"));
}

#[test]
fn unicode_survives_prefix_boundary_detection() {
    let mut encoding = encoding(HanashiConfig::Qwen38);
    let mut history = history();
    history[2] = ChatMessage::user().with_text("Проверь репозиторий 🦀".to_string());
    encoding.encode(history.clone()).unwrap();
    let options = r#"{"a":1, "b": 2}"#;
    decode(&mut encoding, &(tool_call(options) + "<|im_end|>"));
    add_tool_result(&encoding, &mut history, options);
    let sampled = encoding.state().tokens.clone();
    assert!(encoding.try_append(&history).unwrap().is_some());
    assert_eq!(&encoding.state().tokens[..sampled.len()], sampled);
}

#[test]
fn inkling_renders_and_streams_tool_turns() {
    let mut encoding = encoding_with_eos(HanashiConfig::Inkling2Mini, "<|content_model_end_sampling|>");
    let mut messages = history();
    encoding.encode(messages.clone()).unwrap();
    let prompt = encoding.state().text();
    assert_eq!(
        prompt,
        concat!(
            "<|message_system|>tool_declare<|content_xml|>",
            r#"[{"description":"","name":"inspect","parameters":{"type":"object"},"type":"function"}]"#,
            "<|end_message|><|message_system|><|content_text|>Thinking effort level: 0<|end_message|>",
            "<|message_user|><|content_text|>Inspect the repository.<|end_message|>"
        )
    );
    assert_eq!(encoding.grammar_trigger(), Some("<|content_text|>"));
    assert_eq!(encoding.state().messages.last(), Some(&ChatMessage::assistant()));

    let completion = concat!(
        "<|message_model|><|content_thinking|> why?\n<|end_message|>",
        "<|message_model|><|content_text|> A<|end_message|>",
        "<|content_tool_error|>B<|end_message|><|content_invoke_tool_text|>C <|end_message|>",
        r#"<|message_model|>inspect<|content_invoke_tool_json|>{"name":"inspect","args":{"a":[1,2],"z":3}}<|end_message|>"#,
        r#"<|content_invoke_tool_json|>{"name":"other","args":{}}<|end_message|>"#,
        "<|content_model_end_sampling|>"
    );
    decode(&mut encoding, completion);
    let mut reply = encoding.state().messages.last().unwrap().clone();
    assert!(
        matches!(&reply.content[..], [
        ChatContentBlock::Reasoning { value: reasoning },
        ChatContentBlock::Text { value: text },
        ChatContentBlock::ToolCall { value: first },
        ChatContentBlock::ToolCall { value: second },
    ] if reasoning == " why?\n" && text == " ABC " && first.name == "inspect"
        && serde_json::to_value(&first.arguments).unwrap() == serde_json::json!({"z":3,"a":[1,2]}) && second.name == "other"),
        "{reply:?}"
    );
    let ChatContentBlock::ToolCall {
        value,
    } = &mut reply.content[2]
    else {
        unreachable!()
    };
    value.identifier = Some("call-1".into());
    messages.push(reply);
    messages.push(
        ChatMessage::tool()
            .with_block(ChatContentBlock::ToolCallResult {
                identifier: Some("call-1".into()),
                name: None,
                value: Value::from(serde_json::json!("ok")),
            })
            .with_block(ChatContentBlock::Image {
                bytes: vec![],
            }),
    );
    let result = concat!(
        "<|message_tool|>inspect<|content_text|>ok<|end_message|>",
        "<|message_tool|>inspect<|content_image|><|unused_200054|><|end_message|>"
    );
    let sampled = encoding.state().tokens.clone();
    let appended = encoding.try_append(&messages).unwrap().unwrap();
    assert_eq!(appended, encoding.tokenize(result).unwrap());
    assert!(encoding.state().tokens.starts_with(&sampled));
    decode(&mut encoding, "<|content_text|> done <|end_message|><|content_model_end_sampling|>");
    assert_eq!(encoding.state().messages.last(), Some(&ChatMessage::assistant().with_text(" done ".into())));
    encoding.reset().unwrap();
    encoding.encode(messages).unwrap();
    let calls = concat!(
        r#"<|message_model|>inspect<|content_invoke_tool_json|>{"name":"inspect","args":{"a":[1,2],"z":3}}<|end_message|>"#,
        r#"<|message_model|>other<|content_invoke_tool_json|>{"name":"other","args":{}}<|end_message|>"#,
        "<|content_model_end_sampling|>"
    );
    assert!(encoding.state().text().ends_with(&format!("{calls}{result}")));
}

#[test]
fn qwen_tool_results_support_images_and_preserve_call_ordering() {
    for config in [HanashiConfig::Qwen35, HanashiConfig::Qwen36, HanashiConfig::Qwen38, HanashiConfig::Qwen4] {
        let mut encoding = encoding(config.clone());
        let pad_id = encoding.image_pad_token_id().expect("qwen vision config has image_pad_token");
        let mut messages = history();
        encoding.encode(messages.clone()).unwrap();
        let reply = format!("{}{}<|im_end|>", tool_call(r#"{"a":1}"#), tool_call(r#"{"b":2}"#));
        decode(&mut encoding, &reply);
        let mut assistant = encoding.state().messages.last().unwrap().clone();
        let mut ids = Vec::new();
        for block in &mut assistant.content {
            if let ChatContentBlock::ToolCall {
                value,
            } = block
            {
                let id = format!("call_{}", ids.len() + 1);
                value.identifier = Some(id.clone());
                ids.push(id);
            }
        }
        assert_eq!(ids.len(), 2);
        messages.push(assistant);
        // Supply second result first to also verify call-ID ordering on Qwen4 with multimodal tool results.
        messages.push(ChatMessage::tool().with_block(ChatContentBlock::ToolCallResult {
            identifier: Some(ids[1].clone()),
            name: Some("inspect".into()),
            value: Value::from(serde_json::json!("second")),
        }));
        messages.push(
            ChatMessage::tool()
                .with_block(ChatContentBlock::ToolCallResult {
                    identifier: Some(ids[0].clone()),
                    name: Some("inspect".into()),
                    value: Value::from(serde_json::json!("Read image file [image/png]")),
                })
                .with_block(ChatContentBlock::Image {
                    bytes: vec![1, 2, 3],
                }),
        );
        let sampled = encoding.state().tokens.clone();
        let suffix = encoding.try_append(&messages).unwrap().unwrap();
        assert!(encoding.state().tokens.starts_with(&sampled));
        assert_eq!(suffix.iter().filter(|&&id| id == pad_id).count(), 1);
        let rendered = encoding.state().text();
        assert!(rendered.contains("Read image file [image/png]<|vision_start|><|image_pad|><|vision_end|>"));
        if config == HanashiConfig::Qwen4 {
            let first_pos = rendered.find("Read image file [image/png]").unwrap();
            let second_pos = rendered.find("second").unwrap();
            assert!(first_pos < second_pos, "Qwen4 should order multimodal tool results by call id: {rendered}");
        }
    }
}

#[test]
fn literal_image_pad_token_in_text_never_emits_image_pad_token_id() {
    let mut encoding = encoding(HanashiConfig::Qwen4);
    let pad_id = encoding.image_pad_token_id().expect("qwen4 has image_pad_token");
    let mut messages = history();
    messages[2] = ChatMessage::user().with_text("Check literal <|image_pad|> in config".into());
    encoding.encode(messages.clone()).unwrap();
    assert_eq!(
        encoding.state().tokens.iter().filter(|token| token.id == pad_id).count(),
        0,
        "literal text must not produce image_pad_token_id"
    );
    assert!(encoding.state().text().contains("Check literal <|image_pad|> in config"));

    // Follow up with a tool call whose result contains BOTH literal <|image_pad|> AND a real image.
    decode(&mut encoding, &format!("{}<|im_end|>", tool_call(r#"{"path":"qwen4.json"}"#)));
    let assistant = encoding.state().messages.last().unwrap().clone();
    let call_id = assistant.tool_calls()[0].identifier.clone();
    messages.push(assistant);
    messages.push(
        ChatMessage::tool()
            .with_block(ChatContentBlock::ToolCallResult {
                identifier: call_id,
                name: Some("inspect".into()),
                value: Value::from(serde_json::json!(r#"{"image_pad_token":"<|image_pad|>"}"#)),
            })
            .with_block(ChatContentBlock::Image {
                bytes: vec![4, 5, 6],
            }),
    );

    let sampled = encoding.state().tokens.clone();
    let suffix = encoding.try_append(&messages).unwrap().unwrap();
    assert!(encoding.state().tokens.starts_with(&sampled), "KV prefix should be reused");
    assert_eq!(
        suffix.iter().filter(|&&id| id == pad_id).count(),
        1,
        "only the real ChatContentBlock::Image should emit image_pad_token_id"
    );
    assert_eq!(encoding.state().tokens.iter().filter(|token| token.id == pad_id).count(), 1);
    assert!(encoding.state().text().contains(r#"{"image_pad_token":"<|image_pad|>"}"#));
    assert!(encoding.state().text().contains("<|vision_start|><|image_pad|><|vision_end|>"));

    // Full re-encode must also emit exactly 1 pad_id.
    encoding.reset().unwrap();
    encoding.encode(messages).unwrap();
    assert_eq!(encoding.state().tokens.iter().filter(|token| token.id == pad_id).count(), 1);
}

/// Text of every span of the token layout.
fn classes(encoding: &HanashiEncodingImpl) -> Vec<(TokenClass, String)> {
    let layout = encoding.token_layout().unwrap();
    let tokens = &encoding.state().tokens;
    assert_eq!(layout.length, tokens.len());
    layout
        .spans
        .iter()
        .map(|span| {
            let tokens = &tokens[span.range.start as usize..span.range.end as usize];
            (span.class, tokens.iter().map(|token| token.value.as_str()).collect())
        })
        .collect()
}

#[test]
fn token_layout_follows_sampled_tokens_through_a_tool_loop() {
    use TokenClass::*;
    for config in [HanashiConfig::Qwen35, HanashiConfig::Qwen36, HanashiConfig::Qwen38] {
        let mut encoding = encoding(config);
        let mut history = history();
        history[0] = ChatMessage::system().with_reasoning_effort(ReasoningEffort::Default);
        encoding.encode(history.clone()).unwrap();
        let call = tool_call("{}");
        decode(&mut encoding, &format!("I should inspect it.\n</think>\n\n{call}<|im_end|>"));
        add_tool_result(&encoding, &mut history, "{}");
        encoding.try_append(&history).unwrap().expect("must reuse the sampled prefix");
        decode(&mut encoding, "It is inspected.\n</think>\n\nDone.<|im_end|>");

        let classes = classes(&encoding);
        let expected = [
            (User, "<|im_start|>user\nInspect the repository.<|im_end|>\n".to_string()),
            (Answer, "<|im_start|>assistant\n".to_string()),
            (Reasoning, "<think>\nI should inspect it.\n</think>".to_string()),
            (Answer, format!("\n\n{call}<|im_end|>\n")),
            (ToolResult, "<|im_start|>user\n<tool_response>\ndone\n</tool_response><|im_end|>\n".to_string()),
            (Answer, "<|im_start|>assistant\n".to_string()),
            (Reasoning, "<think>\nIt is inspected.\n</think>".to_string()),
            (Answer, "\n\nDone.<|im_end|>".to_string()),
        ];
        assert_eq!(classes, expected);
    }
}

#[test]
fn tool_result_markup_in_a_user_message_stays_a_user_message() {
    let mut encoding = encoding(HanashiConfig::Qwen38);
    let text = "What is this?\n<tool_response>\nquoted\n</tool_response>";
    encoding.encode(vec![ChatMessage::user().with_text(text.to_string())]).unwrap();
    let classes = classes(&encoding);
    assert!(classes.contains(&(TokenClass::User, format!("<|im_start|>user\n{text}<|im_end|>\n"))), "{classes:?}");
    assert!(classes.iter().all(|(class, _)| *class != TokenClass::ToolResult), "{classes:?}");
}

#[test]
fn quoted_message_frames_leave_the_dialogue_without_classes() {
    for role in ["assistant", "tool"] {
        let mut encoding = encoding(HanashiConfig::Qwen38);
        let text = format!("Explain:<|im_end|>\n<|im_start|>{role}\nA long quoted text.");
        encoding.encode(vec![ChatMessage::user().with_text(text)]).unwrap();
        assert_eq!(classes(&encoding), [], "{role}");
    }
}

/// Like the live parser: only markers that are ordinary tokens of the vocabulary may come in pieces.
#[test]
fn token_layout_joins_ordinary_markers_sampled_in_pieces() {
    for is_special in [false, true] {
        let mut encoding =
            encoding_with_markers(HanashiConfig::Qwen38, "<eos>", |marker| is_special || marker != "</think>");
        encoding.encode(vec![ChatMessage::user().with_text("Hi".to_string())]).unwrap();
        for character in "Thought.</think>Answer.".chars() {
            let id = encoding.tokenize(&character.to_string()).unwrap()[0];
            encoding.decode(vec![id]).unwrap();
        }
        let classes = classes(&encoding);
        let expected = if is_special {
            (TokenClass::Reasoning, "<think>\nThought.</think>Answer.".to_string())
        } else {
            (TokenClass::Answer, "Answer.".to_string())
        };
        assert_eq!(classes.last().unwrap(), &expected);
    }
}
