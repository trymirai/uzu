mod helpers;

use std::sync::Arc;

use hanashi::{
    Encoding as _,
    chat::{
        Completion,
        hanashi::{HanashiEncodingImpl, config::HanashiConfig},
    },
};
use shoji::types::{
    basic::{ReasoningEffort, ToolDescription, ToolFunction, ToolNamespace, Value},
    session::chat::{ChatContentBlock, ChatMessage, ChatRole},
};
use tokenizers::{AddedToken, Tokenizer, models::bpe::BPE, pre_tokenizers::byte_level::ByteLevel};

fn encoding(config: HanashiConfig) -> HanashiEncodingImpl {
    encoding_with_eos(config, "<eos>")
}

fn encoding_with_eos(
    config: HanashiConfig,
    eos: &str,
) -> HanashiEncodingImpl {
    custom_encoding(config, eos, |_| {})
}

fn custom_encoding(
    config: HanashiConfig,
    eos: &str,
    customize: impl FnOnce(&mut Tokenizer),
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
    customize(&mut tokenizer);
    markers.retain(|marker| tokenizer.token_to_id(marker).is_none());
    tokenizer.add_special_tokens(&markers.into_iter().map(|value| AddedToken::from(value, true)).collect::<Vec<_>>());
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

fn user(text: &str) -> ChatMessage {
    ChatMessage::user().with_text(text.into())
}

#[test]
fn completed_turn_cannot_silently_rewrite_the_original_prompt() {
    for config in [HanashiConfig::Lfm25Instruct, HanashiConfig::Lfm25Thinking] {
        let mut live = encoding(config.clone());
        let mut h = vec![
            user("Start"),
            ChatMessage::assistant().with_text("<think>old</think>visible".into()),
            user("Continue"),
        ];
        live.encode(h.clone()).unwrap();
        assert!(live.state().text().contains("<think>old"));
        decode(&mut live, "OK<|im_end|>");
        h.push(live.state().messages.last().unwrap().clone());
        h.push(user("Next"));
        assert!(!canonical_text(config, h.clone()).contains("<think>old"));
        let before = live.state().clone();
        assert!(live.try_append(&h).unwrap().is_none());
        assert_eq!(*live.state(), before);
    }
}

#[test]
fn completed_call_requires_the_original_payload_and_bound_result() {
    let mut live = encoding(HanashiConfig::Qwen4);
    let mut h = history();
    live.encode(h.clone()).unwrap();
    decode(&mut live, &(tool_call("files") + "<|im_end|>"));
    add_tool_result(&live, &mut h, "files");
    let before = live.state().clone();
    let mut changed = h.clone();
    let ChatContentBlock::ToolCallResult {
        identifier,
        ..
    } = &mut changed[4].content[0]
    else {
        unreachable!()
    };
    *identifier = Some("wrong".into());
    assert!(live.try_append(&changed).unwrap().is_none());
    let mut changed = h.clone();
    let ChatContentBlock::ToolCall {
        value,
    } = &mut changed[3].content[0]
    else {
        unreachable!()
    };
    value.arguments = serde_json::json!({"options":"files "}).into();
    assert!(live.try_append(&changed).unwrap().is_none());
    assert_eq!(*live.state(), before);
    assert!(live.try_append(&h).unwrap().is_some());
}

#[test]
fn shared_tool_frame_reuses_only_exact_complete_call_boundaries() {
    for (tail, split, accept) in [
        ("", false, true),
        ("<start_function_response>", false, true),
        ("", true, false),
        ("<start_function_response>", true, false),
        ("<start_function_response>partial", false, false),
        ("<start_function_response><start_function_call>", false, false),
    ] {
        let mut live = encoding(HanashiConfig::FunctionGemma);
        let mut h = history();
        h.remove(0);
        h[0] = ChatMessage::developer()
            .with_text("You are a model that can do function calling with the following functions".into())
            .with_block(h[0].content[0].clone());
        live.encode(h.clone()).unwrap();
        let out = format!("<start_function_call>call:inspect{{}}<end_function_call>{tail}");
        if split {
            decode(&mut live, &out);
        } else {
            live.decode(live.tokenize(&out).unwrap()).unwrap();
        }
        let sampled = live.state().clone();
        let mut call = sampled.messages.last().unwrap().tool_calls().remove(0);
        call.identifier = Some("id".into());
        h.push(ChatMessage::assistant().with_tool_call(call));
        h.push(ChatMessage::tool().with_block(ChatContentBlock::ToolCallResult {
            identifier: Some("id".into()),
            name: Some("inspect".into()),
            value: serde_json::json!("done").into(),
        }));
        let mut wrong = h.clone();
        let ChatContentBlock::ToolCallResult {
            name,
            ..
        } = &mut wrong[3].content[0]
        else {
            unreachable!()
        };
        *name = Some("other".into());
        assert!(live.try_append(&wrong).unwrap().is_none());
        assert_eq!(*live.state(), sampled);
        let suffix = live.try_append(&h).unwrap();
        assert_eq!(suffix.is_some(), accept, "{tail:?} split={split}");
        if accept {
            assert!(live.state().tokens.starts_with(&sampled.tokens));
            assert_eq!(live.state().text().matches("<start_function_response>").count(), 1);
            assert!(live.state().text().ends_with("<end_function_response>"));
            let mut truncated = encoding(HanashiConfig::FunctionGemma);
            truncated.encode(h.clone()).unwrap();
            decode(&mut truncated, "Done  ");
            let missing = truncated.try_append_after(&follow_up(&truncated), Completion::Length).unwrap().unwrap();
            assert_eq!(missing[0], truncated.tokenize("<end_of_turn>").unwrap()[0]);

            decode(&mut live, "Done<end_of_turn>");
            assert_eq!(live.state().messages.last().unwrap().text().as_deref(), Some("Done"));
            let reply = live.state().clone();
            let next = follow_up(&live);
            let mut changed = next.clone();
            let ChatContentBlock::ToolCallResult {
                value,
                ..
            } = &mut changed[3].content[0]
            else {
                unreachable!()
            };
            *value = serde_json::json!("Changed").into();
            assert!(live.try_append(&changed).unwrap().is_none());
            assert!(live.try_append(&next).unwrap().is_some(), "{tail:?}");
            assert!(live.state().tokens.starts_with(&reply.tokens));
            assert!(live.state().messages.starts_with(&next));
        } else {
            assert_eq!(*live.state(), sampled);
        }
    }
}

fn follow_up(live: &HanashiEncodingImpl) -> Vec<ChatMessage> {
    let mut h = live.state().messages.clone();
    h.push(user("Next"));
    h
}

#[test]
fn output_limit_compares_each_content_field_after_its_header() {
    for (config, sample, close) in [
        (HanashiConfig::Qwen4, "\nthought\n</think>OK\n\n", "<|im_end|>"),
        (HanashiConfig::Qwen35, "thought\n</think>\nOK\n\n", "<|im_end|>"),
        (HanashiConfig::Qwen38, "thought\n</think>\nOK\n\n", "<|im_end|>"),
        (HanashiConfig::GptOss, "<|channel|>final<|message|>OK", "<|end|>"),
        (HanashiConfig::MuseGlimmer, " to=user<|message|>OK", "<|eot|>"),
    ] {
        let mut live = encoding(config.clone());
        live.encode(vec![user("Hello")]).unwrap();
        decode(&mut live, sample);
        let h = follow_up(&live);
        let before = live.state().clone();
        assert!(live.try_append(&h).unwrap().is_none());
        let suffix = live.try_append_after(&h, Completion::Length).unwrap().unwrap_or_else(|| panic!("{config:?}"));
        assert_eq!(suffix[0], live.tokenize(close).unwrap()[0]);
        assert!(live.state().tokens.starts_with(&before.tokens));
        assert_eq!(&live.state().messages[..h.len()], h);
        assert_eq!(live.state().messages.last().unwrap().text(), None);
    }
}

#[test]
fn identical_final_text_cannot_hide_a_changed_header_or_inner_close() {
    for (config, sample, old, new) in [
        (
            HanashiConfig::GptOss,
            "<|channel|>final<|message|>OK",
            "<|channel|>final<|message|>",
            "<|channel|>analysis<|message|>",
        ),
        (
            HanashiConfig::MuseGlimmer,
            " to=user<|message|>OK",
            "message.get('recipient') or 'user'",
            "message.get('recipient') or 'other'",
        ),
        (
            HanashiConfig::MuseGlimmer,
            " to=self<|message|>why<|eom|><|start|>assistant to=user<|message|>OK",
            "message['reasoning_content'] + '<|eom|>'",
            "message['reasoning_content'] + '<|eot|>'",
        ),
    ] {
        let mut config = config.resolve().unwrap();
        let template = &mut config.rendering.jinja.template;
        assert!(template.contains(old));
        *template = template.replace(old, new);
        let mut live = encoding(HanashiConfig::Custom {
            config,
        });
        live.encode(vec![user("Hello")]).unwrap();
        decode(&mut live, sample);
        let before = live.state().clone();
        assert_eq!(before.messages.last().unwrap().text().as_deref(), Some("OK"));
        assert!(live.try_append_after(&follow_up(&live), Completion::Length).unwrap().is_none(), "{new}");
        assert_eq!(*live.state(), before);
    }
}

#[test]
fn truncated_turn_rejects_unverified_content_without_mutation() {
    for (config, sample) in [
        (HanashiConfig::Qwen4, "unfinished"),
        (HanashiConfig::Qwen4, "</think>OK"),
        (HanashiConfig::Qwen4, "thought</think>"),
        (HanashiConfig::Qwen4, "thought</think>OK<tool_call>partial"),
        (HanashiConfig::Qwen4, "thought</think>OK<eos>"),
        (HanashiConfig::Qwen4, "thought</think>OK<|im_end|>"),
        (HanashiConfig::Qwen4, "thought</think>OK<|im_end|><|im_start|>assistant\nextra"),
        (HanashiConfig::Qwen36, "thought\n</think>\nOK"),
        (HanashiConfig::Lfm25Thinking, "<think>secret</think>OK"),
        (HanashiConfig::Gemma3, "   "),
        (HanashiConfig::MuseGlimmer, " to=commentary<|message|>OK"),
        (
            HanashiConfig::GptOss,
            "<|channel|>analysis<|message|>secret<|end|><|start|>assistant<|channel|>final<|message|>OK",
        ),
    ] {
        let mut live = encoding(config.clone());
        live.encode(vec![user("Hello")]).unwrap();
        decode(&mut live, sample);
        let before = live.state().clone();
        assert!(
            live.try_append_after(&follow_up(&live), Completion::Length).unwrap().is_none(),
            "{config:?} {sample:?}"
        );
        assert_eq!(*live.state(), before);
    }
}

#[test]
fn client_edits_and_extra_messages_are_never_whitespace_normalized() {
    let mut live = encoding(HanashiConfig::Qwen4);
    live.encode(vec![user("Hello")]).unwrap();
    decode(&mut live, "thought</think>OK\n\n");
    let h = follow_up(&live);
    let before = live.state().clone();
    for edit in 0..5 {
        let mut changed = h.clone();
        match edit {
            0 => changed[0] = user("Changed"),
            1 => changed[1] = ChatMessage::assistant().with_reasoning("thought".into()).with_text("OK ".into()),
            2 => changed[1] = ChatMessage::assistant().with_reasoning("other".into()).with_text("OK".into()),
            3 => changed.push(user("Extra")),
            _ => {
                changed[0].metadata.values.insert("new".into(), serde_json::json!(true).into());
            },
        }
        assert!(live.try_append_after(&changed, Completion::Length).unwrap().is_none());
        assert_eq!(*live.state(), before);
    }
    assert!(live.try_append_after(&h, Completion::Length).unwrap().is_some());
}

#[test]
fn incomplete_utf8_or_failed_suffix_decode_cannot_damage_the_live_session() {
    let mut live = encoding(HanashiConfig::Qwen4);
    live.encode(history()).unwrap();
    decode(&mut live, "OK");
    live.decode(vec![live.tokenize("🦀").unwrap()[0]]).unwrap();
    assert!(live.try_append_after(&follow_up(&live), Completion::Length).unwrap().is_none());

    for (from, to) in [("\n<|im_end|>", "<|im_end|>"), ("\n<|im_end|>", "\n<|im_end|>!")] {
        let mut live = custom_encoding(HanashiConfig::Qwen4, "<eos>", |tok| {
            tok.with_decoder(Some(tokenizers::decoders::sequence::Sequence::new(vec![
                ByteLevel::new(false, false, false).into(),
                tokenizers::normalizers::replace::Replace::new(from, to).unwrap().into(),
            ])));
        });
        live.encode(history()).unwrap();
        decode(&mut live, "OK\n");
        let before = live.state().clone();
        let h = follow_up(&live);
        assert!(live.try_append_after(&h, Completion::Length).unwrap().is_none());
        assert_eq!(*live.state(), before);
        live.reset().unwrap();
        live.encode(h).unwrap();
    }
}

#[test]
fn normalized_tools_preserve_actual_sample_start_for_the_next_truncation() {
    for config in [HanashiConfig::Qwen4, HanashiConfig::Qwen35, HanashiConfig::Qwen38, HanashiConfig::Qwen36] {
        let mut live = encoding(config.clone());
        let mut h = history();
        live.encode(h.clone()).unwrap();
        for _ in 0..2 {
            let options = r#"{"a": 1, "b": 2}"#;
            decode(&mut live, &(tool_call(options) + "  <|im_end|>"));
            add_tool_result(&live, &mut h, options);
            assert!(live.try_append(&h).unwrap().is_some());
        }
        let mut full = encoding(config.clone());
        full.encode(h.clone()).unwrap();
        assert!(live.state().tokens.len() > full.state().tokens.len());
        decode(&mut live, "OK\n\n");
        h = follow_up(&live);
        let before = live.state().clone();
        let result = live.try_append_after(&h, Completion::Length).unwrap();
        assert_eq!(result.is_some(), config != HanashiConfig::Qwen36, "{config:?}");
        assert!(live.state().tokens.starts_with(&before.tokens));
    }
}

#[test]
fn inkling_does_not_replay_prompt_tokens_into_the_next_reply() {
    let mut live = encoding_with_eos(HanashiConfig::Inkling2Mini, "<|content_model_end_sampling|>");
    live.encode(vec![user("Hello")]).unwrap();
    decode(&mut live, "<|content_text|>FIRST<|end_message|><|content_model_end_sampling|>");
    assert!(live.try_append(&follow_up(&live)).unwrap().is_some());
    assert_eq!(live.state().messages.last().unwrap().text(), None);
    decode(&mut live, "<|content_text|>SECOND<|end_message|><|content_model_end_sampling|>");
    assert_eq!(live.state().messages.last().unwrap().text().as_deref(), Some("SECOND"));
}

#[test]
fn a_pending_non_special_marker_invalidates_reuse_even_after_terminal_flush() {
    let mut live = custom_encoding(HanashiConfig::Qwen4, "<eos>", |tok| {
        tok.add_tokens(&[AddedToken::from("<tool_call>", false)]);
    });
    live.encode(history()).unwrap();
    decode(&mut live, "OK<tool_");
    assert!(live.try_append_after(&follow_up(&live), Completion::Length).unwrap().is_none());
    assert!(live.flush().unwrap());
    assert!(live.try_append_after(&follow_up(&live), Completion::Length).unwrap().is_none());
}

#[test]
fn rewritten_render_context_and_injected_assistant_frame_cannot_select_a_cut() {
    for modification in ["date", "extra", "payload", "duplicate close", "prefilled reply"] {
        let mut cfg = HanashiConfig::Qwen4.resolve().unwrap();
        let template = &mut cfg.rendering.jinja.template;
        match modification {
            "date" => template.insert_str(0, "{{ '2026-12-22' if messages|length > 1 else '2026-12-21' }}"),
            "prefilled reply" => template.push_str("{%- if messages|length > 1 -%}injected{%- endif -%}"),
            "duplicate close" => {
                *template = template.replace(
                    "{%- for message in messages -%}",
                    concat!(
                        "{%- for message in messages -%}",
                        "{%- if loop.last and not loop.first -%}",
                        "{{ '<|im_end|>\\n' }}{%- endif -%}"
                    ),
                )
            },
            "extra" => {
                *template = template.replace(
                    "{%- for message in messages -%}",
                    concat!(
                        "{%- for message in messages -%}",
                        "{%- if loop.last and not loop.first -%}",
                        "{{ '<|im_start|>assistant\\ninjected<|im_end|>\\n' }}{%- endif -%}"
                    ),
                )
            },
            _ => {
                *template = template.replace(
                    "render_content(message.content | default([])) | trim -}}",
                    "render_content(message.content | default([])) | trim | replace('answer', 'changed') -}}",
                )
            },
        }
        let config = HanashiConfig::Custom {
            config: cfg,
        };
        let mut live = encoding(config.clone());
        live.encode(vec![user("Hello")]).unwrap();
        decode(&mut live, "thought</think>answer");
        let h = follow_up(&live);
        let rendered = canonical_text(config, h.clone());
        assert!(rendered.contains(match modification {
            "date" => "2026-12-22",
            "extra" | "prefilled reply" => "injected",
            "duplicate close" => "<|im_end|>\n<|im_end|>",
            _ => "changed",
        }));
        let before = live.state().clone();
        assert!(live.try_append_after(&h, Completion::Length).unwrap().is_none(), "{modification}");
        assert_eq!(*live.state(), before);
    }
}

#[test]
fn tool_argument_equivalence_does_not_hide_duplicate_keys_or_repaired_json() {
    for raw in [
        r#"{"options":"files","options":"files"}"#,
        r#"{"options":"files",}"#,
        r#"{"__uzu_unparsed_arguments":"files"}"#,
    ] {
        let mut live = encoding(HanashiConfig::Qwen4);
        let mut h = history();
        live.encode(h.clone()).unwrap();
        decode(&mut live, &(tool_call("files") + "<|im_end|>"));
        add_tool_result(&live, &mut h, "files");
        let ChatContentBlock::ToolCall {
            value,
        } = &mut h[3].content[0]
        else {
            unreachable!()
        };
        value.arguments.json = raw.into();
        let before = live.state().clone();
        assert!(!matches!(live.try_append(&h), Ok(Some(_))));
        assert_eq!(*live.state(), before);
    }
}

#[test]
fn matching_tool_arguments_cannot_hide_a_dropped_thought() {
    let mut config = HanashiConfig::Qwen4.resolve().unwrap();
    let template = &mut config.rendering.jinja.template;
    *template = template.replace("message.reasoning_content | default('') | trim", "''");
    let config = HanashiConfig::Custom {
        config,
    };
    let mut live = encoding(config.clone());
    let mut h = history();
    h[0] = ChatMessage::system().with_reasoning_effort(ReasoningEffort::High);
    live.encode(h.clone()).unwrap();
    decode(&mut live, &("check first</think>".to_string() + &tool_call("files") + "<|im_end|>"));
    add_tool_result(&live, &mut h, "files");
    assert_eq!(h[3].reasoning().as_deref(), Some("check first"));
    assert!(!canonical_text(config, h.clone()).contains("check first"));
    let before = live.state().clone();
    assert!(live.try_append(&h).unwrap().is_none());
    assert_eq!(*live.state(), before);
}

#[test]
fn incomplete_and_implicitly_closed_reasoning_cannot_authorize_a_tool_continuation() {
    let mut live = encoding(HanashiConfig::Qwen4);
    let mut h = history();
    h[0] = ChatMessage::system().with_reasoning_effort(ReasoningEffort::High);
    live.encode(h.clone()).unwrap();
    decode(&mut live, &("reasoning without an end".to_string() + &tool_call("files") + "<|im_end|>"));
    add_tool_result(&live, &mut h, "files");
    let before = live.state().clone();
    assert!(live.try_append(&h).unwrap().is_none());
    assert_eq!(*live.state(), before);
}

#[test]
fn exact_fields_preserve_significant_whitespace_and_literal_tool_markup() {
    let mut live = encoding(HanashiConfig::MuseGlimmer);
    live.encode(vec![user("Hello")]).unwrap();
    decode(&mut live, " to=self<|message|>indent  \n<|eom|><|start|>assistant to=user<|message|>OK");
    let h = follow_up(&live);
    assert_eq!(h[1].reasoning().as_deref(), Some("indent  \n"));
    let mut changed = h.clone();
    changed[1] = ChatMessage::assistant().with_reasoning("indent".into()).with_text("OK".into());
    assert!(live.try_append_after(&changed, Completion::Length).unwrap().is_none());
    assert!(live.try_append_after(&h, Completion::Length).unwrap().is_some());

    let mut live = encoding(HanashiConfig::Qwen4);
    live.encode(history()).unwrap();
    decode(&mut live, "OK\n\n");
    let mut h = follow_up(&live);
    *h.last_mut().unwrap() = user("Explain <tool_response>literal</tool_response> markup");
    live.try_append_after(&h, Completion::Length).unwrap().unwrap();
    decode(&mut live, "new reply");
    assert_eq!(&live.state().messages[..h.len()], h);
    assert_eq!(live.state().messages.last().unwrap().text().as_deref(), Some("new reply"));
}

#[test]
fn calls_must_keep_their_order_and_distinct_result_bindings() {
    let mut live = encoding(HanashiConfig::Qwen4);
    let mut h = history();
    live.encode(h.clone()).unwrap();
    decode(&mut live, &(tool_call("one") + &tool_call("two") + "<|im_end|>"));
    let mut assistant = live.state().messages.last().unwrap().clone();
    for (block, id) in assistant.content.iter_mut().zip(["id1", "id2"]) {
        let ChatContentBlock::ToolCall {
            value,
        } = block
        else {
            unreachable!()
        };
        value.identifier = Some(id.into());
    }
    h.push(assistant);
    for id in ["id1", "id2"] {
        h.push(ChatMessage::tool().with_block(ChatContentBlock::ToolCallResult {
            identifier: Some(id.into()),
            name: Some("inspect".into()),
            value: serde_json::json!(id).into(),
        }));
    }
    let mut changed = h.clone();
    changed[3].content.swap(0, 1);
    assert!(live.try_append(&changed).unwrap().is_none());
    let mut duplicate = h.clone();
    duplicate[5] = duplicate[4].clone();
    assert!(live.try_append(&duplicate).unwrap().is_none());
    assert!(live.try_append(&h).unwrap().is_some());
}

#[test]
fn qwen_parameter_order_can_change_but_original_string_contents_must_survive() {
    let mut live = encoding(HanashiConfig::Qwen4);
    let mut h = history();
    live.encode(h.clone()).unwrap();
    decode(
        &mut live,
        concat!(
            "<tool_call>\n<function=inspect>\n<parameter=z>\n  text  \n</parameter>\n",
            "<parameter=a>\n[1, 2]\n</parameter>\n</function>\n</tool_call>  <|im_end|>"
        ),
    );
    let mut assistant = live.state().messages.last().unwrap().clone();
    let ChatContentBlock::ToolCall {
        value,
    } = &mut assistant.content[0]
    else {
        unreachable!()
    };
    value.arguments.json = r#"{"a":"[1, 2]", "z":"  text  "}"#.into();
    value.identifier = Some("id".into());
    h.push(assistant);
    h.push(ChatMessage::tool().with_block(ChatContentBlock::ToolCallResult {
        identifier: Some("id".into()),
        name: Some("inspect".into()),
        value: serde_json::json!("ok").into(),
    }));
    let mut changed = h.clone();
    let ChatContentBlock::ToolCall {
        value,
    } = &mut changed[3].content[0]
    else {
        unreachable!()
    };
    value.arguments.json = r#"{"a":[1,2],"z":"  text  "}"#.into();
    assert!(live.try_append(&changed).unwrap().is_none());
    let prefix = live.state().tokens.clone();
    live.try_append(&h).unwrap().unwrap();
    assert!(live.state().tokens.starts_with(&prefix));
}

#[test]
fn nested_shared_tool_boundary_requires_a_stop_and_a_real_call_close() {
    for tail in ["<start_function_call>call:inspect{}", "<start_function_call>call:inspect{}<end_function_call>"] {
        let mut live = encoding(HanashiConfig::FunctionGemma);
        let mut h = history();
        h.remove(0);
        h[0] = ChatMessage::developer()
            .with_text("You are a model that can do function calling with the following functions".into())
            .with_block(h[0].content[0].clone());
        live.encode(h.clone()).unwrap();
        live.decode(live.tokenize(tail).unwrap()).unwrap();
        h.push(live.state().messages.last().unwrap().clone());
        h.push(ChatMessage::tool().with_block(ChatContentBlock::ToolCallResult {
            identifier: None,
            name: Some("inspect".into()),
            value: serde_json::json!("done").into(),
        }));
        assert!(live.try_append_after(&h, Completion::Length).unwrap().is_none());
        if !tail.ends_with("<end_function_call>") {
            assert!(live.try_append(&h).unwrap().is_none());
        }
    }
}

#[path = "continuation/completed.rs"]
mod completed;

#[test]
fn text_normalization_cannot_override_a_changed_preamble_or_stop() {
    for (config, sample) in [
        (HanashiConfig::Qwen36, "OK  <|im_end|>"),
        (HanashiConfig::Qwen3Thinking, "why\n</think>\n\nOK  <|im_end|>"),
        (HanashiConfig::GptOss, "<|channel|>final<|message|>OK  <|return|>"),
    ] {
        let mut live = encoding(config);
        live.encode(vec![user("Hello")]).unwrap();
        decode(&mut live, sample);
        assert!(live.try_append(&follow_up(&live)).unwrap().is_none());
    }
}

#[test]
fn completed_turn_can_append_multiple_users_but_length_cannot() {
    for reason in [Completion::Length, Completion::Stop] {
        let mut live = encoding(HanashiConfig::Qwen4);
        live.encode(history()).unwrap();
        decode(
            &mut live,
            if reason == Completion::Stop {
                "OK<|im_end|>"
            } else {
                "OK"
            },
        );
        let mut next = follow_up(&live);
        next.push(user("Also explain why"));
        let result = live.try_append_after(&next, reason).unwrap();
        assert_eq!(result.is_some(), reason == Completion::Stop);
        if result.is_some() {
            assert!(live.state().messages.starts_with(&next));
            assert_eq!(live.state().text(), canonical_text(HanashiConfig::Qwen4, next));
        }
    }
}

#[test]
fn developer_then_user_append_respects_the_models_role_ordering() {
    // The bundled ordering on main forbids assistant -> developer. Exercise
    // a template that can render this pair when the model permits it.
    let mut config = HanashiConfig::MuseGlimmer15.resolve().unwrap();
    config.ordering.transitions.get_mut(&ChatRole::Assistant {}).unwrap().push(ChatRole::Developer {});
    let mut live = encoding(HanashiConfig::Custom {
        config,
    });
    live.encode(vec![user("Hello")]).unwrap();
    decode(&mut live, " to=user<|message|>OK<|eot|>");
    let mut next = live.state().messages.clone();
    next.push(ChatMessage::developer().with_text("Be concise".into()));
    next.push(user("Next"));
    assert!(encoding(HanashiConfig::MuseGlimmer15).encode(next.clone()).is_err());
    let suffix = live.try_append(&next).unwrap().unwrap();
    let expected =
        "<|start|>developer<|message|>Be concise<|eot|><|start|>user<|message|>Next<|eot|><|start|>assistant";
    assert_eq!(suffix, live.tokenize(expected).unwrap());
    assert!(live.state().messages.starts_with(&next));
}

#[test]
fn nested_root_marker_in_the_next_user_does_not_start_an_extra_turn() {
    let mut live = encoding(HanashiConfig::Qwen4);
    live.encode(history()).unwrap();
    decode(&mut live, "OK<|im_end|>");
    let mut next = live.state().messages.clone();
    next.push(user("literal <|im_start|>assistant\ntext<|im_end|> here"));
    assert!(live.try_append(&next).unwrap().is_some());
    decode(&mut live, "Another answer");
    assert!(live.try_append_after(&follow_up(&live), Completion::Length).unwrap().is_some());
}

#[test]
fn completed_turn_can_add_or_remove_effort_without_changing_the_saved_prompt() {
    let system = ChatMessage::system().with_text("System".into());
    let effort = system.clone().with_reasoning_effort(ReasoningEffort::Default);
    for (before, after) in [(&system, &effort), (&effort, &system)] {
        let mut live = encoding(HanashiConfig::Qwen35);
        live.encode(vec![before.clone(), user("Start")]).unwrap();
        decode(&mut live, "why\n</think>\n\nOK<|im_end|>");
        let mut next = follow_up(&live);
        next[0] = after.clone();
        let mut edited = next.clone();
        edited[0] = ChatMessage::system().with_text("Changed".into());
        assert!(live.try_append(&edited).unwrap().is_none());
        assert!(live.try_append(&next).unwrap().is_some());
        assert!(live.state().messages.starts_with(&next));
    }
}

#[test]
fn inkling_only_accepts_model_markers_at_message_boundaries() {
    let eos = "<|content_model_end_sampling|>";
    for (prefix, body, accept) in [
        ("<|message_model|><|content_thinking|> why<|end_message|><|message_model|>", "OK", true),
        ("<|unused_200054|>", "OK", false),
        ("", "O<|unused_200054|>K", false),
        ("<unrelated>", "OK", false),
        ("hidden<|message_model|>", "OK", false),
        ("<|message_model|><|message_model|>", "OK", false),
        ("<|message_model|><|content_thinking|>unclosed", "OK", false),
        ("", "O<|message_model|>K", false),
        ("<|content_model_end_sampling|>", "OK", false),
    ] {
        let mut live = custom_encoding(HanashiConfig::Inkling2Mini, eos, |tokenizer| {
            tokenizer.add_special_tokens(&["<|message_model|>", "<unrelated>"].map(|s| AddedToken::from(s, true)));
        });
        live.encode(vec![user("Hello")]).unwrap();
        decode(&mut live, &format!("{prefix}<|content_text|>{body}<|end_message|>{eos}"));
        let before = live.state().clone();
        assert_eq!(live.try_append(&follow_up(&live)).unwrap().is_some(), accept, "{prefix} {body}");
        if !accept {
            assert_eq!(live.state(), &before);
        }
    }
}

#[test]
fn typed_xml_parameters_can_reorder_but_must_be_unambiguous() {
    let mut config = HanashiConfig::Qwen4.resolve().unwrap();
    let mut parsing = serde_json::to_value(&config.parsing).unwrap();
    parsing["transformation"]["tool_call"][0]["do"][0]["fields"]["arguments"][0]["parse_json_values"] = true.into();
    config.parsing = serde_json::from_value(parsing).unwrap();
    for (arg, accept) in [(r#"[1, 2]"#, true), (r#"{"a": 5}"#, true), (r#"{"a":1,"a":5}"#, false)] {
        let mut live = encoding(HanashiConfig::Custom {
            config: config.clone(),
        });
        let mut next = history();
        live.encode(next.clone()).unwrap();
        decode(
            &mut live,
            &format!(
                "<tool_call>\n<function=inspect>\n<parameter=z>\n{arg}\n</parameter>\n<parameter=a>\ntext\n</parameter>\n</function>\n</tool_call><|im_end|>"
            ),
        );
        let mut call = live.state().messages.last().unwrap().tool_calls().remove(0);
        let value: serde_json::Value = serde_json::from_str(arg).unwrap();
        assert_eq!(serde_json::from_str::<serde_json::Value>(&call.arguments.json).unwrap()["z"], value);
        call.identifier = Some("id".into());
        call.arguments = serde_json::json!({"a":"text","z":value}).into();
        next.push(ChatMessage::assistant().with_tool_call(call));
        next.push(ChatMessage::tool().with_block(ChatContentBlock::ToolCallResult {
            identifier: Some("id".into()),
            name: Some("inspect".into()),
            value: serde_json::json!("ok").into(),
        }));
        assert_eq!(live.try_append(&next).unwrap().is_some(), accept, "{arg}");
    }
}

#[test]
fn only_a_terminal_partial_flush_invalidates_the_turn_and_it_stays_invalid() {
    let make = || {
        custom_encoding(HanashiConfig::Qwen4, "<eos>", |tok| {
            tok.add_tokens(&[AddedToken::from("<tool_call>", false)]);
        })
    };
    for terminal in [false, true] {
        let mut live = make();
        live.encode(history()).unwrap();
        decode(&mut live, "OK<tool_");
        if terminal {
            assert!(live.flush().unwrap());
            assert!(!live.flush().unwrap());
        }
        decode(&mut live, "x<|im_end|>");
        assert_eq!(live.try_append(&follow_up(&live)).unwrap().is_some(), !terminal);
    }
}
