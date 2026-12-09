use std::sync::Arc;

use hanashi::{
    Encoding as _,
    chat::hanashi::{HanashiEncodingImpl, config::HanashiConfig},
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
    encoding_with_custom_tokenizer(config, eos, |_| {})
}

fn encoding_with_custom_tokenizer(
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
    tokenizer.add_special_tokens(&markers.into_iter().map(|value| AddedToken::from(value, true)).collect::<Vec<_>>());
    config.tokens.bos_token_id = tokenizer.token_to_id("<bos>");
    config.tokens.eos_token_id = tokenizer.token_to_id(eos);
    customize(&mut tokenizer);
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
fn truncated_plain_text_keeps_sampled_prefix_across_turns() {
    for config in [HanashiConfig::Qwen4, HanashiConfig::Qwen38, HanashiConfig::Gemma3] {
        for tail in ["OK", "OK\n", "OK\n\n", "OK   ", "inspect", "Проверка 🦀\n\n"] {
            let mut live = encoding(config.clone());
            let mut history = vec![ChatMessage::user().with_text("Say hello.".to_string())];
            if !matches!(config, HanashiConfig::Gemma3) {
                history.insert(0, ChatMessage::system().with_reasoning_effort(ReasoningEffort::Disabled));
            }
            live.encode(history.clone()).unwrap();
            for _ in 0..3 {
                decode(&mut live, tail);
                live.flush().unwrap();
                let sampled = live.state().tokens.clone();
                let sampled_text = live.state().text();
                history.push(live.state().messages.last().unwrap().clone());
                history.push(ChatMessage::user().with_text("Continue.".to_string()));
                let suffix = live.try_append(&history).unwrap().expect("plain-text truncation must retain its prefix");
                assert!(!suffix.is_empty());
                assert_eq!(&live.state().tokens[..sampled.len()], sampled);
                assert!(live.state().text().starts_with(&sampled_text));
                let close = if matches!(config, HanashiConfig::Gemma3) {
                    "<end_of_turn>"
                } else {
                    "<|im_end|>"
                };
                assert_eq!(suffix[0], live.tokenize(close).unwrap()[0]);
                assert_eq!(&live.state().messages[..history.len()], history);
                assert_eq!(live.state().messages.len(), history.len() + 1);
                assert!(matches!(live.state().messages.last().unwrap().role, ChatRole::Assistant {}));
            }
        }
    }
}

#[test]
fn truncated_text_does_not_reuse_edited_history_or_render_context() {
    let mut live = encoding(HanashiConfig::Qwen4);
    let mut history = history();
    live.encode(history.clone()).unwrap();
    decode(&mut live, "inspect\n\n");
    live.flush().unwrap();
    history.push(live.state().messages.last().unwrap().clone());
    history.push(ChatMessage::user().with_text("Continue.".to_string()));
    let before = live.state().clone();
    for index in [0, 2, 3] {
        let mut edited = history.clone();
        if index == 0 {
            edited[0] = ChatMessage::system().with_reasoning_effort(ReasoningEffort::High);
        } else if index == 2 {
            edited[2] = ChatMessage::user().with_text("Different question.".to_string());
        } else {
            edited[3] = ChatMessage::assistant().with_text("Different answer.".to_string());
        }
        assert!(live.try_append(&edited).unwrap().is_none());
        assert_eq!(*live.state(), before);
    }
    for replacement in ["inspect\n\n extra", "inspect\n\n<|im_end|>extra"] {
        let mut edited = history.clone();
        edited[3] = ChatMessage::assistant().with_text(replacement.to_string());
        assert!(live.try_append(&edited).unwrap().is_none(), "edited reply: {replacement:?}");
        assert_eq!(*live.state(), before);
    }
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
    assert!(live.try_append(&edited).unwrap().is_none());
    assert_eq!(*live.state(), before);
    assert!(live.try_append(&history).unwrap().is_some());
}

#[test]
fn unfinished_reasoning_tools_and_utf8_remain_rejected() {
    for tail in [
        "Visible text.<think>unfinished reasoning".to_string(),
        "Visible text.<think>".to_string(),
        "Visible text.<think>   ".to_string(),
        "<tool_call>\n<function=inspect>\n<parameter=options>unfinished".to_string(),
        tool_call(r#"{"a":1}"#),
        "<tool_call>broken</tool_call>".to_string(),
    ] {
        let mut live = encoding(HanashiConfig::Qwen4);
        let mut history = history();
        live.encode(history.clone()).unwrap();
        decode(&mut live, &tail);
        live.flush().unwrap();
        history.push(live.state().messages.last().unwrap().clone());
        history.push(ChatMessage::user().with_text("Continue.".to_string()));
        let before = live.state().clone();
        assert!(live.try_append(&history).unwrap().is_none(), "unsafe tail: {tail:?}");
        assert_eq!(*live.state(), before);
    }

    let mut live = encoding(HanashiConfig::Qwen4);
    let mut history = history();
    live.encode(history.clone()).unwrap();
    decode(&mut live, "OK");
    let utf8 = live.tokenize("🦀").unwrap();
    assert!(utf8.len() > 1);
    live.decode(utf8[..utf8.len() - 1].to_vec()).unwrap();
    live.flush().unwrap();
    assert!(live.state().tokens.last().unwrap().value.is_empty());
    history.push(live.state().messages.last().unwrap().clone());
    history.push(ChatMessage::user().with_text("Continue.".to_string()));
    let before = live.state().clone();
    assert!(live.try_append(&history).unwrap().is_none());
    assert_eq!(*live.state(), before);
}

#[test]
fn truncated_followup_with_literal_tool_response() {
    let mut live = encoding(HanashiConfig::Qwen4);
    let mut history = vec![
        ChatMessage::system().with_reasoning_effort(ReasoningEffort::Disabled),
        ChatMessage::user().with_text("Say hello.".into()),
    ];
    live.encode(history.clone()).unwrap();
    decode(&mut live, "OK");
    live.flush().unwrap();
    history.push(live.state().messages.last().unwrap().clone());
    history.push(ChatMessage::user().with_text("<tool_response>\nSunny.\n</tool_response>".into()));
    let before = live.state().clone();
    if live.try_append(&history).unwrap().is_none() {
        assert_eq!(*live.state(), before);
        live.reset().unwrap();
        live.encode(history.clone()).unwrap();
    }
    assert_eq!(&live.state().messages[..history.len()], history);
    decode(&mut live, "Sunny.<|im_end|>");
    assert_eq!(live.state().messages.last().unwrap().text().as_deref(), Some("Sunny."));
}

#[test]
fn truncated_reply_rejects_context_dependent_history_rewrite() {
    for config in [HanashiConfig::Lfm25Thinking, HanashiConfig::Lfm25Instruct] {
        let mut live = encoding(config.clone());
        let mut history = vec![
            ChatMessage::user().with_text("Start".into()),
            ChatMessage::assistant().with_text("STALE-MARKER</think>visible".into()),
            ChatMessage::user().with_text("Continue".into()),
        ];
        live.encode(history.clone()).unwrap();
        assert!(live.state().text().contains("STALE-MARKER"));
        decode(&mut live, "OK");
        live.flush().unwrap();
        history.push(live.state().messages.last().unwrap().clone());
        history.push(ChatMessage::user().with_text("Next".into()));
        assert!(!canonical_text(config, history.clone()).contains("STALE-MARKER"));
        let before = live.state().clone();
        assert!(live.try_append(&history).unwrap().is_none());
        assert_eq!(*live.state(), before);
    }
}

#[test]
fn unverified_completed_prefix_cannot_enable_truncated_reuse() {
    let mut live = encoding(HanashiConfig::Lfm25Instruct);
    let mut history = vec![
        ChatMessage::user().with_text("Start".into()),
        ChatMessage::assistant().with_text("STALE-MARKER</think>visible".into()),
        ChatMessage::user().with_text("Continue".into()),
    ];
    live.encode(history.clone()).unwrap();
    decode(&mut live, "OK<|im_end|>");
    history.push(live.state().messages.last().unwrap().clone());
    history.push(ChatMessage::user().with_text("Next".into()));
    live.try_append(&history).unwrap().expect("existing completed path");
    assert!(live.state().text().contains("STALE-MARKER"));
    decode(&mut live, "OK");
    live.flush().unwrap();
    history.push(live.state().messages.last().unwrap().clone());
    history.push(ChatMessage::user().with_text("Again".into()));
    let before = live.state().clone();
    assert!(live.try_append(&history).unwrap().is_none());
    assert_eq!(*live.state(), before);
}

#[test]
fn truncated_reply_rejects_template_rewriting_sampled_text() {
    let mut config = HanashiConfig::Qwen4.resolve().unwrap();
    let original = "render_content(message.content | default([])) | trim";
    assert!(config.rendering.jinja.template.contains(original));
    config.rendering.jinja.template = config.rendering.jinja.template.replace(original, &format!("{original} | upper"));
    let mut live = encoding(HanashiConfig::Custom {
        config,
    });
    let mut history = vec![
        ChatMessage::system().with_reasoning_effort(ReasoningEffort::Disabled),
        ChatMessage::user().with_text("Say hello.".into()),
    ];
    live.encode(history.clone()).unwrap();
    decode(&mut live, "ok");
    live.flush().unwrap();
    history.push(live.state().messages.last().unwrap().clone());
    history.push(ChatMessage::user().with_text("Continue.".into()));
    let before = live.state().clone();
    assert!(live.try_append(&history).unwrap().is_none());
    assert_eq!(*live.state(), before);
}

#[test]
fn truncated_suffix_decode_error_falls_back_without_mutation() {
    let mut live = encoding_with_custom_tokenizer(HanashiConfig::Qwen4, "<eos>", |tokenizer| {
        tokenizer.with_decoder(Some(tokenizers::decoders::sequence::Sequence::new(vec![
            ByteLevel::new(false, false, false).into(),
            tokenizers::normalizers::replace::Replace::new("\n<|im_end|>", "<|im_end|>").unwrap().into(),
        ])));
    });
    let mut history = vec![
        ChatMessage::system().with_reasoning_effort(ReasoningEffort::Disabled),
        ChatMessage::user().with_text("Say hello.".into()),
    ];
    live.encode(history.clone()).unwrap();
    decode(&mut live, "OK\n");
    live.flush().unwrap();
    history.push(live.state().messages.last().unwrap().clone());
    history.push(ChatMessage::user().with_text("Continue.".into()));
    let before = live.state().clone();
    assert!(live.try_append(&history).unwrap().is_none());
    assert_eq!(*live.state(), before);
    live.reset().unwrap();
    live.encode(history.clone()).unwrap();
    decode(&mut live, "Done.<|im_end|>");
    assert_eq!(&live.state().messages[..history.len()], history);
    assert_eq!(live.state().messages.last().unwrap().text().as_deref(), Some("Done."));
}

#[test]
fn normalized_prompt_does_not_establish_a_truncated_prefix_snapshot() {
    let mut live = encoding_with_custom_tokenizer(HanashiConfig::Qwen38, "<eos>", |tokenizer| {
        tokenizer.with_normalizer(Some(tokenizers::normalizers::strip::Strip::new(false, true)));
    });
    let mut history = vec![
        ChatMessage::system().with_reasoning_effort(ReasoningEffort::Disabled),
        ChatMessage::user().with_text("Say hello.".into()),
    ];
    live.encode(history.clone()).unwrap();
    assert_ne!(live.state().text(), canonical_text(HanashiConfig::Qwen38, history.clone()));
    decode(&mut live, "OK");
    live.flush().unwrap();
    history.push(live.state().messages.last().unwrap().clone());
    history.push(ChatMessage::user().with_text("Continue.".into()));
    let before = live.state().clone();
    assert!(live.try_append(&history).unwrap().is_none());
    assert_eq!(*live.state(), before);
}
