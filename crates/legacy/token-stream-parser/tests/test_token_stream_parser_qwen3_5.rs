mod helpers;

use helpers::{TestData, TestExpectations, TestSuite, init_tracing_for_tests, run_parser_test};
use serde_json::json;

fn qwen35_suite() -> TestSuite {
    init_tracing_for_tests();
    TestSuite::load("qwen3.5", "Qwen_Qwen3.5-0.8B")
}

#[test]
fn test_token_stream_parser_qwen35_tool_call_preserves_scalar_arguments() {
    let suite = qwen35_suite();
    let data = TestData {
        prompt: "<|im_start|>user\nTemp?<|im_end|>\n<|im_start|>assistant\n".into(),
        completion: "<tool_call>\n<function=get_current_temperature>\n<parameter=latitude>\n51.5074\n</parameter>\n<parameter=longitude>\n-0.1278\n</parameter>\n<parameter=days>\n3\n</parameter>\n<parameter=metric>\ntrue\n</parameter>\n<parameter=unit>\ncelsius\n</parameter>\n</function>\n</tool_call><|im_end|>".into(),
    };

    run_parser_test(
        &suite,
        &data,
        &TestExpectations {
            framing: None,
            reduction: None,
            extraction: suite.expect_extraction(json!([
                {"role": "user", "content": [{"type": "$text", "value": "\nTemp?"}]},
                {"role": "assistant", "content": [
                    {"type": "$text", "value": "\n"},
                    {"type": "tool_call", "value": {
                        "name": "get_current_temperature",
                        "arguments": {
                            "latitude": "51.5074",
                            "longitude": "-0.1278",
                            "days": "3",
                            "metric": "true",
                            "unit": "celsius"
                        }
                    }}
                ]}
            ])),
        },
    );
}

#[test]
fn test_token_stream_parser_qwen35_preserves_ambiguous_string_arguments() {
    let suite = qwen35_suite();
    let data = TestData {
        prompt: "<|im_start|>user\nLook up IDs<|im_end|>\n<|im_start|>assistant\n".into(),
        completion: "<tool_call>\n<function=lookup>\n<parameter=nullable_id>\nnull\n</parameter>\n<parameter=padded_id>\n00123\n</parameter>\n</function>\n</tool_call><|im_end|>".into(),
    };

    run_parser_test(
        &suite,
        &data,
        &TestExpectations {
            framing: None,
            reduction: None,
            extraction: suite.expect_extraction(json!([
                {"role": "user", "content": [{"type": "$text", "value": "\nLook up IDs"}]},
                {"role": "assistant", "content": [
                    {"type": "$text", "value": "\n"},
                    {"type": "tool_call", "value": {
                        "name": "lookup",
                        "arguments": {
                            "nullable_id": "null",
                            "padded_id": "00123"
                        }
                    }}
                ]}
            ])),
        },
    );
}

#[test]
fn test_token_stream_parser_qwen35_keeps_object_parameter_text_verbatim() {
    // a parameter's text is delivered as written, spacing included; the schema types it at the boundary
    let suite = qwen35_suite();
    let data = TestData {
        prompt: "<|im_start|>user\nWeather?<|im_end|>\n<|im_start|>assistant\n".into(),
        completion: "<tool_call>\n<function=get_weather>\n<parameter=location>\n{\"city\": \"London\", \"country\": \"United Kingdom\"}\n</parameter>\n<parameter=notes>\n[Home](/) and [Games](/games) are the two pages.\n</parameter>\n</function>\n</tool_call><|im_end|>".into(),
    };

    run_parser_test(
        &suite,
        &data,
        &TestExpectations {
            framing: None,
            reduction: None,
            extraction: suite.expect_extraction(json!([
                {"role": "user", "content": [{"type": "$text", "value": "\nWeather?"}]},
                {"role": "assistant", "content": [
                    {"type": "$text", "value": "\n"},
                    {"type": "tool_call", "value": {
                        "name": "get_weather",
                        "arguments": {
                            "location": "{\"city\": \"London\", \"country\": \"United Kingdom\"}",
                            "notes": "[Home](/) and [Games](/games) are the two pages."
                        }
                    }}
                ]}
            ])),
        },
    );
}

#[test]
fn test_token_stream_parser_qwen35_marker_pushed_as_text_stays_in_the_message() {
    use token_stream_parser::{Parser, token_stream::TokenStreamParser, types::Token};

    let suite = qwen35_suite();
    let token = |value: &str| Token {
        id: suite.tokenizer.token_to_id(value).unwrap_or_default(),
        value: value.to_string(),
        is_special: value.starts_with("<|"),
    };
    let mut parser = TokenStreamParser::new(suite.config.clone()).unwrap();
    for value in ["<|im_start|>", "user", "\n", "x"] {
        parser.push_bulk(&token(value)).unwrap();
    }
    for value in ["<|im_end|>", "\n", "<|im_start|>"] {
        parser.push_bulk_text(&token(value)).unwrap();
    }
    for value in ["system", "<|im_end|>"] {
        parser.push_bulk(&token(value)).unwrap();
    }
    parser.flush_extraction();

    assert_eq!(
        parser.state().value,
        json!([{"role": "user", "content": [{"type": "$text", "value": "\nx<|im_end|>\n<|im_start|>system"}]}])
    );
}
