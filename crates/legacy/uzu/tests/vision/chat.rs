#![cfg(not(target_family = "wasm"))]

use uzu::{
    engine::{Engine, EngineConfig},
    types::{
        basic::{ReasoningEffort, SamplingMethod},
        session::chat::{ChatConfig, ChatContentBlock, ChatMessage, ChatReplyConfig},
    },
};

const QWEN: &str = "trymirai/Qwen3.5-9B-M";
const GLIMMER: &str = "trymirai/Muse-Glimmer-1.5-30B-S";
const INKLING: &str = "trymirai/Inkling-2-Mini-M";

fn contains_word(
    text: &str,
    word: &str,
) -> bool {
    text.split(|character: char| !character.is_alphanumeric()).any(|candidate| candidate.eq_ignore_ascii_case(word))
}

async fn fetch_image(url: &str) -> Vec<u8> {
    let response = reqwest::get(url).await.unwrap().error_for_status().unwrap();
    response.bytes().await.unwrap().to_vec()
}

async fn describe_image(
    repo_id: &str,
    reasoning_effort: ReasoningEffort,
    url: &str,
) -> String {
    let engine = Engine::new(EngineConfig::default()).await.unwrap();
    let model = engine.model(repo_id.to_owned()).await.unwrap().expect("Model not found");
    println!("Loading {repo_id}...");
    let download = engine.download(&model).await.unwrap();
    while download.next().await.is_some() {}

    let session = engine.chat(model, ChatConfig::default()).await.unwrap();
    let messages = vec![
        ChatMessage::system()
            .with_text("You are a helpful assistant".to_string())
            .with_reasoning_effort(reasoning_effort),
        ChatMessage::user()
            .with_block(ChatContentBlock::Image {
                bytes: fetch_image(url).await,
            })
            .with_text("What's on the image?".to_string()),
    ];
    let config = ChatReplyConfig::default().with_token_limit(Some(256)).with_sampling_method(SamplingMethod::Greedy {});
    let replies = session.reply(messages, config).await.unwrap();
    replies.last().unwrap().message.text().unwrap_or_default()
}

#[test_tag::tag(heavy)]
#[tokio::test]
async fn test_engine_chat_vision_qwen_cat() {
    let text =
        describe_image(QWEN, ReasoningEffort::Disabled, "https://assets.trymirai.com/images/artifacts/photo-cat.jpeg")
            .await;
    assert!(contains_word(&text, "cat") || contains_word(&text, "cats"), "the image should be a cat: {text}");
}

#[test_tag::tag(heavy)]
#[tokio::test]
async fn test_engine_chat_vision_qwen_london() {
    let text = describe_image(
        QWEN,
        ReasoningEffort::Disabled,
        "https://assets.trymirai.com/images/artifacts/photo-london.jpeg",
    )
    .await;
    assert!(contains_word(&text, "London"), "the image should be London: {text}");
}

#[test_tag::tag(heavy)]
#[tokio::test]
#[ignore]
async fn test_engine_chat_vision_glimmer_london() {
    // Glimmer cannot disable reasoning
    let text =
        describe_image(GLIMMER, ReasoningEffort::Low, "https://assets.trymirai.com/images/artifacts/photo-london.jpeg")
            .await;
    assert!(contains_word(&text, "London"), "the image should be London: {text}");
}

#[test_tag::tag(heavy)]
#[tokio::test]
#[ignore]
async fn test_engine_chat_vision_inkling_london() {
    let text = describe_image(
        INKLING,
        ReasoningEffort::Disabled,
        "https://assets.trymirai.com/images/artifacts/photo-london.jpeg",
    )
    .await;
    assert!(contains_word(&text, "London"), "the image should be London: {text}");
}
