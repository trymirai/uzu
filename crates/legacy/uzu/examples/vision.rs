use std::{error::Error, fs};

use serde_json::json;
use shoji::types::{
    basic::ReasoningEffort,
    session::chat::{ChatConfig, ChatContentBlock, ChatMessage, ChatReplyConfig},
};
use uzu::engine::{Engine, EngineConfig};

const MODEL_PATH: &str = "/Users/glk/.cache/huggingface/hub/models--trymirai--Muse-Glimmer-1.5-30B-S/snapshots/1017b1b8b68ed7289bb3248fd0b3215f033e8da5";

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let sources: Vec<String> = vec![
        "https://assets.trymirai.com/images/artifacts/photo-cat.jpeg".to_string(),
        "https://assets.trymirai.com/images/artifacts/photo-london.jpeg".to_string(),
    ];

    let engine = Engine::new(EngineConfig::default()).await?;
    let mut model = engine.model_by_path(MODEL_PATH.to_string()).await?.ok_or("Model not found")?;
    model.encoding = Some(json!({"type": "hanashi", "name": "muse-glimmer-1.5"}).into());

    let mut user_message = ChatMessage::user();
    for source in &sources {
        user_message = user_message.with_block(ChatContentBlock::Image {
            bytes: load_image(source).await?,
        });
    }

    let session = engine.chat(model, ChatConfig::default()).await?;
    let messages = vec![
        ChatMessage::system()
            .with_text("You are a helpful assistant".to_string())
            .with_reasoning_effort(ReasoningEffort::Low),
        user_message.with_text("What's on the images?".to_string()),
    ];
    let replies = session
        .reply(
            messages,
            ChatReplyConfig {
                token_limit: Some(256),
                ..Default::default()
            },
        )
        .await?;
    if let Some(reply) = replies.last() {
        println!("Reasoning: {}", reply.message.reasoning().unwrap_or_default());
        println!("Text: {}", reply.message.text().unwrap_or_default());
    }

    Ok(())
}

async fn load_image(source: &str) -> Result<Vec<u8>, Box<dyn Error>> {
    if source.starts_with("http://") || source.starts_with("https://") {
        let response = reqwest::get(source).await?.error_for_status()?;
        Ok(response.bytes().await?.to_vec())
    } else {
        Ok(fs::read(source)?)
    }
}
