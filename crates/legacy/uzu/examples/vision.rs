use std::{error::Error, fs, io, io::Write};

use serde_json::json;
use shoji::types::{
    basic::ReasoningEffort,
    session::chat::{ChatConfig, ChatContentBlock, ChatMessage, ChatReplyConfig},
};
use uzu::engine::{Engine, EngineConfig};

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let sources: Vec<String> = vec![
        "https://assets.trymirai.com/images/artifacts/photo-cat.jpeg".to_string(),
        "https://assets.trymirai.com/images/artifacts/photo-london.jpeg".to_string(),
    ];

    let engine = Engine::new(EngineConfig::default()).await?;
    let model = engine.model("trymirai/Muse-Glimmer-1.5-30B-S".to_string()).await?.ok_or("Model not found")?;
    let downloader = engine.download(&model).await?;
    while let Some(update) = downloader.next().await {
        print!("\r\u{001B}[2KDownload progress: {:.2}%", update.progress() * 100.0);
        io::stdout().flush()?;
    }
    println!();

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
