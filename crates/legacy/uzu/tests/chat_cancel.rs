#![cfg(not(target_family = "wasm"))]

use std::time::Duration;

use uzu::{
    engine::{Engine, EngineConfig},
    session::chat::ChatSessionState,
    types::session::chat::{ChatConfig, ChatMessage, ChatReplyConfig},
};

#[test_tag::tag(heavy)]
#[tokio::test]
async fn cancel_and_drain_stops_the_active_turn_and_waits_for_idle() {
    let engine = Engine::new(EngineConfig::default()).await.unwrap();
    let model = engine.model("trymirai/Qwen3.5-0.8B-M".to_string()).await.unwrap().unwrap();
    let download = engine.download(&model).await.unwrap();
    while download.next().await.is_some() {}
    let session = engine.chat(model, ChatConfig::default()).await.unwrap();
    let stream = session
        .reply_with_stream(
            vec![ChatMessage::user().with_text("Write a long essay about the history of Rome.".to_string())],
            ChatReplyConfig::default(),
        )
        .await;
    stream.next().await.unwrap();
    assert_ne!(session.state().await, ChatSessionState::Idle);
    tokio::time::timeout(Duration::from_secs(10), session.cancel_and_drain()).await.unwrap();
    assert_eq!(session.state().await, ChatSessionState::Idle);
}
