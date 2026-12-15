use tokio::sync::OnceCell;
use uzu::engine::{
    Engine, EngineConfig,
    config::{KEY_HF_TOKEN, KEY_LOCAL_PATH, KEY_MIRAI_API_KEY},
};

use crate::{
    error::{AppError, AppResult},
    logger::{self, with_engine_log},
};

static ENGINE: OnceCell<Engine> = OnceCell::const_new();

pub async fn engine() -> AppResult<Engine> {
    ENGINE
        .get_or_try_init(|| async {
            let config = EngineConfig {
                local_path: std::env::var(KEY_LOCAL_PATH).ok(),
                huggingface_api_key: std::env::var(KEY_HF_TOKEN).ok(),
                mirai_api_key: std::env::var(KEY_MIRAI_API_KEY).ok(),
                ..EngineConfig::default()
            };
            with_engine_log(Engine::new(config)).await.map_err(|e| {
                let error = AppError::msg(format!("engine init failed: {e}"));
                logger::error("engine:init:error", Some(serde_json::json!({ "error": error })));
                error
            })
        })
        .await
        .cloned()
}
