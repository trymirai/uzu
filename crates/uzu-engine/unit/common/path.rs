use std::{path::PathBuf, sync::OnceLock};

use uzu::types::model::Checkpoint;

pub fn get_test_model_path() -> PathBuf {
    // Kept for the whole test run, so that nothing replaces the model while tests read it.
    static CHECKPOINT: OnceLock<Checkpoint> = OnceLock::new();
    CHECKPOINT.get_or_init(resolve_test_model).path().to_path_buf()
}

fn resolve_test_model() -> Checkpoint {
    use uzu::engine::{Engine, EngineConfig};

    const TEST_MODEL_REPO_ID: &str = "meta-llama/Llama-3.2-1B-Instruct";
    let reference = std::env::var("TEST_MODEL").unwrap_or_else(|_| TEST_MODEL_REPO_ID.to_string());
    // A directory is used as it is: registry access needs a JVM on Android.
    if std::path::Path::new(&reference).is_dir() {
        return Checkpoint::unmanaged(reference);
    }
    let runtime = tokio::runtime::Runtime::new().expect("failed to create tokio runtime");
    runtime.block_on(async {
        let config = EngineConfig::default().with_allow_ollama_usage(false).with_allow_lmstudio_usage(false);
        let engine = Engine::new(config).await.expect("failed to create engine");
        let model = engine
            .resolve_model(reference.clone())
            .await
            .unwrap_or_else(|error| panic!("failed to resolve {reference}: {error}"))
            .unwrap_or_else(|| panic!("model {reference} not found"));

        if model.is_downloadable() {
            let downloader = engine.downloader(&model).expect("model cannot be downloaded");
            downloader.download().await.unwrap_or_else(|error| panic!("failed to download {reference}: {error}"));
        }

        engine
            .checkpoint(&model)
            .await
            .unwrap_or_else(|error| panic!("model files unavailable for {reference}: {error}"))
    })
}
