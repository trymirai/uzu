use std::{path::PathBuf, sync::OnceLock};

pub fn get_test_model_path() -> PathBuf {
    static PATH: OnceLock<PathBuf> = OnceLock::new();
    PATH.get_or_init(resolve_test_model_path).clone()
}

fn resolve_test_model_path() -> PathBuf {
    use uzu::{
        engine::{Engine, EngineConfig},
        storage::DownloadPhase,
    };

    const TEST_MODEL_REPO_ID: &str = "meta-llama/Llama-3.2-1B-Instruct";
    let reference = std::env::var("TEST_MODEL").unwrap_or_else(|_| TEST_MODEL_REPO_ID.to_string());
    // A directory is used as it is: registry access needs a JVM on Android.
    if std::path::Path::new(&reference).is_dir() {
        return PathBuf::from(reference);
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
            let stream = engine.download(&model).await.expect("failed to start model download");
            while stream.next().await.is_some() {}
            let state = engine.download_state(&model).await.expect("model has no download state");
            assert!(
                matches!(state.phase, DownloadPhase::Downloaded {}),
                "model {reference} download did not complete: {:?}",
                state.phase,
            );
        }

        let path = engine.model_path(&model).await.unwrap_or_else(|| panic!("model path unavailable for {reference}"));
        PathBuf::from(path)
    })
}
