use std::{future::Future, sync::OnceLock};

use tokio::runtime::{Builder, Runtime};

fn shared_runtime() -> &'static Runtime {
    static RUNTIME: OnceLock<Runtime> = OnceLock::new();
    RUNTIME.get_or_init(|| {
        Builder::new_multi_thread()
            .enable_all()
            .thread_name("uzu-app-ffi")
            .build()
            .expect("failed to start uzu-app-ffi tokio runtime")
    })
}

pub async fn spawn_on_runtime<F, T>(future: F) -> T
where
    F: Future<Output = T> + Send + 'static,
    T: Send + 'static,
{
    shared_runtime().spawn(future).await.expect("uzu-app-ffi runtime task panicked")
}
