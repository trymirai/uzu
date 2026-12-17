//! # Embedding Uzu
//!
//! [`EngineConfig::default`](engine::EngineConfig) enables the Mirai catalog and managed
//! downloads under `~/.cache/mirai` on desktop. [`from_env`](engine::EngineConfig::from_env)
//! also imports provider credentials and `LOCAL_PATH`. Set `base_path` to a directory to
//! move the managed cache, or to `None` to skip managed storage and automatic catalog
//! discovery, including provider listings and scans of `LOCAL_PATH`. The caller can
//! still open a checkpoint with `model_by_path` or register a catalog explicitly.
//!
//! ```no_run
//! # async fn load(checkpoint: String) -> Result<(), Box<dyn std::error::Error>> {
//! use uzu::engine::{Engine, EngineConfig};
//! let config = EngineConfig::default().with_base_path(None).with_measure_energy(false);
//! let engine = Engine::new(config).await?;
//! let model = engine.model_by_path(checkpoint).await?.ok_or("checkpoint directory missing")?;
//! # Ok(())
//! # }
//! ```
//!
//! Creating an engine does not wait for the network. The catalog is requested once, in the
//! background, and whatever needs it waits for it; when the server gives none, the catalog an
//! earlier run saved is used and [`Engine::registry_mode`](engine::Engine::registry_mode)
//! tells why. An engine keeps the catalog it loaded for its whole lifetime; while it has none,
//! because there was neither a server nor a saved copy, it tries again whenever asked.
//!
//! [`Engine::model`](engine::Engine::model) accepts the repository ID of a model, such as
//! `trymirai/Qwen3.5-9B-M`. `resolve_model` accepts the path of a model directory as well.
//! A downloadable model is fetched with [`Engine::download`](engine::Engine::download) into
//! `models/` of the managed cache, see [`storage`]. Sessions keep the files they read in place:
//! deleting a model, or replacing it with the build another engine version wants, waits for them.
//! File logging is an application choice. The CLI and GUI enable it by default and
//! accept `MIRAI_FILE_LOG=0` to disable their default log files.
//!
//! Chat and decision sessions sample energy by default. Setting `measure_energy` to
//! `false` skips the sampler, including macOS IOReport and the iOS sampling worker.
//! Metal context creation also queries the private `gpuCoreCount` and `supportsMXU`
//! selectors. The backend queries `supportsPlacementSparse` when checking sparse
//! buffer support.

#[cfg(feature = "bindings-uniffi")]
uniffi::setup_scaffolding!();

#[cfg(feature = "bindings-pyo3")]
#[pyo3::pyfunction]
fn generate_annotations() -> pyo3::PyResult<()> {
    let annotations = pyo3_stub_gen::StubInfo::from_pyproject_toml("pyproject.toml")
        .map_err(|error| pyo3::exceptions::PyRuntimeError::new_err(error.to_string()))?;
    annotations.generate().map_err(|error| pyo3::exceptions::PyRuntimeError::new_err(error.to_string()))?;
    Ok(())
}

#[cfg(feature = "bindings-pyo3")]
#[pyo3::pymodule]
fn uzu(m: &pyo3::Bound<'_, pyo3::types::PyModule>) -> pyo3::PyResult<()> {
    use pyo3::types::PyModuleMethods;

    let mut builder = tokio::runtime::Builder::new_multi_thread();
    builder.enable_all();
    pyo3_async_runtimes::tokio::init(builder);
    for entry in ::inventory::iter::<::bindings_types::PyClassRegistration>() {
        (entry.register)(m)?;
    }
    m.add_function(pyo3::wrap_pyfunction!(generate_annotations, m)?)?;
    Ok(())
}

#[cfg(feature = "bindings-pyo3")]
pyo3_stub_gen::define_stub_info_gatherer!(pyo3_bindings_annotations);

#[cfg(feature = "bindings-pyo3")]
pyo3_stub_gen::reexport_module_members!("uzu" from "uzu._tool"; "UzuToolFunction", "uzu_tool_function");

#[cfg(feature = "bindings-pyo3")]
inventory::submit! {
    pyo3_stub_gen::type_info::TypeAliasInfo {
        name: "ModelIdentifier",
        module: "uzu",
        r#type: <String as pyo3_stub_gen::PyStubType>::type_output,
        doc: "",
    }
}

#[cfg(target_os = "android")]
mod android;
pub mod engine;
pub mod helpers;
#[cfg(not(target_family = "wasm"))]
pub mod logs;
#[cfg(not(target_family = "wasm"))]
pub mod player;
pub mod registry;
pub mod storage;
pub mod vision;
pub use nagare as session;
pub use shoji::*;
