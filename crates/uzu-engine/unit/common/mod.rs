#[cfg(not(backend = "cpu"))]
compile_error!("uzu tests require cpu backend");

pub mod assert;
pub(crate) mod attention;
pub mod cold_pool;
pub mod formal;
pub mod harness;
pub mod helpers;
pub mod matmul;
pub mod measurement;
pub mod metrics;
pub mod moe;
#[cfg(not(target_arch = "wasm32"))]
pub mod path;
pub mod perf;
pub mod proptest;
pub mod util;

#[path = "../bench_cold_pool_test.rs"]
mod bench_cold_pool_test;
#[cfg(not(target_arch = "wasm32"))]
#[path = "../session/model_loading_bench.rs"]
mod model_loading_bench;
