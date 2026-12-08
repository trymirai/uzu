#![cfg_attr(test, feature(custom_test_frameworks))]
#![cfg_attr(test, test_runner(crate::tests::harness::uzu_harness))]

mod config;
mod data_type;
mod encodable_block;
mod safetensors;
mod speculators;
mod trie;
mod utils;

pub mod backends;

pub mod engine;

pub mod models;
pub mod nn;

pub use utils::version::{TOOLCHAIN_VERSION, VERSION};

#[cfg(test)]
#[path = "../unit/common/mod.rs"]
pub mod tests;
