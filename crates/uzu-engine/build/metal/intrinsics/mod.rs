use std::{fs, path::Path};

use anyhow::Context;
use tempfile::TempDir;

use crate::metal::toolchain::MetalToolchain;

mod cache_control;
mod nax;

pub(super) const LL_HEADER: &str = "; Auto-generated - do not edit manually\n\n";

pub(super) const AIR_MODULE_FOOTER: &str = r#"
!air.version = !{!0}
!air.language_version = !{!1}
!llvm.module.flags = !{!2, !3, !4, !5, !6, !7}
!0 = !{i32 2, i32 8, i32 0}
!1 = !{!"Metal", i32 4, i32 0, i32 0}
!2 = !{i32 7, !"air.max_device_buffers", i32 31}
!3 = !{i32 7, !"air.max_constant_buffers", i32 31}
!4 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!5 = !{i32 7, !"air.max_textures", i32 128}
!6 = !{i32 7, !"air.max_read_write_textures", i32 8}
!7 = !{i32 7, !"air.max_samplers", i32 16}
"#;

pub fn build(
    toolchain: &MetalToolchain,
    common_dir: &Path,
    output: &Path,
) -> anyhow::Result<()> {
    let tmp = TempDir::new().context("cannot create temp dir for intrinsic modules")?;
    let nax = tmp.path().join("nax.ll");
    let cache_control = tmp.path().join("cache_control.ll");
    fs::write(&nax, nax::generate_ll(toolchain, common_dir)?)?;
    fs::write(&cache_control, cache_control::generate_ll(toolchain, common_dir)?)?;
    toolchain.archive_ir(&[nax, cache_control], output)
}
