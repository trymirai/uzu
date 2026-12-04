#![cfg(any(all(feature = "metal", target_os = "macos"), feature = "vulkan", feature = "webgpu"))]

use std::{
    env, fs,
    path::{Path, PathBuf},
    sync::{Arc, OnceLock},
};

use anyhow::Context;
use walkdir::WalkDir;

use crate::common::envs;

static WORKSPACE_DIR: OnceLock<PathBuf> = OnceLock::new();
static BUILD_SYSTEM_HASH: OnceLock<blake3::Hash> = OnceLock::new();

pub fn workspace_dir() -> anyhow::Result<&'static Path> {
    if let Some(dir) = WORKSPACE_DIR.get() {
        return Ok(dir);
    }
    let crate_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").context("missing CARGO_MANIFEST_DIR")?);
    let workspace_dir = crate_dir
        .parent()
        .and_then(Path::parent)
        .context("cannot find workspace root from CARGO_MANIFEST_DIR")?
        .to_path_buf();
    Ok(WORKSPACE_DIR.get_or_init(|| workspace_dir))
}

fn normalized_relative(
    base: &Path,
    path: &Path,
) -> String {
    let relative = path.strip_prefix(base).unwrap_or(path);
    relative.to_string_lossy().replace('\\', "/")
}

pub fn relativize_path(path: &Path) -> anyhow::Result<String> {
    let base = workspace_dir()?;
    let relative = path.strip_prefix(base).unwrap_or(path);
    Ok(relative.to_str().context("dependency path is not UTF-8")?.replace('\\', "/"))
}

pub fn resolve_path(stored: &str) -> anyhow::Result<PathBuf> {
    Ok(workspace_dir()?.join(stored))
}

// Holds an advisory file lock on the keyed cache directory when `BUILD_CACHE_DIR` is enabled.
pub fn shader_output_directory(
    out_dir: &Path,
    target_name: &str,
    key: &[u8; blake3::OUT_LEN],
) -> anyhow::Result<(PathBuf, Option<Arc<fs::File>>)> {
    println!("cargo::rerun-if-env-changed=BUILD_CACHE_DIR");
    if !envs::build_clean()
        && let Some(cache_root) = env::var_os("BUILD_CACHE_DIR").filter(|value| !value.is_empty()).map(PathBuf::from)
    {
        let target_root = cache_root.join(target_name);
        fs::create_dir_all(&target_root).with_context(|| format!("cannot create {}", target_root.display()))?;
        let hex = &blake3::Hash::from(*key).to_hex()[..16];
        let lock_path = target_root.join(format!("{hex}.lock"));
        let lock_file =
            fs::File::create(&lock_path).with_context(|| format!("cannot create {}", lock_path.display()))?;
        lock_file.lock().with_context(|| format!("cannot lock {}", lock_path.display()))?;
        let dir = target_root.join(hex);
        fs::create_dir_all(&dir).with_context(|| format!("cannot create {}", dir.display()))?;
        return Ok((dir, Some(Arc::new(lock_file))));
    }
    let dir = out_dir.join(target_name);
    fs::create_dir_all(&dir).with_context(|| format!("cannot create {}", dir.display()))?;
    Ok((dir, None))
}

fn hash_directory(
    hasher: &mut blake3::Hasher,
    base: &Path,
    directory: &Path,
) -> anyhow::Result<()> {
    let mut files: Vec<PathBuf> = WalkDir::new(directory)
        .into_iter()
        .collect::<Result<Vec<_>, _>>()
        .with_context(|| format!("cannot walk {}", directory.display()))?
        .into_iter()
        .filter(|entry| entry.file_type().is_file())
        .map(|entry| entry.into_path())
        .collect();
    files.sort();

    for file in files {
        hash_file(hasher, base, &file)?;
    }

    Ok(())
}

fn hash_file(
    hasher: &mut blake3::Hasher,
    base: &Path,
    file: &Path,
) -> anyhow::Result<()> {
    hasher.update(normalized_relative(base, file).as_bytes());
    hasher.update(b"\0");
    hasher.update(&fs::read(file).with_context(|| format!("cannot read {}", file.display()))?);
    hasher.update(b"\0");

    Ok(())
}

pub fn build_system_hash() -> anyhow::Result<&'static blake3::Hash> {
    if let Some(bsh) = BUILD_SYSTEM_HASH.get() {
        Ok(bsh)
    } else {
        let crate_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").context("missing CARGO_MANIFEST_DIR")?);
        let workspace_dir = workspace_dir()?;

        let mut hasher = blake3::Hasher::new();
        hash_file(&mut hasher, workspace_dir, &workspace_dir.join("Cargo.toml")).context("cannot hash Cargo.toml")?;
        hash_file(&mut hasher, workspace_dir, &workspace_dir.join("Cargo.lock")).context("cannot hash Cargo.lock")?;
        hash_file(&mut hasher, workspace_dir, &crate_dir.join("Cargo.toml")).context("cannot hash Cargo.toml")?;
        hash_directory(&mut hasher, workspace_dir, &crate_dir.join("build")).context("cannot hash build/")?;

        Ok(BUILD_SYSTEM_HASH.get_or_init(|| hasher.finalize()))
    }
}
