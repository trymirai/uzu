use std::{
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, anyhow, bail};
use uniffi::{GenerateOptions, TargetLanguage};
use walkdir::WalkDir;

use crate::{
    configs::{Paths, PlatformsConfig},
    languages::{LanguageBackend, LanguageBackendTarget, kotlin_extensions::generate_kotlin_extensions},
    types::{Command, Configuration, Language},
};

const TESTS_CLASS: &str = "com.trymirai.uzu.EngineTest";
const EXAMPLES_CLASS: &str = "com.trymirai.uzu.examples.ExamplesTest";

pub struct KotlinLanguageBackend {
    config: PlatformsConfig,
}

impl KotlinLanguageBackend {
    pub fn new(config: PlatformsConfig) -> Self {
        Self {
            config,
        }
    }
}

fn jna_library(
    target: &str,
    library: &str,
) -> Result<(&'static str, String)> {
    match target {
        "aarch64-linux-android" => Ok(("arm64-v8a", format!("lib{library}.so"))),
        "aarch64-apple-darwin" => Ok(("darwin-aarch64", format!("lib{library}.dylib"))),
        "x86_64-unknown-linux-gnu" => Ok(("linux-x86-64", format!("lib{library}.so"))),
        "x86_64-pc-windows-msvc" => Ok(("win32-x86-64", format!("{library}.dll"))),
        _ => Err(anyhow!("No JNA platform for target {target}")),
    }
}

pub fn kotlin_sources(generated_sources_path: &Path) -> Result<Vec<PathBuf>> {
    let mut sources = Vec::new();
    for entry in WalkDir::new(generated_sources_path) {
        let path = entry?.into_path();
        if path.extension().and_then(|extension| extension.to_str()) == Some("kt") {
            sources.push(path);
        }
    }
    Ok(sources)
}

fn is_android(target: &str) -> bool {
    target.ends_with("-android")
}

fn check_static_runtime(target: &str) -> Result<()> {
    if !target.contains("windows") {
        return Ok(());
    }
    for name in ["RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS"] {
        if let Ok(flags) = std::env::var(name)
            && !flags.is_empty()
            && !flags.contains("+crt-static")
        {
            bail!("{name} is set without -C target-feature=+crt-static, which the Windows library needs");
        }
    }
    Ok(())
}

impl LanguageBackend for KotlinLanguageBackend {
    fn config(&self) -> PlatformsConfig {
        self.config.clone()
    }

    fn language(&self) -> Language {
        Language::Kotlin
    }

    fn build_targets(
        &self,
        configuration: Configuration,
        targets: Vec<LanguageBackendTarget>,
    ) -> Result<()> {
        let [target] = targets.as_slice() else {
            bail!(
                "Kotlin builds one target at a time: the bindings are generated from that target's library, and the exported API differs between platforms"
            );
        };
        let paths = Paths::new()?;
        // Only the library the bindings are generated from may stay, for either platform.
        for path in [paths.kotlin_natives_path(), paths.kotlin_jni_libs_path()] {
            if path.exists() {
                fs::remove_dir_all(&path)?;
            }
        }
        let envs = self.config.required_envs_for_target(target.name.clone())?;
        let (platform, file_name) = jna_library(&target.name, &paths.main_crate)?;
        let (build_path, destination_path, file_names) = if is_android(&target.name) {
            let staging_path = paths.kotlin_staging_jni_libs_path();
            Command::cargo_ndk_build(
                paths.main_crate.clone(),
                target.name.clone(),
                target.features.clone(),
                configuration,
                &staging_path,
            )
            .with_envs(envs)
            .run()?;
            // cargo-ndk's output also holds dependency libraries; Android needs only the engine and the C++ runtime.
            (
                staging_path.join(platform),
                paths.kotlin_jni_libs_path().join(platform),
                vec![file_name.as_str(), "libc++_shared.so"],
            )
        } else {
            check_static_runtime(&target.name)?;
            Command::cargo_build(paths.main_crate.clone(), target.name.clone(), target.features.clone(), configuration)
                .with_envs(envs)
                .run()?;
            (
                paths.target_profile_path(&target.name, configuration),
                paths.kotlin_natives_path().join(platform),
                vec![file_name.as_str()],
            )
        };
        fs::create_dir_all(&destination_path)?;
        for name in file_names {
            let source_path = build_path.join(name);
            fs::copy(&source_path, destination_path.join(name))
                .with_context(|| format!("Cannot copy {}", source_path.display()))?;
        }
        let library_path = destination_path.join(&file_name);

        let generated_sources_path = paths.kotlin_generated_sources_path();
        if generated_sources_path.exists() {
            fs::remove_dir_all(&generated_sources_path)?;
        }
        uniffi::generate(GenerateOptions {
            languages: vec![TargetLanguage::Kotlin],
            source: library_path.to_str().context("Library path is not UTF-8")?.into(),
            out_dir: generated_sources_path.to_str().context("Generated sources path is not UTF-8")?.into(),
            ..Default::default()
        })?;
        generate_kotlin_extensions(&paths.crates_path(), &generated_sources_path, &paths.main_crate)
    }

    fn test_target(
        &self,
        _configuration: Configuration,
        target: LanguageBackendTarget,
    ) -> Result<()> {
        let project_path = Paths::new()?.bindings_for_language_path(self.language());
        if is_android(&target.name) {
            Command::gradle_connected_android_test(&project_path, TESTS_CLASS).run()
        } else {
            Command::gradle_test(&project_path, "jvmTest", TESTS_CLASS).run()
        }
    }

    fn example_target(
        &self,
        name: &str,
        _configuration: Configuration,
        target: LanguageBackendTarget,
    ) -> Result<()> {
        let project_path = Paths::new()?.bindings_for_language_path(self.language());
        let method = self.language().convert_command_name(name);
        if is_android(&target.name) {
            Command::gradle_connected_android_test(&project_path, &format!("{EXAMPLES_CLASS}#{method}")).run()
        } else {
            Command::gradle_test(&project_path, "jvmExamples", &format!("{EXAMPLES_CLASS}.{method}")).run()
        }
    }
}
