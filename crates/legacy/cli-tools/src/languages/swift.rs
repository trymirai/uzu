use std::{fs, path::Path};

use anyhow::{Context, Result};
use uniffi::{GenerateOptions, TargetLanguage};

use crate::{
    configs::{ALL_TARGET, Paths, PlatformsConfig},
    languages::{LanguageBackend, LanguageBackendTarget, generate_swift_extensions},
    types::{Command, Configuration, Language},
    utilities::fs::recreate_directory,
};

const FRAMEWORK_URL_TEMPLATE: &str = "https://artifacts.trymirai.com/uzu-swift/releases/{version}.zip";

pub struct SwiftLanguageBackend {
    config: PlatformsConfig,
}

impl SwiftLanguageBackend {
    pub fn new(config: PlatformsConfig) -> Self {
        Self {
            config,
        }
    }
}

impl LanguageBackend for SwiftLanguageBackend {
    fn config(&self) -> PlatformsConfig {
        self.config.clone()
    }

    fn language(&self) -> Language {
        Language::Swift
    }

    fn build_targets(
        &self,
        configuration: Configuration,
        targets: Vec<LanguageBackendTarget>,
    ) -> Result<()> {
        let paths = Paths::new()?;
        let mut libraries = Vec::new();
        for target in &targets {
            Command::cargo_build(paths.main_crate.clone(), target.name.clone(), target.features.clone(), configuration)
                .with_envs(self.config.required_envs_for_target(target.name.clone())?)
                .run()?;
            libraries.push(
                paths.target_profile_path(&target.name, configuration).join(format!("lib{}.a", paths.main_crate)),
            );
        }
        let library = libraries.first().context("No targets to build")?;

        let bindings_path = paths.swift_bindings_path();
        recreate_directory(&bindings_path)?;
        uniffi::generate(GenerateOptions {
            languages: vec![TargetLanguage::Swift],
            source: library.to_str().context("Library path is not UTF-8")?.into(),
            out_dir: bindings_path.to_str().context("Bindings path is not UTF-8")?.into(),
            config_override: None,
            format: false,
            crate_filter: None,
            metadata_no_deps: true,
        })?;

        let generated_sources_path = paths.swift_generated_sources_path();
        let sources_path = generated_sources_path.join(&paths.main_crate);
        let headers_path = bindings_path.join("Headers");
        recreate_directory(&generated_sources_path)?;
        fs::create_dir_all(&sources_path)?;
        fs::create_dir_all(&headers_path)?;
        let mut file_names = fs::read_dir(&bindings_path)?
            .map(|entry| entry.map(|entry| entry.file_name()))
            .collect::<Result<Vec<_>, _>>()?;
        file_names.sort();
        let mut modulemap = String::new();
        for file_name in file_names {
            let path = bindings_path.join(&file_name);
            let destination_path = match path.extension().and_then(|extension| extension.to_str()) {
                Some("swift") => &sources_path,
                Some("h") => &headers_path,
                Some("modulemap") => {
                    modulemap.push_str(&fs::read_to_string(&path)?);
                    modulemap.push('\n');
                    continue;
                },
                _ => continue,
            };
            fs::copy(&path, destination_path.join(&file_name))?;
        }
        fs::write(headers_path.join("module.modulemap"), modulemap)?;

        let xcframework_path = paths.swift_xcframework_path();
        if xcframework_path.exists() {
            fs::remove_dir_all(&xcframework_path)?;
        }
        let libraries_with_headers = libraries.into_iter().map(|library| (library, headers_path.clone())).collect();
        Command::xcodebuild_create_xcframework(libraries_with_headers, xcframework_path.clone()).run()?;
        Command::codesign_adhoc(xcframework_path).run()?;

        generate_swift_extensions(&paths.crates_path(), &generated_sources_path.join("Extensions.swift"))
    }

    fn test_target(
        &self,
        _configuration: Configuration,
        _target: LanguageBackendTarget,
    ) -> Result<()> {
        let paths = Paths::new()?;
        let bindings_path = paths.bindings_for_language_path(self.language());
        Command::swift_test().with_current_path(&bindings_path).run()
    }

    fn example_target(
        &self,
        name: &str,
        _configuration: Configuration,
        _target: LanguageBackendTarget,
    ) -> Result<()> {
        let paths = Paths::new()?;
        let bindings_path = paths.bindings_for_language_path(self.language());
        let name = self.language().convert_command_name(name);
        Command::swift_run_example(name).with_current_path(&bindings_path).run()
    }

    fn release(
        &self,
        version: &str,
        release_path: &Path,
    ) -> Result<()> {
        self.build(Configuration::Release, vec![ALL_TARGET.to_string()])?;

        let paths = Paths::new()?;
        let xcframework_path = paths.swift_xcframework_path();
        if !xcframework_path.exists() {
            anyhow::bail!("Missing xcframework at {}", xcframework_path.display());
        }

        let spm_root = release_path.join("swift-spm");
        if spm_root.exists() {
            fs::remove_dir_all(&spm_root)?;
        }
        fs::create_dir_all(&spm_root)?;

        let zip_path = spm_root.join(format!("{version}.zip"));
        let xcframework_parent = xcframework_path.parent().context("xcframework path has no parent")?.to_path_buf();
        let xcframework_name =
            xcframework_path.file_name().context("xcframework path has no file name")?.to_string_lossy().to_string();
        Command::zip_directory(xcframework_name.into(), zip_path.clone())
            .with_current_path(&xcframework_parent)
            .run()?;

        let (checksum, _) = Command::swift_compute_checksum(zip_path.clone()).output()?;
        let checksum =
            checksum.lines().rfind(|line| !line.trim().is_empty()).context("Empty checksum output")?.to_string();

        let source_package_swift = paths.bindings_for_language_path(Language::Swift).join("Package.swift");
        let body = fs::read_to_string(&source_package_swift)
            .with_context(|| format!("Failed to read {}", source_package_swift.display()))?;
        let url = FRAMEWORK_URL_TEMPLATE.replace("{version}", version);
        let replacement = format!("url: \"{url}\",\n            checksum: \"{checksum}\"");
        let body = body.replace("path: \"uzu.xcframework\"", &replacement);
        let body = body.replace("path: \"", "path: \"crates/legacy/uzu/bindings/swift/");

        fs::write(paths.root_package_swift_path(), body)?;

        Ok(())
    }
}
