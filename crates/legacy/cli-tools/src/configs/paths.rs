use std::path::PathBuf;

use anyhow::{Context, Result};

use crate::types::{Configuration, Language};

pub struct Paths {
    pub manifest_path: PathBuf,
    pub root_path: PathBuf,
    pub main_crate: String,
}

impl Paths {
    pub fn new() -> Result<Self> {
        let error_message = "ROOT_PATH not found";
        let manifest_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root_path = manifest_path
            .parent()
            .context(error_message)?
            .parent()
            .context(error_message)?
            .parent()
            .context(error_message)?
            .to_path_buf();
        Ok(Self {
            manifest_path,
            root_path,
            main_crate: "uzu".to_string(),
        })
    }

    pub fn target_path(&self) -> PathBuf {
        self.root_path.join("target")
    }

    pub fn target_wheels_path(&self) -> PathBuf {
        self.target_path().join("wheels")
    }

    pub fn target_profile_path(
        &self,
        target: &str,
        configuration: Configuration,
    ) -> PathBuf {
        self.target_path().join(target).join(configuration.name())
    }

    pub fn artifacts_path(&self) -> PathBuf {
        self.target_path().join("cli-tools")
    }

    pub fn platforms_toml(&self) -> PathBuf {
        self.root_path.join(".config").join("platforms.toml")
    }

    pub fn readme_path(&self) -> PathBuf {
        self.manifest_path.join("readme")
    }

    pub fn readme_template_path(&self) -> PathBuf {
        self.readme_path().join("template.md")
    }

    pub fn readme_fragments_path(&self) -> PathBuf {
        self.readme_path().join("fragments")
    }

    pub fn workspace_manifest_path(&self) -> PathBuf {
        self.root_path.join("Cargo.toml")
    }

    pub fn cargo_lock_path(&self) -> PathBuf {
        self.root_path.join("Cargo.lock")
    }

    pub fn bindings_path(&self) -> PathBuf {
        self.crate_path(&self.main_crate).join("bindings")
    }

    pub fn bindings_for_language_path(
        &self,
        language: Language,
    ) -> PathBuf {
        self.bindings_path().join(language.name())
    }

    pub fn crates_path(&self) -> PathBuf {
        self.root_path.join("crates")
    }

    pub fn crate_path(
        &self,
        name: &str,
    ) -> PathBuf {
        self.crates_path().join("legacy").join(name)
    }

    pub fn crate_manifest_path(
        &self,
        name: &str,
    ) -> PathBuf {
        self.crate_path(name).join("Cargo.toml")
    }

    pub fn napi_output_path(&self) -> PathBuf {
        self.bindings_for_language_path(Language::TypeScript).join("src").join("napi")
    }

    pub fn wasm_output_path(&self) -> PathBuf {
        self.bindings_for_language_path(Language::Wasm).join("src").join("wasm")
    }

    pub fn wasm_examples_path(&self) -> PathBuf {
        self.bindings_for_language_path(Language::Wasm).join("examples")
    }

    pub fn swift_xcframework_path(&self) -> PathBuf {
        self.bindings_for_language_path(Language::Swift).join(format!("{}.xcframework", self.main_crate))
    }

    pub fn swift_generated_sources_path(&self) -> PathBuf {
        self.bindings_for_language_path(Language::Swift).join("Sources").join("Uzu").join("Generated")
    }

    pub fn swift_bindings_path(&self) -> PathBuf {
        self.artifacts_path().join("swift").join("bindings")
    }

    pub fn kotlin_generated_sources_path(&self) -> PathBuf {
        self.bindings_for_language_path(Language::Kotlin).join("src").join("commonMain").join("generated")
    }

    pub fn kotlin_natives_path(&self) -> PathBuf {
        self.bindings_for_language_path(Language::Kotlin).join("src").join("jvmMain").join("natives")
    }

    pub fn kotlin_jni_libs_path(&self) -> PathBuf {
        self.bindings_for_language_path(Language::Kotlin).join("src").join("androidMain").join("jniLibs")
    }

    pub fn kotlin_staging_jni_libs_path(&self) -> PathBuf {
        self.artifacts_path().join("kotlin").join("jniLibs")
    }

    pub fn root_package_swift_path(&self) -> PathBuf {
        self.root_path.join("Package.swift")
    }
}
