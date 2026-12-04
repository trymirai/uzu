use std::path::PathBuf;

use uniffi::{GenerateOptions, TargetLanguage};

fn cdylib_path() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir.parent().unwrap().parent().unwrap();
    let target_dir =
        std::env::var_os("CARGO_TARGET_DIR").map(PathBuf::from).unwrap_or_else(|| workspace_root.join("target"));
    let filename = if cfg!(target_os = "windows") {
        "uzu_app_ffi.dll"
    } else if cfg!(target_os = "macos") {
        "libuzu_app_ffi.dylib"
    } else {
        "libuzu_app_ffi.so"
    };
    let candidate = target_dir.join("debug").join(filename);
    if !candidate.exists() {
        let status = std::process::Command::new(env!("CARGO"))
            .args(["build", "-p", "uzu-app-ffi"])
            .current_dir(workspace_root)
            .status()
            .expect("invoke cargo build for uzu-app-ffi cdylib");
        assert!(status.success(), "cargo build -p uzu-app-ffi must succeed");
    }
    assert!(candidate.exists(), "expected cdylib at {}", candidate.display());
    candidate
}

#[test]
fn generates_swift_and_kotlin_bindings() {
    let library = cdylib_path();
    let source = library.to_str().expect("UTF-8 cdylib path");

    let swift_dir = tempfile::tempdir().unwrap();
    uniffi::generate(GenerateOptions {
        languages: vec![TargetLanguage::Swift],
        source: source.into(),
        out_dir: swift_dir.path().to_str().unwrap().into(),
        metadata_no_deps: true,
        ..Default::default()
    })
    .expect("generate Swift UniFFI bindings");

    let swift_files: Vec<PathBuf> =
        std::fs::read_dir(swift_dir.path()).unwrap().filter_map(|e| e.ok().map(|e| e.path())).collect();
    assert!(
        swift_files.iter().any(|p| p.extension().and_then(|e| e.to_str()) == Some("swift") && std::fs::metadata(p).unwrap().len() > 0),
        "expected non-empty .swift file, found {swift_files:?}"
    );
    assert!(
        swift_files.iter().any(|p| p.extension().and_then(|e| e.to_str()) == Some("h")),
        "expected bridging header, found {swift_files:?}"
    );
    assert!(
        swift_files.iter().any(|p| p.extension().and_then(|e| e.to_str()) == Some("modulemap")),
        "expected modulemap, found {swift_files:?}"
    );

    let kotlin_dir = tempfile::tempdir().unwrap();
    uniffi::generate(GenerateOptions {
        languages: vec![TargetLanguage::Kotlin],
        source: source.into(),
        out_dir: kotlin_dir.path().to_str().unwrap().into(),
        metadata_no_deps: true,
        ..Default::default()
    })
    .expect("generate Kotlin UniFFI bindings");

    let mut kt_found = false;
    let mut stack = vec![kotlin_dir.path().to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(dir).unwrap().flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().and_then(|e| e.to_str()) == Some("kt")
                && std::fs::metadata(&path).unwrap().len() > 0
            {
                kt_found = true;
            }
        }
    }
    assert!(kt_found, "expected non-empty generated .kt file");
}
