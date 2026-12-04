use std::{
    env,
    path::{Path, PathBuf},
    process::Command,
};

fn find_rc_exe(arch: &str) -> Option<PathBuf> {
    if let Some(rc) = env::var_os("RC") {
        let candidate = PathBuf::from(rc);
        if candidate.is_file() {
            return Some(candidate);
        }
    }

    if let Some(path_var) = env::var_os("PATH") {
        for dir in env::split_paths(&path_var) {
            let candidate = dir.join("rc.exe");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }

    let sdk_arch = if arch == "aarch64" {
        "arm64"
    } else {
        "x64"
    };
    let program_files_x86 =
        env::var_os("ProgramFiles(x86)").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(r"C:\Program Files (x86)"));
    let kits_bin = program_files_x86.join("Windows Kits").join("10").join("bin");
    let Ok(entries) = std::fs::read_dir(&kits_bin) else {
        return None;
    };

    let mut versions: Vec<PathBuf> =
        entries.filter_map(Result::ok).map(|entry| entry.path()).filter(|path| path.is_dir()).collect();
    versions.sort();
    versions.reverse();

    for version_dir in versions {
        let candidate = version_dir.join(sdk_arch).join("rc.exe");
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn compile_resource(
    rc_exe: &Path,
    rc_script: &Path,
    out_res: &Path,
) {
    let status = Command::new(rc_exe)
        .arg("/nologo")
        .arg("/fo")
        .arg(out_res)
        .arg(rc_script)
        .status()
        .unwrap_or_else(|err| panic!("failed to invoke {}: {err}", rc_exe.display()));
    assert!(status.success(), "rc.exe failed with status {status}");
}

fn main() {
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }

    println!("cargo:rerun-if-changed=installer/uzu.rc");
    println!("cargo:rerun-if-changed=installer/icon.ico");
    println!("cargo:rerun-if-env-changed=RC");

    let manifest_dir = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR missing"));
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR missing"));
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_else(|_| "x86_64".to_string());

    let rc_exe = find_rc_exe(&arch).expect("Windows SDK rc.exe not found (set RC or install Windows 10/11 SDK)");
    let rc_script = manifest_dir.join("installer").join("uzu.rc");
    let out_res = out_dir.join("uzu_windows.res");

    compile_resource(&rc_exe, &rc_script, &out_res);
    println!("cargo:rustc-link-arg-bins={}", out_res.display());
}
