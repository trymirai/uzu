use std::{env, process::ExitCode};

use uniffi::{GenerateOptions, TargetLanguage};

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.len() != 3 {
        return Err("usage: uniffi-bindgen <swift|kotlin> <library_path> <out_dir>".to_string());
    }
    let language = match args[0].as_str() {
        "swift" => TargetLanguage::Swift,
        "kotlin" => TargetLanguage::Kotlin,
        other => return Err(format!("unsupported language '{other}' (expected 'swift' or 'kotlin')")),
    };
    let source = args[1].as_str();
    let out_dir = args[2].as_str();

    std::fs::create_dir_all(out_dir).map_err(|err| format!("failed to create output directory '{out_dir}': {err}"))?;
    uniffi::generate(GenerateOptions {
        languages: vec![language],
        source: source.into(),
        out_dir: out_dir.into(),
        metadata_no_deps: true,
        ..Default::default()
    })
    .map_err(|err| format!("uniffi bindgen failed: {err}"))?;
    Ok(())
}

fn main() -> ExitCode {
    if let Err(err) = run() {
        eprintln!("{err}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
