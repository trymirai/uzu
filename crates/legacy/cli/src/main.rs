use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use shoji::types::basic::ReasoningEffort;
use uzu_engine::mongrelkv::{MongrelKVConfig, decode_hex_bytes};

mod common;
mod interactive;
mod server;
mod storage;

#[derive(Parser)]
#[command(name = "cli", bin_name = "cli", version, args_conflicts_with_subcommands = true)]
struct Cli {
    /// Model repository ID, such as trymirai/Qwen3.5-0.8B-M, or local model directory.
    #[arg(long, value_name = "MODEL")]
    model: Option<String>,
    /// Send one chat message, stream the reply, and exit.
    #[arg(short, long, value_name = "TEXT", requires = "model")]
    message: Option<String>,
    /// Reasoning effort: disabled, default, low, medium or high.
    /// Overrides the saved preference for this run only; never persisted.
    #[arg(long, value_name = "EFFORT")]
    reasoning_effort: Option<ReasoningEffort>,
    /// Sampling seed for chat sessions. In server mode, the seed for requests that don't set `seed`.
    #[arg(long, value_name = "SEED", allow_negative_numbers = true, global = true)]
    seed: Option<i64>,
    /// Disable built-in tools in interactive chat sessions.
    #[arg(long)]
    no_tools: bool,
    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    /// List the models that `--model` accepts.
    ListModels,
    Server {
        /// Model repository ID, such as trymirai/Qwen3.5-0.8B-M, or local model directory.
        #[arg(long, value_name = "MODEL")]
        model: String,
        #[arg(long, default_value_t = 8000)]
        port: u16,
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// Reuse the previous request's state when the new prompt extends it (enabled by default).
        #[arg(long = "prefix-cache", action = clap::ArgAction::SetTrue, conflicts_with = "no_prefix_cache")]
        prefix_cache: bool,
        /// Reset the session on every request, disabling prefix cache reuse.
        #[arg(long = "no-prefix-cache", action = clap::ArgAction::SetTrue)]
        no_prefix_cache: bool,
        /// Print verbose information into the file log
        #[arg(long)]
        verbose_file_log: bool,
        /// Collect energy readings during requests on macOS and iOS.
        #[arg(long)]
        measure_energy: bool,
        /// Allowlist directory for loading MongrelKV binary pages (repeatable).
        /// MongrelKV is disabled by default when omitted.
        #[arg(long = "enable-mongrel-kv-dir", value_name = "DIR")]
        enable_mongrel_kv_dir: Vec<PathBuf>,
        /// Require a `.manifest.json` sidecar for every MongrelKV page.
        #[arg(long = "mongrel-kv-require-manifest")]
        mongrel_kv_require_manifest: bool,
        /// Require a verified combined `.raw` + page SHA-256 checksum in the manifest.
        #[arg(long = "mongrel-kv-require-checksum")]
        mongrel_kv_require_checksum: bool,
        /// Expected 64-hex-character `system_prompt_sha256` bound to MongrelKV manifests.
        #[arg(long = "mongrel-kv-system-prompt-sha256", value_name = "SHA256_HEX")]
        mongrel_kv_system_prompt_sha256: Option<String>,
        /// Expected `vo_basis_sha256` (64-hex-char string) or path to `mindfall_base_fingerprint.json`.
        #[arg(long = "mongrel-kv-base-fingerprint", value_name = "SHA256_OR_JSON_PATH")]
        mongrel_kv_base_fingerprint: Option<String>,
        /// Hex-encoded RFC 2104 HMAC-SHA256 key required to authenticate MongrelKV manifests.
        /// Prefer `--mongrel-kv-hmac-key-file` or `MONGREL_KV_HMAC_KEY_HEX` to avoid exposing secrets in process argv.
        #[arg(long = "mongrel-kv-hmac-key-hex", value_name = "HEX")]
        mongrel_kv_hmac_key_hex: Option<String>,
        /// Path to a regular file containing the hex-encoded RFC 2104 HMAC-SHA256 key for MongrelKV manifests.
        #[arg(long = "mongrel-kv-hmac-key-file", value_name = "PATH")]
        mongrel_kv_hmac_key_file: Option<PathBuf>,
        /// Require `is_oscar_rv_folded` in the page manifest base fingerprint to match this boolean.
        #[arg(long = "mongrel-kv-oscar-rv-folded", value_name = "BOOL")]
        mongrel_kv_oscar_rv_folded: Option<bool>,
    },
    Storage {
        #[arg(long, value_enum, default_value_t = storage::DownloadManagerCliType::default())]
        download_manager: storage::DownloadManagerCliType,
        /// Instead of managing downloads, read every downloaded model and remove the files
        /// that are not what was downloaded.
        #[arg(long)]
        verify: bool,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    if !matches!(cli.command, Some(Commands::Server { .. }))
        && std::env::var("MIRAI_FILE_LOG").as_deref() != Ok("0")
        && let Some(path) = uzu::storage::default_base_path()
        && let Ok((dispatch, _guard)) = uzu::logs::file(&path)
    {
        use tracing::instrument::WithSubscriber;
        return run(cli).with_subscriber(dispatch).await;
    }
    run(cli).await
}

async fn run(cli: Cli) -> Result<()> {
    match cli.command {
        Some(Commands::ListModels) => interactive::run_list_models().await?,
        Some(Commands::Server {
            model,
            port,
            host,
            prefix_cache,
            no_prefix_cache,
            verbose_file_log,
            measure_energy,
            enable_mongrel_kv_dir,
            mongrel_kv_require_manifest,
            mongrel_kv_require_checksum,
            mongrel_kv_system_prompt_sha256,
            mongrel_kv_base_fingerprint,
            mongrel_kv_hmac_key_hex,
            mongrel_kv_hmac_key_file,
            mongrel_kv_oscar_rv_folded,
        }) => {
            let env_hmac_hex = std::env::var("MONGREL_KV_HMAC_KEY_HEX").ok().filter(|v| !v.trim().is_empty());
            let mongrel_kv_config = build_mongrel_kv_config(
                enable_mongrel_kv_dir,
                mongrel_kv_require_manifest,
                mongrel_kv_require_checksum,
                mongrel_kv_system_prompt_sha256,
                mongrel_kv_base_fingerprint,
                mongrel_kv_hmac_key_hex,
                mongrel_kv_hmac_key_file,
                env_hmac_hex,
                mongrel_kv_oscar_rv_folded,
            )?;
            server::run_server(
                model,
                host,
                port,
                prefix_cache || !no_prefix_cache,
                verbose_file_log,
                cli.seed,
                measure_energy,
                mongrel_kv_config,
            )
            .await?
        },
        Some(Commands::Storage {
            verify: true,
            ..
        }) => storage::run_verify().await?,
        Some(Commands::Storage {
            download_manager,
            verify: false,
        }) => storage::run(download_manager).await?,
        None => match cli.message {
            Some(message) => {
                interactive::run_non_interactive(
                    cli.model.expect("--message requires --model"),
                    message,
                    cli.reasoning_effort,
                    cli.seed,
                )
                .await?;
            },
            None => interactive::run_interactive(cli.model, cli.reasoning_effort, cli.seed, cli.no_tools).await?,
        },
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn build_mongrel_kv_config(
    enable_mongrel_kv_dir: Vec<PathBuf>,
    mongrel_kv_require_manifest: bool,
    mongrel_kv_require_checksum: bool,
    mongrel_kv_system_prompt_sha256: Option<String>,
    mongrel_kv_base_fingerprint: Option<String>,
    mongrel_kv_hmac_key_hex: Option<String>,
    mongrel_kv_hmac_key_file: Option<PathBuf>,
    env_hmac_key_hex: Option<String>,
    mongrel_kv_oscar_rv_folded: Option<bool>,
) -> Result<MongrelKVConfig> {
    let any_policy_flag = mongrel_kv_require_manifest
        || mongrel_kv_require_checksum
        || mongrel_kv_system_prompt_sha256.is_some()
        || mongrel_kv_base_fingerprint.is_some()
        || mongrel_kv_hmac_key_hex.is_some()
        || mongrel_kv_hmac_key_file.is_some()
        || mongrel_kv_oscar_rv_folded.is_some();

    if enable_mongrel_kv_dir.is_empty() {
        if any_policy_flag {
            bail!(
                "MongrelKV policy flags (--mongrel-kv-*) require at least one --enable-mongrel-kv-dir allowlist directory"
            );
        }
        return Ok(MongrelKVConfig::default());
    }

    if mongrel_kv_hmac_key_hex.is_some() && mongrel_kv_hmac_key_file.is_some() {
        bail!("specify only one of --mongrel-kv-hmac-key-hex or --mongrel-kv-hmac-key-file");
    }

    let mut mongrel_kv_config = MongrelKVConfig {
        allowed_page_dirs: enable_mongrel_kv_dir,
        ..MongrelKVConfig::default()
    };
    mongrel_kv_config.security_policy.require_manifest = mongrel_kv_require_manifest;
    mongrel_kv_config.security_policy.require_checksum = mongrel_kv_require_checksum;
    mongrel_kv_config.security_policy.expected_is_oscar_rv_folded = mongrel_kv_oscar_rv_folded;

    if let Some(sys_sha) = mongrel_kv_system_prompt_sha256 {
        mongrelkv::security::parse_hex_32(&sys_sha, "--mongrel-kv-system-prompt-sha256")
            .context("Invalid --mongrel-kv-system-prompt-sha256")?;
        mongrel_kv_config.security_policy.expected_system_prompt_sha256 = Some(sys_sha);
    }

    if let Some(raw_fp) = mongrel_kv_base_fingerprint {
        let candidate = PathBuf::from(&raw_fp);
        let looks_like_path =
            raw_fp.ends_with(".json") || raw_fp.contains('/') || raw_fp.contains('\\') || raw_fp.starts_with('.');
        if candidate.exists() {
            let fp = mongrelkv::read_base_fingerprint_file(&candidate)
                .with_context(|| format!("Invalid --mongrel-kv-base-fingerprint file '{}'", candidate.display()))?;
            let vo = fp
                .vo_basis_sha256
                .context("--mongrel-kv-base-fingerprint file is missing required `vo_basis_sha256` field")?;
            mongrelkv::security::parse_hex_32(&vo, "base_fingerprint.vo_basis_sha256")
                .context("Invalid vo_basis_sha256 in --mongrel-kv-base-fingerprint file")?;
            mongrel_kv_config.security_policy.expected_base_fingerprint = Some(vo);
            match (mongrel_kv_config.security_policy.expected_is_oscar_rv_folded, fp.is_oscar_rv_folded) {
                (Some(cli_folded), Some(file_folded)) if cli_folded != file_folded => {
                    bail!(
                        "--mongrel-kv-oscar-rv-folded ({cli_folded}) conflicts with --mongrel-kv-base-fingerprint file is_oscar_rv_folded ({file_folded})"
                    );
                },
                (None, Some(file_folded)) => {
                    mongrel_kv_config.security_policy.expected_is_oscar_rv_folded = Some(file_folded);
                },
                _ => {},
            }
        } else if looks_like_path {
            bail!("--mongrel-kv-base-fingerprint path '{}' does not exist", candidate.display());
        } else {
            mongrelkv::security::parse_hex_32(&raw_fp, "--mongrel-kv-base-fingerprint")
                .context("Invalid --mongrel-kv-base-fingerprint (expected 64-hex digest or existing JSON file)")?;
            mongrel_kv_config.security_policy.expected_base_fingerprint = Some(raw_fp);
        }
    }

    if let Some(key_file) = mongrel_kv_hmac_key_file {
        let raw = mongrelkv::read_bounded_regular_file(&key_file, 4096)
            .with_context(|| format!("Failed to read --mongrel-kv-hmac-key-file '{}'", key_file.display()))?;
        let text = std::str::from_utf8(&raw).context("--mongrel-kv-hmac-key-file must be UTF-8 hex")?;
        let key = decode_hex_bytes(text.trim(), "--mongrel-kv-hmac-key-file")
            .context("Invalid --mongrel-kv-hmac-key-file")?;
        mongrel_kv_config.security_policy.manifest_hmac_key = Some(key);
    } else if let Some(hmac_hex) = mongrel_kv_hmac_key_hex.or(env_hmac_key_hex) {
        let key =
            decode_hex_bytes(hmac_hex.trim(), "--mongrel-kv-hmac-key-hex").context("Invalid MongrelKV HMAC hex key")?;
        mongrel_kv_config.security_policy.manifest_hmac_key = Some(key);
    }

    Ok(mongrel_kv_config)
}

#[cfg(test)]
mod mongrel_kv_cli_tests {
    use super::*;

    #[test]
    fn policy_flags_without_allowlist_fail_closed() {
        let err = build_mongrel_kv_config(vec![], true, false, None, None, None, None, None, None).unwrap_err();
        assert!(err.to_string().contains("--enable-mongrel-kv-dir"), "unexpected err: {err}");
    }

    #[test]
    fn missing_json_base_fingerprint_path_fails_closed() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("does_not_exist.json");
        let err = build_mongrel_kv_config(
            vec![dir.path().to_path_buf()],
            false,
            false,
            None,
            Some(missing.to_string_lossy().into_owned()),
            None,
            None,
            None,
            None,
        )
        .unwrap_err();
        assert!(err.to_string().contains("does not exist"), "unexpected err: {err}");
    }

    #[test]
    fn hmac_key_file_loads_without_argv_exposure() {
        let dir = tempfile::tempdir().unwrap();
        let key_file = dir.path().join("hmac.hex");
        std::fs::write(&key_file, "deadbeef01020304\n").unwrap();
        let cfg = build_mongrel_kv_config(
            vec![dir.path().to_path_buf()],
            true,
            false,
            None,
            None,
            None,
            Some(key_file),
            None,
            None,
        )
        .unwrap();
        assert_eq!(
            cfg.security_policy.manifest_hmac_key.as_deref(),
            Some(&[0xde, 0xad, 0xbe, 0xef, 0x01, 0x02, 0x03, 0x04][..])
        );
    }

    #[test]
    fn conflicting_oscar_rv_folded_and_fingerprint_fails_closed() {
        let dir = tempfile::tempdir().unwrap();
        let fp_path = dir.path().join("base_fp.json");
        std::fs::write(
            &fp_path,
            format!(
                r#"{{"schema":"mindfall.base_vo_fingerprint.v2","vo_basis_sha256":"{}","is_oscar_rv_folded":true}}"#,
                "a".repeat(64)
            ),
        )
        .unwrap();

        let err = build_mongrel_kv_config(
            vec![dir.path().to_path_buf()],
            false,
            false,
            None,
            Some(fp_path.to_string_lossy().into_owned()),
            None,
            None,
            None,
            Some(false),
        )
        .unwrap_err();
        assert!(err.to_string().contains("conflicts with"), "unexpected err: {err}");

        let ok = build_mongrel_kv_config(
            vec![dir.path().to_path_buf()],
            false,
            false,
            None,
            Some(fp_path.to_string_lossy().into_owned()),
            None,
            None,
            None,
            Some(true),
        )
        .unwrap();
        assert_eq!(ok.security_policy.expected_is_oscar_rv_folded, Some(true));
    }
}
