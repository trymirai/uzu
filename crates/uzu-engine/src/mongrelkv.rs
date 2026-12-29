//! MongrelKV v1/v2 binary memory-page hydration for `uzu-engine`.
//!
//! Consumes the canonical `mongrelkv` crate (zero duplicated wire codec logic) to
//! verify and hydrate Mindfall Approach 2 binary pages into live `uzu-engine`
//! `AttentionState` (via backend-native Walsh-Hadamard + INT8 `AttentionPrepareKernel`)
//! and `DeltaNetState` (via transposed `[conv_dim, dconv - 1]` conv state + FP32
//! `[NV, DV, DK]` recurrent state) buffers across all `uzu-engine` backends
//! (`Cpu`, `Metal`, `Vulkan`, `WebGPU`).
//!
//! Supported formats:
//! - `MKKV` v1/v2 sparse global-only & multi-scope attention KV pages (`bf16`,
//!   `int8_g32`, `int4_g32`, and mixed v2 precisions such as `l23q8_restq4`) with
//!   exact empty-SWA semantics (unpopulated sliding-window layers keep
//!   `prefix_len() == 0` while advancing logical RoPE/log-scaling positions).
//! - `MHSP` v1/v2 Qwen4 hybrid GDN (`DeltaNet`) + QSA (`Attention`) pages (FP32
//!   v1 and disk-quantized `Int8Group32` / `Bf16` v2 restored once to FP32).
//!   Pages carrying unsupported subsystems (indexer ring, PLE conv, or MTP
//!   next-n state) fail closed with [`MongrelKVError::UnsupportedArchitecture`].
//! - `CHSP` v1/v2 Cascade 3 Mamba-2 hybrid pages are strictly verified and fail
//!   closed with [`MongrelKVError::UnsupportedArchitecture`] because `uzu-engine`
//!   does not implement a Mamba-2 SSM mixer.

use std::{
    any::Any,
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
};

use mongrelkv::{
    CascadeStatePage, MAX_HYBRID_PAGE_BYTES, MAX_MANIFEST_BYTES, MAX_MKKV_BLOB_BYTES, MHSP_LAYER_TYPE_GDN,
    MHSP_LAYER_TYPE_QSA, MemoryPageManifest, MkkvPage, PageFormat, PageSecurityPolicy, PartialRopeDeltaTable,
    Qwen4StatePage, RopeStyle, decode_mkkv_with_options, dequantize_hybrid_kv_to_f32, dequantize_mkkv_layer_to_f32,
    escape_standard_cache_salt, parse_manifest_json, read_confined_file, sha256_hex,
    try_compute_prefix_cache_isolation_salt, verify_page_security,
};
use thiserror::Error;

use crate::{
    backends::common::{
        Backend, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context, Kernels,
        gpu_types::{qkv_norm::QKVNormParams, rope::RoPEKind},
        kernel::{AttentionPrepareKernel, kv_layout::KVLayout},
    },
    data_type::DataType,
    encodable_block::{
        mixer::{
            MixerState,
            attention::{ATTENTION_SUFFIX_CAPACITY, Attention, AttentionState, rope::RoPEAxes},
            delta_net::{DeltaNet, DeltaNetState},
        },
        transformer::{Transformer, TransformerState},
    },
    engine::language_model::{LanguageModel, state::LanguageModelState},
};

/// Policy governing unpopulated sliding-window attention (SWA) layers during
/// sparse `MKKV` hydration (e.g. Bolt E4B `fa_5_11_17_23`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SwaUnpopulatedPolicy {
    /// Mindfall Approach 2 default: keep unpopulated SWA layers strictly empty
    /// (`prefix_len() == 0`, preventing phantom softmax mass and stale-data
    /// leakage) while advancing their logical RoPE & log-scaling positions by
    /// `n_tokens` so continuation queries rotate at exact positions.
    #[default]
    CompactSkip,
    /// Strict mode: reject sparse pages unless every owned attention layer in
    /// the model is explicitly populated.
    Reject,
}

/// Engine/server configuration governing MongrelKV page loading and verification.
///
/// MongrelKV is **disabled by default** (`allowed_page_dirs` is empty) so zero
/// filesystem access occurs and all requests fail closed unless an operator
/// explicitly configures at least one allowlisted directory.
#[derive(Debug, Clone)]
pub struct MongrelKVConfig {
    /// Confined allowlist of directories from which page files (and their
    /// optional `.manifest.json` / `.raw` sidecars) may be loaded. Empty means
    /// MongrelKV is disabled.
    pub allowed_page_dirs: Vec<PathBuf>,
    /// Cryptographic and provenance security policy enforced before hydration.
    pub security_policy: PageSecurityPolicy,
    /// Behavior for unpopulated SWA layers on sparse `MKKV` pages.
    pub swa_unpopulated_policy: SwaUnpopulatedPolicy,
    /// Optional default RoPE base used for `MKKV` key rebasing when `delta_pos != 0`.
    pub default_rope_base: Option<f64>,
    /// Optional default rotated RoPE dimension for `MKKV` key rebasing.
    pub default_rope_dim: Option<usize>,
    /// RoPE pairing convention for `MKKV` key rebasing (default: `Gemma4Proportional`).
    pub default_rope_style: RopeStyle,
    /// Enforce strict Bolt E4B layer/head-dim geometry when decoding `MKKV` pages (default: `false`).
    pub strict_bolt_geometry: bool,
}

impl Default for MongrelKVConfig {
    fn default() -> Self {
        Self {
            allowed_page_dirs: Vec::new(),
            security_policy: PageSecurityPolicy::default(),
            swa_unpopulated_policy: SwaUnpopulatedPolicy::CompactSkip,
            default_rope_base: None,
            default_rope_dim: None,
            default_rope_style: RopeStyle::Gemma4Proportional,
            strict_bolt_geometry: false,
        }
    }
}

impl MongrelKVConfig {
    pub fn is_enabled(&self) -> bool {
        !self.allowed_page_dirs.is_empty()
    }
}

/// Per-request MongrelKV hydration parameters.
#[derive(Debug, Clone, Default)]
pub struct MongrelKVRequest {
    pub page_path: PathBuf,
    pub pos_offset: u32,
    pub tenant_id: Option<String>,
    pub system_prompt_sha256: Option<String>,
    pub base_fingerprint: Option<String>,
    pub captured_token_origin: Option<u32>,
    pub expected_crc32: Option<u32>,
    pub expected_sha256: Option<String>,
    pub rope_base: Option<f64>,
    pub rope_dim: Option<usize>,
    pub rope_style: Option<RopeStyle>,
}

/// Fail-closed error type for all MongrelKV verification and hydration paths.
#[derive(Debug, Error)]
pub enum MongrelKVError {
    #[error("MongrelKV is disabled (no --enable-mongrel-kv-dir allowlist configured)")]
    Disabled,
    #[error("MongrelKV security check failed: {0}")]
    Security(String),
    #[error("MongrelKV validation failed: {0}")]
    Validation(String),
    #[error("MongrelKV geometry mismatch: {0}")]
    GeometryMismatch(String),
    #[error("MongrelKV unsupported architecture: {0}")]
    UnsupportedArchitecture(String),
    #[error(
        "MongrelKV pos_offset mismatch: request requested pos_offset={expected_pos_offset}, \
         but engine state is at context_length={actual_context_length}"
    )]
    PositionOffsetMismatch {
        expected_pos_offset: u32,
        actual_context_length: u32,
    },
    #[error("MongrelKV hydration requires {required} tokens, exceeding context limit {limit}")]
    ContextLengthExceeded {
        required: u32,
        limit: u32,
    },
    #[error("MongrelKV backend error: {0}")]
    Backend(String),
}

impl From<mongrelkv::Error> for MongrelKVError {
    fn from(err: mongrelkv::Error) -> Self {
        match err {
            mongrelkv::Error::Security(msg) => Self::Security(msg),
            mongrelkv::Error::Validation(msg) => Self::Validation(msg),
            mongrelkv::Error::Io(err) => Self::Security(format!("I/O error: {err}")),
            mongrelkv::Error::Json(err) => Self::Validation(format!("manifest JSON error: {err}")),
        }
    }
}

/// Decoded and cryptographically verified payload ready for atomic engine hydration.
#[derive(Debug, Clone)]
pub enum VerifiedMongrelKVPayload {
    Mkkv(MkkvPage),
    Mhsp(Qwen4StatePage),
}

/// Immutable, pre-verified MongrelKV page artifact returned by
/// [`load_and_verify_page`] so HTTP handlers can return HTTP 400 before
/// committing a response and hand the verified payload to the engine without
/// re-opening the file on disk (zero TOCTOU).
#[derive(Debug, Clone)]
pub struct VerifiedMongrelKVPage {
    pub format: PageFormat,
    pub page_sha256: String,
    pub isolation_salt: String,
    pub pos_offset: u32,
    pub captured_token_origin: u32,
    pub n_tokens: u32,
    pub rope_base: Option<f64>,
    pub rope_dim: Option<usize>,
    pub rope_style: RopeStyle,
    pub swa_unpopulated_policy: SwaUnpopulatedPolicy,
    pub manifest: Option<MemoryPageManifest>,
    pub payload: VerifiedMongrelKVPayload,
}

/// Summary report emitted after atomic hydration succeeds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MongrelKVHydrationReport {
    pub format: PageFormat,
    pub page_sha256: String,
    pub isolation_salt: String,
    pub pos_offset: u32,
    pub n_tokens: u32,
    pub delta_pos: i128,
    pub populated_attention_layers: Vec<u32>,
    pub skipped_swa_layers: Vec<u32>,
    pub populated_deltanet_layers: Vec<u32>,
}

/// Compute the prefix-cache isolation key for a standard (non-MongrelKV) request.
///
/// Escapes any caller-supplied salt attempting to forge the reserved
/// `mongrelkv:` prefix so standard requests can never alias MongrelKV-hydrated
/// cache states.
pub fn standard_prefix_cache_salt(user_salt: Option<&str>) -> String {
    escape_standard_cache_salt(user_salt.unwrap_or_default())
}

/// Parse a RoPE style identifier string (`gemma4_proportional`, `neox`, `norm`).
pub fn parse_rope_style(raw: &str) -> Result<RopeStyle, MongrelKVError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "gemma4_proportional" | "gemma4" => Ok(RopeStyle::Gemma4Proportional),
        "neox" => Ok(RopeStyle::NeoX),
        "norm" => Ok(RopeStyle::Norm),
        other => Err(MongrelKVError::Validation(format!(
            "unsupported rope_style '{other}' (expected gemma4_proportional, neox, or norm)"
        ))),
    }
}

/// Decode a lowercase/uppercase hex string into raw bytes (e.g. for CLI HMAC keys).
pub fn decode_hex_bytes(
    hex: &str,
    label: &str,
) -> Result<Vec<u8>, MongrelKVError> {
    let trimmed = hex.trim();
    if trimmed.is_empty() || !trimmed.len().is_multiple_of(2) {
        return Err(MongrelKVError::Security(format!("{label} must be a non-empty even-length hex string")));
    }
    let mut out = Vec::with_capacity(trimmed.len() / 2);
    let bytes = trimmed.as_bytes();
    for pair in bytes.as_chunks::<2>().0 {
        let hi =
            hex_nibble(pair[0]).ok_or_else(|| MongrelKVError::Security(format!("{label} contains non-hex char")))?;
        let lo =
            hex_nibble(pair[1]).ok_or_else(|| MongrelKVError::Security(format!("{label} contains non-hex char")))?;
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

const fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn eq_hex_ascii_ci(
    a: &str,
    b: &str,
) -> bool {
    let a = a.trim().to_ascii_lowercase();
    let b = b.trim().to_ascii_lowercase();
    mongrelkv::constant_time_eq(a.as_bytes(), b.as_bytes())
}

fn candidate_sidecar_paths(
    page_path: &Path,
    suffix: &str,
) -> Vec<PathBuf> {
    let mut candidates = Vec::with_capacity(2);
    let mut appended = page_path.as_os_str().to_os_string();
    appended.push(suffix);
    candidates.push(PathBuf::from(appended));

    if let (Some(parent), Some(stem)) = (page_path.parent(), page_path.file_stem()) {
        let mut by_stem = stem.to_os_string();
        by_stem.push(suffix);
        let stem_path = parent.join(by_stem);
        if stem_path != candidates[0] {
            candidates.push(stem_path);
        }
    }
    candidates
}

fn load_optional_confined_sidecar(
    page_path: &Path,
    suffix: &str,
    allowed_dirs: &[PathBuf],
    max_bytes: usize,
) -> Result<Option<Vec<u8>>, MongrelKVError> {
    for candidate in candidate_sidecar_paths(page_path, suffix) {
        match read_confined_file(&candidate, allowed_dirs, max_bytes) {
            Ok(bytes) => return Ok(Some(bytes)),
            Err(mongrelkv::Error::Security(msg))
                if msg.ends_with("not found inside allowed_dirs")
                    || msg.ends_with("escapes or is not found inside allowed_dirs") =>
            {
                continue;
            },
            Err(err) => return Err(err.into()),
        }
    }
    Ok(None)
}

fn build_effective_policy(
    base: &PageSecurityPolicy,
    request: &MongrelKVRequest,
) -> Result<PageSecurityPolicy, MongrelKVError> {
    let mut policy = base.clone();
    if let Some(req_crc) = request.expected_crc32 {
        if let Some(cfg_crc) = policy.expected_crc32
            && cfg_crc != req_crc
        {
            return Err(MongrelKVError::Security(format!(
                "request expected_crc32 (0x{req_crc:08x}) conflicts with server policy (0x{cfg_crc:08x})"
            )));
        }
        policy.expected_crc32 = Some(req_crc);
    }
    if let Some(ref req_sha) = request.expected_sha256 {
        if let Some(ref cfg_sha) = policy.expected_sha256
            && !eq_hex_ascii_ci(cfg_sha, req_sha)
        {
            return Err(MongrelKVError::Security("request expected_sha256 conflicts with server policy".to_string()));
        }
        policy.expected_sha256 = Some(req_sha.clone());
    }
    Ok(policy)
}

/// Phase 0: Confined file read (`O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`), sidecar
/// verification, cryptographic provenance checks, and strict binary decoding.
///
/// Performs **zero** mutations to any engine state and returns an immutable
/// [`VerifiedMongrelKVPage`] suitable for both HTTP 400 pre-flight validation
/// and TOCTOU-free hydration.
pub fn load_and_verify_page(
    request: &MongrelKVRequest,
    config: &MongrelKVConfig,
) -> Result<VerifiedMongrelKVPage, MongrelKVError> {
    if !config.is_enabled() {
        return Err(MongrelKVError::Disabled);
    }
    if request.page_path.as_os_str().is_empty() {
        return Err(MongrelKVError::Validation("page_path must not be empty".to_string()));
    }
    if request.page_path.to_string_lossy().contains('\0') {
        return Err(MongrelKVError::Security("page_path contains embedded NUL byte".to_string()));
    }

    let max_blob = MAX_MKKV_BLOB_BYTES.max(MAX_HYBRID_PAGE_BYTES);
    let blob = read_confined_file(&request.page_path, &config.allowed_page_dirs, max_blob)?;

    let manifest_bytes = load_optional_confined_sidecar(
        &request.page_path,
        ".manifest.json",
        &config.allowed_page_dirs,
        MAX_MANIFEST_BYTES,
    )?;
    let manifest: Option<MemoryPageManifest> = match manifest_bytes {
        Some(bytes) => Some(parse_manifest_json(&bytes)?),
        None => None,
    };

    let raw_sidecar = load_optional_confined_sidecar(&request.page_path, ".raw", &config.allowed_page_dirs, max_blob)?;

    let effective_policy = build_effective_policy(&config.security_policy, request)?;
    verify_loaded_bytes(&blob, manifest, raw_sidecar.as_deref(), request, config, &effective_policy)
}

/// Verify an already-loaded byte buffer using the server's security policy merged
/// with any per-request CRC32/SHA-256 integrity expectations.
pub fn verify_page_bytes(
    blob: &[u8],
    manifest: Option<MemoryPageManifest>,
    raw_sidecar: Option<&[u8]>,
    request: &MongrelKVRequest,
    config: &MongrelKVConfig,
) -> Result<VerifiedMongrelKVPage, MongrelKVError> {
    let effective_policy = build_effective_policy(&config.security_policy, request)?;
    verify_loaded_bytes(blob, manifest, raw_sidecar, request, config, &effective_policy)
}

/// Verify an already-loaded byte buffer (used by [`load_and_verify_page`] and
/// deterministic unit tests).
pub fn verify_loaded_bytes(
    blob: &[u8],
    manifest: Option<MemoryPageManifest>,
    raw_sidecar: Option<&[u8]>,
    request: &MongrelKVRequest,
    config: &MongrelKVConfig,
    effective_policy: &PageSecurityPolicy,
) -> Result<VerifiedMongrelKVPage, MongrelKVError> {
    let mut policy_storage = effective_policy.clone();
    if manifest.is_some() && policy_storage.current_unix_ts.is_none() {
        let now_u64 = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(|err| MongrelKVError::Security(format!("system clock precedes UNIX_EPOCH: {err}")))?
            .as_secs();
        let now_i64 = i64::try_from(now_u64)
            .map_err(|_| MongrelKVError::Security("system clock timestamp overflows i64".to_string()))?;
        policy_storage.current_unix_ts = Some(now_i64);
    }
    let effective_policy = &policy_storage;

    let format = PageFormat::detect(blob)?;
    let page_sha256 = sha256_hex(blob);
    let manifest_origin = manifest.as_ref().and_then(|m| m.captured_token_origin);
    if let (Some(req_origin), Some(man_origin)) = (request.captured_token_origin, manifest_origin)
        && req_origin != man_origin
    {
        return Err(MongrelKVError::Security(format!(
            "request captured_token_origin ({req_origin}) disagrees with manifest captured_token_origin ({man_origin})"
        )));
    }
    let captured_token_origin = request.captured_token_origin.or(manifest_origin).unwrap_or(0);
    let effective_sys_prompt = request
        .system_prompt_sha256
        .as_deref()
        .or_else(|| manifest.as_ref().and_then(|m| m.system_prompt_sha256.as_deref()))
        .or(effective_policy.expected_system_prompt_sha256.as_deref());
    let effective_base_fp = request
        .base_fingerprint
        .as_deref()
        .or_else(|| manifest.as_ref().and_then(|m| m.base_fingerprint.as_ref()?.vo_basis_sha256.as_deref()))
        .or(effective_policy.expected_base_fingerprint.as_deref());

    let rope_base = request.rope_base.or(config.default_rope_base);
    let rope_dim = request.rope_dim.or(config.default_rope_dim);
    let rope_style = request.rope_style.unwrap_or(config.default_rope_style);

    match format {
        PageFormat::Mkkv => {
            let page = decode_mkkv_with_options(blob, config.strict_bolt_geometry)?;
            verify_page_security(
                blob,
                effective_policy,
                manifest.as_ref(),
                raw_sidecar,
                Some(&page),
                None,
                request.system_prompt_sha256.as_deref(),
                request.base_fingerprint.as_deref(),
            )?;
            let n_tokens = page.n_tokens;
            if n_tokens == 0 {
                return Err(MongrelKVError::Validation("MKKV page has n_tokens == 0".to_string()));
            }
            let origin_tag;
            let page_refs: Vec<&str> = if captured_token_origin != 0 {
                origin_tag = format!("origin:{captured_token_origin}");
                vec![page_sha256.as_str(), origin_tag.as_str()]
            } else {
                vec![page_sha256.as_str()]
            };
            let isolation_salt = try_compute_prefix_cache_isolation_salt(
                request.tenant_id.as_deref().unwrap_or(""),
                &page_refs,
                effective_sys_prompt,
                effective_base_fp,
                request.pos_offset,
            )?;
            Ok(VerifiedMongrelKVPage {
                format,
                page_sha256,
                isolation_salt,
                pos_offset: request.pos_offset,
                captured_token_origin,
                n_tokens,
                rope_base,
                rope_dim,
                rope_style,
                swa_unpopulated_policy: config.swa_unpopulated_policy,
                manifest,
                payload: VerifiedMongrelKVPayload::Mkkv(page),
            })
        },
        PageFormat::Mhsp => {
            let page = Qwen4StatePage::decode(blob)?;
            verify_page_security(
                blob,
                effective_policy,
                manifest.as_ref(),
                raw_sidecar,
                None,
                Some(&page.envelope),
                request.system_prompt_sha256.as_deref(),
                request.base_fingerprint.as_deref(),
            )?;
            if request.pos_offset != 0 {
                return Err(MongrelKVError::Validation(format!(
                    "MHSP recurrent state requires pos_offset == 0, got {}",
                    request.pos_offset
                )));
            }
            if captured_token_origin != 0 {
                return Err(MongrelKVError::Validation(format!(
                    "MHSP recurrent state requires captured_token_origin == 0, got {captured_token_origin}"
                )));
            }
            if page.header.has_mtp != 0 || !page.last_h_nextn.is_empty() {
                return Err(MongrelKVError::UnsupportedArchitecture(
                    "MHSP page carries MTP next-n recurrent state which uzu-engine does not support".to_string(),
                ));
            }
            if !page.ple_conv.is_empty() {
                return Err(MongrelKVError::UnsupportedArchitecture(
                    "MHSP page carries stateful PLE causal-conv state which uzu-engine does not support".to_string(),
                ));
            }
            if page.layers.iter().any(|layer| layer.indexer.is_some()) {
                return Err(MongrelKVError::UnsupportedArchitecture(
                    "MHSP page carries Qwen4 sparse-attention indexer ring state which uzu-engine does not yet hydrate"
                        .to_string(),
                ));
            }
            let n_tokens = page.envelope.n_pos;
            if n_tokens == 0 {
                return Err(MongrelKVError::Validation("MHSP page has n_pos == 0".to_string()));
            }
            page.recurrent_quant()?;
            let isolation_salt = try_compute_prefix_cache_isolation_salt(
                request.tenant_id.as_deref().unwrap_or(""),
                &[page_sha256.as_str()],
                effective_sys_prompt,
                effective_base_fp,
                0,
            )?;
            Ok(VerifiedMongrelKVPage {
                format,
                page_sha256,
                isolation_salt,
                pos_offset: 0,
                captured_token_origin,
                n_tokens,
                rope_base,
                rope_dim,
                rope_style,
                swa_unpopulated_policy: config.swa_unpopulated_policy,
                manifest,
                payload: VerifiedMongrelKVPayload::Mhsp(page),
            })
        },
        PageFormat::Chsp => {
            // Decode and verify security first so corrupt/tampered CHSP blobs report
            // exact validation/security errors; valid CHSP pages fail closed cleanly.
            let page = CascadeStatePage::decode(blob)?;
            verify_page_security(
                blob,
                effective_policy,
                manifest.as_ref(),
                raw_sidecar,
                None,
                Some(&page.envelope),
                request.system_prompt_sha256.as_deref(),
                request.base_fingerprint.as_deref(),
            )?;
            if request.pos_offset != 0 || captured_token_origin != 0 {
                return Err(MongrelKVError::Validation(format!(
                    "CHSP recurrent state requires pos_offset == 0 and captured_token_origin == 0, got pos_offset={}, captured_token_origin={captured_token_origin}",
                    request.pos_offset
                )));
            }
            Err(MongrelKVError::UnsupportedArchitecture(
                "CHSP (Cascade 3 Mamba-2 hybrid) is not supported by uzu-engine: no Mamba-2 SSM mixer exists"
                    .to_string(),
            ))
        },
    }
}

/// Transpose an `MHSP` GDN `conv_state` from canonical wire layout
/// `[dconv - 1, conv_dim]` (`tap * conv_dim + ch`) into `uzu-engine`'s
/// `DeltaNetState` layout `[conv_dim, dconv - 1]` (`ch * (dconv - 1) + tap`).
pub fn transpose_mhsp_conv_state(
    conv_taps_major: &[f32],
    taps: usize,
    conv_dim: usize,
) -> Result<Vec<f32>, MongrelKVError> {
    let expected = taps
        .checked_mul(conv_dim)
        .ok_or_else(|| MongrelKVError::Validation("MHSP conv_state dimension overflow".to_string()))?;
    if conv_taps_major.len() != expected {
        return Err(MongrelKVError::GeometryMismatch(format!(
            "MHSP conv_state len {} != taps({taps}) * conv_dim({conv_dim}) ({expected})",
            conv_taps_major.len()
        )));
    }
    let mut out = vec![0.0f32; expected];
    for tap in 0..taps {
        let src_row = &conv_taps_major[tap * conv_dim..(tap + 1) * conv_dim];
        for (ch, &val) in src_row.iter().enumerate() {
            if !val.is_finite() {
                return Err(MongrelKVError::Validation(format!(
                    "MHSP conv_state contains non-finite value at tap={tap}, ch={ch}"
                )));
            }
            out[ch * taps + tap] = val;
        }
    }
    Ok(out)
}

/// Pack separate `[n_tokens, n_kv_heads, head_dim]` K and V FP32 slices into
/// token-major interleaved `[n_tokens, 2 * n_kv_heads * head_dim]` rows expected
/// by passthrough `AttentionPrepareKernel` (`num_q_heads = 0`, `has_queries = false`,
/// `append_kv = true`, `rope_kind = RoPEKind::None`).
pub fn pack_kv_for_prepare_kernel(
    k_f32: &[f32],
    v_f32: &[f32],
    n_tokens: usize,
    n_kv_heads: usize,
    head_dim: usize,
) -> Result<Vec<f32>, MongrelKVError> {
    let token_kv_elems = n_kv_heads
        .checked_mul(head_dim)
        .ok_or_else(|| MongrelKVError::Validation("KV element count overflow".to_string()))?;
    let expected = n_tokens
        .checked_mul(token_kv_elems)
        .ok_or_else(|| MongrelKVError::Validation("KV tensor size overflow".to_string()))?;
    if k_f32.len() != expected || v_f32.len() != expected {
        return Err(MongrelKVError::GeometryMismatch(format!(
            "K/V length mismatch: got K={}, V={}, expected {expected}",
            k_f32.len(),
            v_f32.len()
        )));
    }
    if k_f32.iter().any(|x| !x.is_finite()) || v_f32.iter().any(|x| !x.is_finite()) {
        return Err(MongrelKVError::Validation("KV tensor contains non-finite FP32 value".to_string()));
    }
    let row_stride = token_kv_elems
        .checked_mul(2)
        .ok_or_else(|| MongrelKVError::Validation("KV row stride overflow".to_string()))?;
    let mut packed = vec![0.0f32; n_tokens * row_stride];
    for t in 0..n_tokens {
        let k_src = &k_f32[t * token_kv_elems..(t + 1) * token_kv_elems];
        let v_src = &v_f32[t * token_kv_elems..(t + 1) * token_kv_elems];
        let dst = &mut packed[t * row_stride..(t + 1) * row_stride];
        dst[..token_kv_elems].copy_from_slice(k_src);
        dst[token_kv_elems..].copy_from_slice(v_src);
    }
    Ok(packed)
}

fn validate_inv_freq_rebase_params(
    layer_id: u32,
    head_dim: usize,
    layer_rope_dim: usize,
    requested_rope_dim: Option<usize>,
    inv_freqs_len: usize,
    rope_style: RopeStyle,
) -> Result<usize, MongrelKVError> {
    if layer_rope_dim == 0
        || layer_rope_dim > head_dim
        || !layer_rope_dim.is_multiple_of(2)
        || inv_freqs_len != layer_rope_dim / 2
    {
        return Err(MongrelKVError::GeometryMismatch(format!(
            "invalid layer {layer_id} RoPE geometry: head_dim={head_dim}, rope_dim={layer_rope_dim}, inv_freqs={inv_freqs_len}"
        )));
    }
    match rope_style {
        RopeStyle::NeoX | RopeStyle::Norm => {
            if let Some(req_dim) = requested_rope_dim
                && req_dim != layer_rope_dim
            {
                return Err(MongrelKVError::GeometryMismatch(format!(
                    "layer {layer_id} requested rope_dim ({req_dim}) != model layer rope_dim ({layer_rope_dim})"
                )));
            }
            Ok(layer_rope_dim)
        },
        RopeStyle::Gemma4Proportional => {
            if layer_rope_dim != head_dim {
                return Err(MongrelKVError::Validation(format!(
                    "layer {layer_id} Gemma4Proportional rebasing requires layer rope_dim ({layer_rope_dim}) == head_dim ({head_dim}) or explicit rope_base"
                )));
            }
            let eff_rope_dim = requested_rope_dim.unwrap_or(head_dim);
            if eff_rope_dim == 0 || eff_rope_dim > head_dim || !eff_rope_dim.is_multiple_of(2) {
                return Err(MongrelKVError::Validation(format!(
                    "layer {layer_id} invalid Gemma4Proportional rope_dim={eff_rope_dim} for head_dim={head_dim}"
                )));
            }
            Ok(eff_rope_dim)
        },
    }
}

fn rebase_keys_with_inv_freqs(
    layer_id: u32,
    keys: &mut [f32],
    head_dim: usize,
    layer_rope_dim: usize,
    requested_rope_dim: Option<usize>,
    inv_freqs: &[f32],
    delta_pos: i128,
    rope_style: RopeStyle,
) -> Result<(), MongrelKVError> {
    if delta_pos == 0 {
        return Ok(());
    }
    let eff_rope_dim = validate_inv_freq_rebase_params(
        layer_id,
        head_dim,
        layer_rope_dim,
        requested_rope_dim,
        inv_freqs.len(),
        rope_style,
    )?;
    let n_pairs = eff_rope_dim / 2;
    let dp = delta_pos as f64;
    let mut cos_sin = Vec::with_capacity(n_pairs);
    for &freq in &inv_freqs[..n_pairs] {
        if !freq.is_finite() {
            return Err(MongrelKVError::Validation("layer RoPE inverse frequency is non-finite".to_string()));
        }
        let (s, c) = (dp * f64::from(freq)).sin_cos();
        cos_sin.push((c, s));
    }
    let half_head = head_dim / 2;
    for key in keys.chunks_exact_mut(head_dim) {
        for (j, &(c, s)) in cos_sin.iter().enumerate() {
            let (idx0, idx1) = match rope_style {
                RopeStyle::NeoX => (j, j + n_pairs),
                RopeStyle::Norm => (2 * j, 2 * j + 1),
                RopeStyle::Gemma4Proportional => (j, j + half_head),
            };
            let x0 = f64::from(key[idx0]);
            let x1 = f64::from(key[idx1]);
            let y0 = (x0 * c - x1 * s) as f32;
            let y1 = (x0 * s + x1 * c) as f32;
            if !y0.is_finite() || !y1.is_finite() {
                return Err(MongrelKVError::Validation("RoPE rebase produced non-finite key value".to_string()));
            }
            key[idx0] = y0;
            key[idx1] = y1;
        }
    }
    Ok(())
}

/// Encode backend-agnostic passthrough KV quantization (`RoPEKind::None`,
/// `has_queries = false`, `append_kv = true`, `norm = None`) into an
/// [`AttentionState`] starting at `kv_token_offset`.
///
/// Runs the exact backend-native sign-flip, Walsh-Hadamard transform, INT8
/// symmetric quantization, `V_CODE_BIAS = 128`, and opaque layout packing on
/// CPU, Metal, Vulkan, and WebGPU.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_passthrough_kv_hydrate<B: Backend>(
    context: &B::Context,
    state: &mut AttentionState<B>,
    packed_kv_f32: &[f32],
    n_tokens: u32,
    kv_token_offset: u32,
    num_kv_heads: u32,
    head_dim: u32,
    layout: KVLayout,
    command_buffer: &mut B::Encoder,
) -> Result<(), MongrelKVError> {
    if n_tokens == 0 {
        return Ok(());
    }
    let row_stride = 2u32
        .checked_mul(num_kv_heads)
        .and_then(|v| v.checked_mul(head_dim))
        .ok_or_else(|| MongrelKVError::Validation("KV row stride overflow".to_string()))?;
    let expected = (n_tokens as usize)
        .checked_mul(row_stride as usize)
        .ok_or_else(|| MongrelKVError::Validation("packed KV length overflow".to_string()))?;
    if packed_kv_f32.len() != expected {
        return Err(MongrelKVError::GeometryMismatch(format!(
            "packed KV length {} != expected {expected}",
            packed_kv_f32.len()
        )));
    }

    let prepare_kernel = <B::Kernels as Kernels<B>>::AttentionPrepareKernel::new(
        context,
        DataType::F32,
        head_dim,
        RoPEKind::None,
        0,
        None,
        num_kv_heads,
        layout.backend_opaque_layout,
        true,
        false,
        false,
        false,
        false,
        false,
        0,
        false,
        false,
        None,
        None,
        None,
        None,
        None,
        false,
        None,
        None,
    )
    .map_err(|err| MongrelKVError::Backend(format!("failed to create passthrough AttentionPrepareKernel: {err:?}")))?;

    let chunk_cap = ATTENTION_SUFFIX_CAPACITY as usize;
    let total_tokens = n_tokens as usize;
    let row_stride_usize = row_stride as usize;
    for chunk_start in (0..total_tokens).step_by(chunk_cap) {
        let chunk_len = (total_tokens - chunk_start).min(chunk_cap);
        let slice = &packed_kv_f32[chunk_start * row_stride_usize..(chunk_start + chunk_len) * row_stride_usize];
        let qkv_buf = command_buffer
            .allocate_constant_from_slice(slice)
            .map_err(|err| MongrelKVError::Backend(format!("failed to stage KV upload buffer: {err:?}")))?;
        prepare_kernel.encode(
            &qkv_buf,
            None::<&mut B::ScratchBuffer>,
            None::<&mut B::ScratchBuffer>,
            Some(state.kv.k_codes.as_mut()),
            Some(state.kv.k_scales.as_mut()),
            Some(state.kv.v_codes.as_mut()),
            Some(state.kv.v_scales.as_mut()),
            None::<&B::GlobalGpuBuffer>,
            None::<&B::GlobalGpuBuffer>,
            None::<&B::GlobalGpuBuffer>,
            None::<&B::GlobalGpuBuffer>,
            None::<&B::GlobalGpuBuffer>,
            None::<&mut B::GlobalGpuBuffer>,
            QKVNormParams::default(),
            0,
            None,
            None,
            None,
            kv_token_offset + chunk_start as u32,
            row_stride,
            chunk_len as u32,
            None,
            None,
            None::<&B::GlobalGpuBuffer>,
            None::<&mut B::GlobalGpuBuffer>,
            None::<&B::GlobalGpuBuffer>,
            None::<&mut B::ScratchBuffer>,
            command_buffer,
        );
    }

    Ok(())
}

struct StagedAttentionLayer {
    layer_id: u32,
    state_id: usize,
    num_kv_heads: u32,
    head_dim: u32,
    layout: KVLayout,
    packed_kv_f32: Vec<f32>,
}

struct StagedDeltaNetLayer {
    layer_id: u32,
    state_id: usize,
    conv_state_cd: Vec<f32>,
    ssm_state_nv_dv_dk: Vec<f32>,
}

struct StagedHydration {
    pos_offset: u32,
    n_tokens: u32,
    delta_pos: i128,
    attention_layers: Vec<StagedAttentionLayer>,
    skipped_swa_layers: Vec<(u32, usize)>,
    deltanet_layers: Vec<StagedDeltaNetLayer>,
}

fn validate_transformer_layout<B: Backend>(
    transformer: &Transformer<B>,
    max_context_length: Option<u32>,
    pos_offset: u32,
    n_tokens: u32,
) -> Result<Vec<Option<usize>>, MongrelKVError> {
    let Some(owned_map) = transformer.owned_layer_state_map() else {
        return Err(MongrelKVError::UnsupportedArchitecture(
            "looped transformer schedules are not supported for MongrelKV hydration".to_string(),
        ));
    };
    let final_context = pos_offset
        .checked_add(n_tokens)
        .ok_or_else(|| MongrelKVError::Validation("pos_offset + n_tokens overflow".to_string()))?;
    if let Some(limit) = max_context_length
        && final_context > limit
    {
        return Err(MongrelKVError::ContextLengthExceeded {
            required: final_context,
            limit,
        });
    }
    for (idx, layer) in transformer.layers().iter().enumerate() {
        if layer.has_output_conv() {
            return Err(MongrelKVError::UnsupportedArchitecture(format!(
                "layer {idx} has stateful output convolution, unsupported for MongrelKV hydration"
            )));
        }
        if layer.has_stateful_stream_ops() {
            return Err(MongrelKVError::UnsupportedArchitecture(format!(
                "layer {idx} has stateful stream ops (e.g. n-gram injection), unsupported for MongrelKV hydration"
            )));
        }
    }
    Ok(owned_map)
}

fn validate_transformer_common<B: Backend>(
    transformer: &Transformer<B>,
    state: &TransformerState<B>,
    max_context_length: Option<u32>,
    pos_offset: u32,
    n_tokens: u32,
) -> Result<Vec<Option<usize>>, MongrelKVError> {
    let owned_map = validate_transformer_layout(transformer, max_context_length, pos_offset, n_tokens)?;
    if state.context_length() != pos_offset {
        return Err(MongrelKVError::PositionOffsetMismatch {
            expected_pos_offset: pos_offset,
            actual_context_length: state.context_length(),
        });
    }
    for (idx, stream_ops) in state.stream_ops().iter().enumerate() {
        if stream_ops.has_stateful_ops() {
            return Err(MongrelKVError::UnsupportedArchitecture(format!(
                "layer {idx} has stateful stream ops (e.g. n-gram injection), unsupported for MongrelKV hydration"
            )));
        }
    }
    Ok(owned_map)
}

fn validate_delta_pos_rope<B: Backend>(
    layer_id: u32,
    page_layer_is_global: bool,
    attention: &Attention<B>,
    verified: &VerifiedMongrelKVPage,
    delta_pos: i128,
) -> Result<(), MongrelKVError> {
    if delta_pos == 0 {
        return Ok(());
    }
    if !page_layer_is_global || attention.ring_capacity().is_some() {
        return Err(MongrelKVError::Validation(format!(
            "layer {layer_id} is a local/sliding-window layer: non-zero delta_pos={delta_pos} is forbidden by spec/MKKV-v2.md §6"
        )));
    }
    let head_dim_usize = attention.head_dim() as usize;
    if let Some(rope) = attention.rope() {
        if (rope.scale - 1.0).abs() > 1e-6 {
            return Err(MongrelKVError::Validation(format!(
                "layer {layer_id} uses YaRN/LongRoPE attention scale ({}) != 1.0, unsupported with non-zero delta_pos={delta_pos}",
                rope.scale
            )));
        }
        if rope.axes != RoPEAxes::Sequential {
            return Err(MongrelKVError::Validation(format!(
                "layer {layer_id} uses non-sequential RoPE axes ({:?}), unsupported with non-zero delta_pos={delta_pos}",
                rope.axes
            )));
        }
    }
    if let Some(rope_base) = verified.rope_base {
        let rope_dim = verified.rope_dim.or_else(|| attention.rope().map(|r| r.dim as usize)).unwrap_or(head_dim_usize);
        let _ = PartialRopeDeltaTable::new_with_options(
            delta_pos,
            head_dim_usize,
            rope_dim,
            rope_base,
            verified.rope_style,
            1.0,
            None,
        )?;
    } else if let Some(rope) = attention.rope() {
        let _ = validate_inv_freq_rebase_params(
            layer_id,
            head_dim_usize,
            rope.dim as usize,
            verified.rope_dim,
            rope.inverse_frequencies_cpu().len(),
            verified.rope_style,
        )?;
    } else {
        return Err(MongrelKVError::Validation(format!(
            "layer {layer_id} requires RoPE rebasing (delta_pos={delta_pos}) but has neither layer RoPE nor configured rope_base"
        )));
    }
    Ok(())
}

/// Pure read-only validation of model/layer/geometry/context/RoPE compatibility
/// against `transformer` without requiring mutable state (used for HTTP 400
/// pre-flight checks before committing HTTP 200).
pub fn validate_verified_against_transformer<B: Backend>(
    transformer: &Transformer<B>,
    has_per_layer_embedding: bool,
    max_context_length: Option<u32>,
    verified: &VerifiedMongrelKVPage,
) -> Result<(), MongrelKVError> {
    match &verified.payload {
        VerifiedMongrelKVPayload::Mkkv(page) => {
            let pos_offset = verified.pos_offset;
            let n_tokens = page.n_tokens;
            let owned_map = validate_transformer_layout(transformer, max_context_length, pos_offset, n_tokens)?;
            let final_context = pos_offset + n_tokens;
            let delta_pos = i128::from(pos_offset) - i128::from(verified.captured_token_origin);
            let mut page_layers = BTreeMap::new();
            for layer in &page.layers {
                let lid = u32::from(layer.layer_id);
                if page_layers.insert(lid, layer).is_some() {
                    return Err(MongrelKVError::Validation(format!("duplicate MKKV layer_id {lid}")));
                }
            }
            let layers = transformer.layers();
            let mut matched_page_layers = BTreeSet::new();
            for (layer_idx, state_id_opt) in owned_map.iter().enumerate() {
                let layer_id = layer_idx as u32;
                if state_id_opt.is_none() {
                    if page_layers.contains_key(&layer_id) {
                        return Err(MongrelKVError::GeometryMismatch(format!(
                            "MKKV page targets layer {layer_id}, which shares KV cache with another layer"
                        )));
                    }
                    continue;
                }
                let mixer = layers[layer_idx].mixer.as_ref();
                if let Some(page_layer) = page_layers.get(&layer_id) {
                    let Some(attention) = (mixer as &dyn Any).downcast_ref::<Attention<B>>() else {
                        return Err(MongrelKVError::GeometryMismatch(format!(
                            "MKKV page targets layer {layer_id}, which is not an Attention mixer"
                        )));
                    };
                    if attention.has_indexer() {
                        return Err(MongrelKVError::UnsupportedArchitecture(format!(
                            "layer {layer_id} uses SparseAttention indexer which MKKV cannot populate"
                        )));
                    }
                    if attention.has_stacked() {
                        return Err(MongrelKVError::UnsupportedArchitecture(format!(
                            "layer {layer_id} uses stacked KV convolutions which MKKV cannot populate"
                        )));
                    }
                    let is_model_global = attention.ring_capacity().is_none();
                    if page_layer.is_global != is_model_global {
                        return Err(MongrelKVError::GeometryMismatch(format!(
                            "MKKV layer {layer_id} global flag ({}) disagrees with model layer globalness ({is_model_global})",
                            page_layer.is_global
                        )));
                    }
                    let Some(model_kv_heads) = attention.num_kv_heads() else {
                        return Err(MongrelKVError::GeometryMismatch(format!(
                            "layer {layer_id} does not own KV heads"
                        )));
                    };
                    if model_kv_heads != u32::from(page.n_kv_heads) {
                        return Err(MongrelKVError::GeometryMismatch(format!(
                            "layer {layer_id} n_kv_heads mismatch: model={model_kv_heads}, page={}",
                            page.n_kv_heads
                        )));
                    }
                    if attention.head_dim() != u32::from(page_layer.head_dim) {
                        return Err(MongrelKVError::GeometryMismatch(format!(
                            "layer {layer_id} head_dim mismatch: model={}, page={}",
                            attention.head_dim(),
                            page_layer.head_dim
                        )));
                    }
                    if let Some(rope) = attention.rope()
                        && final_context > rope.max_sequence_length
                    {
                        return Err(MongrelKVError::ContextLengthExceeded {
                            required: final_context,
                            limit: rope.max_sequence_length,
                        });
                    }
                    if let Some(cap) = attention.ring_capacity()
                        && final_context > cap
                    {
                        return Err(MongrelKVError::ContextLengthExceeded {
                            required: final_context,
                            limit: cap,
                        });
                    }
                    validate_delta_pos_rope(layer_id, page_layer.is_global, attention, verified, delta_pos)?;
                    matched_page_layers.insert(layer_id);
                } else {
                    let Some(attention) = (mixer as &dyn Any).downcast_ref::<Attention<B>>() else {
                        return Err(MongrelKVError::UnsupportedArchitecture(format!(
                            "MKKV page omits non-Attention recurrent layer {layer_id}"
                        )));
                    };
                    let Some(ring_cap) = attention.ring_capacity() else {
                        return Err(MongrelKVError::GeometryMismatch(format!(
                            "MKKV page omits global (non-SWA) Attention layer {layer_id}"
                        )));
                    };
                    if verified.swa_unpopulated_policy == SwaUnpopulatedPolicy::Reject {
                        return Err(MongrelKVError::GeometryMismatch(format!(
                            "SwaUnpopulatedPolicy::Reject forbids unpopulated SWA layer {layer_id}"
                        )));
                    }
                    if attention.has_indexer() {
                        return Err(MongrelKVError::UnsupportedArchitecture(format!(
                            "unpopulated SWA layer {layer_id} has indexer state"
                        )));
                    }
                    if attention.has_stacked() {
                        return Err(MongrelKVError::UnsupportedArchitecture(format!(
                            "unpopulated SWA layer {layer_id} has stacked KV convolution state"
                        )));
                    }
                    if let Some(rope) = attention.rope()
                        && final_context > rope.max_sequence_length
                    {
                        return Err(MongrelKVError::ContextLengthExceeded {
                            required: final_context,
                            limit: rope.max_sequence_length,
                        });
                    }
                    if pos_offset > 0 && n_tokens < ring_cap {
                        return Err(MongrelKVError::Validation(format!(
                            "unpopulated SWA layer {layer_id} with pos_offset={pos_offset} > 0 and n_tokens={n_tokens} < ring_capacity={ring_cap} cannot preserve exact sliding-window eviction distance"
                        )));
                    }
                }
            }
            for &lid in page_layers.keys() {
                if !matched_page_layers.contains(&lid) {
                    return Err(MongrelKVError::GeometryMismatch(format!(
                        "MKKV page layer_id {lid} exceeds model layer count {}",
                        layers.len()
                    )));
                }
            }
            Ok(())
        },
        VerifiedMongrelKVPayload::Mhsp(page) => {
            if has_per_layer_embedding {
                return Err(MongrelKVError::UnsupportedArchitecture(
                    "MHSP hydration is not supported on decoders with per-layer embeddings".to_string(),
                ));
            }
            let n_tokens = page.envelope.n_pos;
            let owned_map = validate_transformer_layout(transformer, max_context_length, 0, n_tokens)?;
            let layers = transformer.layers();
            if page.header.n_layers as usize != layers.len() {
                return Err(MongrelKVError::GeometryMismatch(format!(
                    "MHSP header n_layers ({}) != model layers ({})",
                    page.header.n_layers,
                    layers.len()
                )));
            }
            let expected_gdn_c = page.header.gdn_c()? as u32;
            if page.header.vocab > 0 {
                let vocab_i64 = i64::from(page.header.vocab);
                for &tok in &page.tok_hist {
                    if i64::from(tok) < 0 || i64::from(tok) >= vocab_i64 {
                        return Err(MongrelKVError::Validation(format!(
                            "MHSP tok_hist token id {tok} out of [0, {}) bounds",
                            page.header.vocab
                        )));
                    }
                }
            }
            let mut seen_layers = BTreeSet::new();
            let mut seen_qsa = 0u32;
            let mut seen_gdn = 0u32;
            for layer_state in &page.layers {
                let row = &layer_state.row;
                let layer_idx = usize::from(row.layer_id);
                if layer_idx >= layers.len() {
                    return Err(MongrelKVError::GeometryMismatch(format!(
                        "MHSP layer_id {} out of bounds for {} model layers",
                        row.layer_id,
                        layers.len()
                    )));
                }
                if !seen_layers.insert(row.layer_id) {
                    return Err(MongrelKVError::Validation(format!("duplicate MHSP layer_id {}", row.layer_id)));
                }
                if owned_map[layer_idx].is_none() {
                    return Err(MongrelKVError::GeometryMismatch(format!(
                        "MHSP layer {} targets a KV-sharing layer",
                        row.layer_id
                    )));
                }
                let mixer = layers[layer_idx].mixer.as_ref();
                match row.layer_type {
                    MHSP_LAYER_TYPE_GDN => {
                        let Some(gdn) = layer_state.gdn.as_ref() else {
                            return Err(MongrelKVError::Validation(format!(
                                "MHSP GDN layer {} is missing GDN state payload",
                                row.layer_id
                            )));
                        };
                        if gdn.conv_state.is_none() || gdn.state.is_none() {
                            return Err(MongrelKVError::Validation(format!(
                                "MHSP GDN layer {} is missing required conv_state or recurrent state (partial GDN state rejected fail-closed)",
                                row.layer_id
                            )));
                        }
                        let Some(delta_net) = (mixer as &dyn Any).downcast_ref::<DeltaNet<B>>() else {
                            return Err(MongrelKVError::GeometryMismatch(format!(
                                "MHSP layer {} is GDN but model layer is not DeltaNet",
                                row.layer_id
                            )));
                        };
                        if delta_net.num_groups() != page.header.gdn_nk
                            || delta_net.num_heads() != page.header.gdn_nv
                            || delta_net.head_dim() != page.header.gdn_dk
                            || delta_net.value_head_dim() != page.header.gdn_dv
                            || delta_net.kernel_size() != page.header.gdn_dconv
                            || delta_net.conv_dim() != expected_gdn_c
                        {
                            return Err(MongrelKVError::GeometryMismatch(format!(
                                "MHSP GDN layer {} geometry mismatch: model=(nk={},nv={},dk={},dv={},dconv={},c={}), page=(nk={},nv={},dk={},dv={},dconv={},c={})",
                                row.layer_id,
                                delta_net.num_groups(),
                                delta_net.num_heads(),
                                delta_net.head_dim(),
                                delta_net.value_head_dim(),
                                delta_net.kernel_size(),
                                delta_net.conv_dim(),
                                page.header.gdn_nk,
                                page.header.gdn_nv,
                                page.header.gdn_dk,
                                page.header.gdn_dv,
                                page.header.gdn_dconv,
                                expected_gdn_c,
                            )));
                        }
                        seen_gdn += 1;
                    },
                    MHSP_LAYER_TYPE_QSA => {
                        if layer_state.indexer.is_some() {
                            return Err(MongrelKVError::UnsupportedArchitecture(format!(
                                "MHSP QSA layer {} carries indexer state which uzu-engine does not yet hydrate",
                                row.layer_id
                            )));
                        }
                        if layer_state.k_bytes.is_none() || layer_state.v_bytes.is_none() {
                            return Err(MongrelKVError::Validation(format!(
                                "MHSP QSA layer {} is missing required K/V bytes",
                                row.layer_id
                            )));
                        }
                        let Some(attention) = (mixer as &dyn Any).downcast_ref::<Attention<B>>() else {
                            return Err(MongrelKVError::GeometryMismatch(format!(
                                "MHSP layer {} is QSA but model layer is not Attention",
                                row.layer_id
                            )));
                        };
                        if attention.has_indexer() {
                            return Err(MongrelKVError::UnsupportedArchitecture(format!(
                                "model layer {} uses SparseAttention indexer without hydrated indexer state",
                                row.layer_id
                            )));
                        }
                        if attention.has_stacked() {
                            return Err(MongrelKVError::UnsupportedArchitecture(format!(
                                "model layer {} uses stacked KV convolutions unsupported for MHSP hydration",
                                row.layer_id
                            )));
                        }
                        if attention.ring_capacity().is_some() {
                            return Err(MongrelKVError::GeometryMismatch(format!(
                                "MHSP QSA layer {} targets a sliding-window layer",
                                row.layer_id
                            )));
                        }
                        if attention.num_kv_heads() != Some(page.header.n_kv_heads)
                            || attention.head_dim() != page.header.head_dim
                        {
                            return Err(MongrelKVError::GeometryMismatch(format!(
                                "MHSP QSA layer {} KV geometry mismatch: model=({:?}, {}), page=({}, {})",
                                row.layer_id,
                                attention.num_kv_heads(),
                                attention.head_dim(),
                                page.header.n_kv_heads,
                                page.header.head_dim,
                            )));
                        }
                        if let Some(rope) = attention.rope()
                            && n_tokens > rope.max_sequence_length
                        {
                            return Err(MongrelKVError::ContextLengthExceeded {
                                required: n_tokens,
                                limit: rope.max_sequence_length,
                            });
                        }
                        seen_qsa += 1;
                    },
                    other_type => {
                        return Err(MongrelKVError::UnsupportedArchitecture(format!(
                            "unsupported MHSP layer type {other_type} at layer {}",
                            row.layer_id
                        )));
                    },
                }
            }
            if seen_layers.len() != layers.len() || seen_qsa != page.header.n_qsa || seen_gdn != page.header.n_gdn {
                return Err(MongrelKVError::GeometryMismatch(format!(
                    "MHSP layer counts (total={}, qsa={seen_qsa}, gdn={seen_gdn}) disagree with model/header (total={}, qsa={}, gdn={})",
                    seen_layers.len(),
                    layers.len(),
                    page.header.n_qsa,
                    page.header.n_gdn
                )));
            }
            Ok(())
        },
    }
}

fn stage_mkkv_hydration<B: Backend>(
    transformer: &Transformer<B>,
    state: &TransformerState<B>,
    max_context_length: Option<u32>,
    verified: &VerifiedMongrelKVPage,
    page: &MkkvPage,
) -> Result<StagedHydration, MongrelKVError> {
    let pos_offset = verified.pos_offset;
    let n_tokens = page.n_tokens;
    let owned_map = validate_transformer_common(transformer, state, max_context_length, pos_offset, n_tokens)?;
    let final_context = pos_offset + n_tokens;
    let delta_pos = i128::from(pos_offset) - i128::from(verified.captured_token_origin);

    let mut page_layers = BTreeMap::new();
    for layer in &page.layers {
        let lid = u32::from(layer.layer_id);
        if page_layers.insert(lid, layer).is_some() {
            return Err(MongrelKVError::Validation(format!("duplicate MKKV layer_id {lid}")));
        }
    }

    let layers = transformer.layers();
    let states = state.states();
    let mut staged_attention = Vec::with_capacity(page.layers.len());
    let mut skipped_swa = Vec::new();
    let mut matched_page_layers = BTreeSet::new();

    for (layer_idx, state_id_opt) in owned_map.iter().enumerate() {
        let Some(state_id) = *state_id_opt else {
            // KV-sharing layer: fails closed if the page directly targets a shared layer.
            if page_layers.contains_key(&(layer_idx as u32)) {
                return Err(MongrelKVError::GeometryMismatch(format!(
                    "MKKV page targets layer {layer_idx}, which shares KV cache with another layer"
                )));
            }
            continue;
        };
        let layer_id = layer_idx as u32;
        let mixer = layers[layer_idx].mixer.as_ref();
        let mixer_state = states[state_id].mixer.as_ref();

        if let Some(page_layer) = page_layers.get(&layer_id) {
            let Some(attention) = (mixer as &dyn Any).downcast_ref::<Attention<B>>() else {
                return Err(MongrelKVError::GeometryMismatch(format!(
                    "MKKV page targets layer {layer_id}, which is not an Attention mixer"
                )));
            };
            let Some(attn_state) = (mixer_state as &dyn Any).downcast_ref::<AttentionState<B>>() else {
                return Err(MongrelKVError::GeometryMismatch(format!(
                    "layer {layer_id} state is not an AttentionState"
                )));
            };
            if attention.has_indexer() || attn_state.has_indexer() {
                return Err(MongrelKVError::UnsupportedArchitecture(format!(
                    "layer {layer_id} uses SparseAttention indexer which MKKV cannot populate"
                )));
            }
            if attention.has_stacked() || attn_state.has_stacked_conv() {
                return Err(MongrelKVError::UnsupportedArchitecture(format!(
                    "layer {layer_id} uses stacked KV convolutions which MKKV cannot populate"
                )));
            }
            let is_model_global = attention.ring_capacity().is_none();
            if page_layer.is_global != is_model_global {
                return Err(MongrelKVError::GeometryMismatch(format!(
                    "MKKV layer {layer_id} global flag ({}) disagrees with model layer globalness ({is_model_global})",
                    page_layer.is_global
                )));
            }
            let Some(model_kv_heads) = attention.num_kv_heads() else {
                return Err(MongrelKVError::GeometryMismatch(format!("layer {layer_id} does not own KV heads")));
            };
            if model_kv_heads != u32::from(page.n_kv_heads) {
                return Err(MongrelKVError::GeometryMismatch(format!(
                    "layer {layer_id} n_kv_heads mismatch: model={model_kv_heads}, page={}",
                    page.n_kv_heads
                )));
            }
            if attention.head_dim() != u32::from(page_layer.head_dim) {
                return Err(MongrelKVError::GeometryMismatch(format!(
                    "layer {layer_id} head_dim mismatch: model={}, page={}",
                    attention.head_dim(),
                    page_layer.head_dim
                )));
            }
            if let Some(rope) = attention.rope()
                && final_context > rope.max_sequence_length
            {
                return Err(MongrelKVError::ContextLengthExceeded {
                    required: final_context,
                    limit: rope.max_sequence_length,
                });
            }
            if let Some(cap) = attention.ring_capacity()
                && final_context > cap
            {
                return Err(MongrelKVError::ContextLengthExceeded {
                    required: final_context,
                    limit: cap,
                });
            }
            let cache = attn_state.cache();
            if cache.context_length() != pos_offset
                || cache.rope_position() != pos_offset
                || cache.unpopulated_prefix_len() != 0
            {
                return Err(MongrelKVError::PositionOffsetMismatch {
                    expected_pos_offset: pos_offset,
                    actual_context_length: cache.context_length(),
                });
            }

            validate_delta_pos_rope(layer_id, page_layer.is_global, attention, verified, delta_pos)?;

            let (mut k_f32, v_f32) =
                dequantize_mkkv_layer_to_f32(page_layer, page.quant, page.n_tokens, page.n_kv_heads)?;
            if delta_pos != 0 {
                let head_dim_usize = attention.head_dim() as usize;
                if let Some(rope_base) = verified.rope_base {
                    let rope_dim = verified
                        .rope_dim
                        .or_else(|| attention.rope().map(|r| r.dim as usize))
                        .unwrap_or(head_dim_usize);
                    let table = PartialRopeDeltaTable::new_with_options(
                        delta_pos,
                        head_dim_usize,
                        rope_dim,
                        rope_base,
                        verified.rope_style,
                        1.0,
                        None,
                    )?;
                    table.apply_batch_in_place(&mut k_f32)?;
                } else if let Some(rope) = attention.rope() {
                    rebase_keys_with_inv_freqs(
                        layer_id,
                        &mut k_f32,
                        head_dim_usize,
                        rope.dim as usize,
                        verified.rope_dim,
                        rope.inverse_frequencies_cpu(),
                        delta_pos,
                        verified.rope_style,
                    )?;
                }
            }

            let packed_kv_f32 = pack_kv_for_prepare_kernel(
                &k_f32,
                &v_f32,
                n_tokens as usize,
                model_kv_heads as usize,
                attention.head_dim() as usize,
            )?;
            staged_attention.push(StagedAttentionLayer {
                layer_id,
                state_id,
                num_kv_heads: model_kv_heads,
                head_dim: attention.head_dim(),
                layout: attention.kv_layout(),
                packed_kv_f32,
            });
            matched_page_layers.insert(layer_id);
        } else {
            // Unpopulated owned layer: ONLY sliding-window Attention layers may be skipped under CompactSkip.
            let Some(attention) = (mixer as &dyn Any).downcast_ref::<Attention<B>>() else {
                return Err(MongrelKVError::UnsupportedArchitecture(format!(
                    "MKKV page omits non-Attention recurrent layer {layer_id}"
                )));
            };
            let Some(attn_state) = (mixer_state as &dyn Any).downcast_ref::<AttentionState<B>>() else {
                return Err(MongrelKVError::GeometryMismatch(format!(
                    "layer {layer_id} state is not an AttentionState"
                )));
            };
            let Some(ring_cap) = attention.ring_capacity() else {
                return Err(MongrelKVError::GeometryMismatch(format!(
                    "MKKV page omits global (non-SWA) Attention layer {layer_id}"
                )));
            };
            if verified.swa_unpopulated_policy == SwaUnpopulatedPolicy::Reject {
                return Err(MongrelKVError::GeometryMismatch(format!(
                    "SwaUnpopulatedPolicy::Reject forbids unpopulated SWA layer {layer_id}"
                )));
            }
            if attention.has_indexer() || attn_state.has_indexer() {
                return Err(MongrelKVError::UnsupportedArchitecture(format!(
                    "unpopulated SWA layer {layer_id} has indexer state"
                )));
            }
            if attention.has_stacked() || attn_state.has_stacked_conv() {
                return Err(MongrelKVError::UnsupportedArchitecture(format!(
                    "unpopulated SWA layer {layer_id} has stacked KV convolution state"
                )));
            }
            if let Some(rope) = attention.rope()
                && final_context > rope.max_sequence_length
            {
                return Err(MongrelKVError::ContextLengthExceeded {
                    required: final_context,
                    limit: rope.max_sequence_length,
                });
            }
            if pos_offset > 0 && n_tokens < ring_cap {
                return Err(MongrelKVError::Validation(format!(
                    "unpopulated SWA layer {layer_id} with pos_offset={pos_offset} > 0 and n_tokens={n_tokens} < ring_capacity={ring_cap} cannot preserve exact sliding-window eviction distance"
                )));
            }
            let cache = attn_state.cache();
            if cache.context_length() != pos_offset
                || cache.rope_position() != pos_offset
                || cache.unpopulated_prefix_len() != 0
            {
                return Err(MongrelKVError::PositionOffsetMismatch {
                    expected_pos_offset: pos_offset,
                    actual_context_length: cache.context_length(),
                });
            }
            skipped_swa.push((layer_id, state_id));
        }
    }

    for &lid in page_layers.keys() {
        if !matched_page_layers.contains(&lid) {
            return Err(MongrelKVError::GeometryMismatch(format!(
                "MKKV page layer_id {lid} exceeds model layer count {}",
                layers.len()
            )));
        }
    }

    Ok(StagedHydration {
        pos_offset,
        n_tokens,
        delta_pos,
        attention_layers: staged_attention,
        skipped_swa_layers: skipped_swa,
        deltanet_layers: Vec::new(),
    })
}

fn stage_mhsp_hydration<B: Backend>(
    transformer: &Transformer<B>,
    state: &TransformerState<B>,
    has_per_layer_embedding: bool,
    max_context_length: Option<u32>,
    page: &Qwen4StatePage,
) -> Result<StagedHydration, MongrelKVError> {
    if has_per_layer_embedding {
        return Err(MongrelKVError::UnsupportedArchitecture(
            "MHSP hydration is not supported on decoders with per-layer embeddings".to_string(),
        ));
    }
    let n_tokens = page.envelope.n_pos;
    let owned_map = validate_transformer_common(transformer, state, max_context_length, 0, n_tokens)?;
    let layers = transformer.layers();
    let states = state.states();

    if page.header.n_layers as usize != layers.len() {
        return Err(MongrelKVError::GeometryMismatch(format!(
            "MHSP header n_layers ({}) != model layers ({})",
            page.header.n_layers,
            layers.len()
        )));
    }
    let expected_gdn_c = page.header.gdn_c()? as u32;
    let conv_taps =
        page.header
            .gdn_dconv
            .checked_sub(1)
            .ok_or_else(|| MongrelKVError::Validation("MHSP gdn_dconv must be >= 1".to_string()))? as usize;

    if page.header.vocab > 0 {
        let vocab_i64 = i64::from(page.header.vocab);
        for &tok in &page.tok_hist {
            if i64::from(tok) < 0 || i64::from(tok) >= vocab_i64 {
                return Err(MongrelKVError::Validation(format!(
                    "MHSP tok_hist token id {tok} out of [0, {}) bounds",
                    page.header.vocab
                )));
            }
        }
    }

    let mut staged_attention = Vec::new();
    let mut staged_deltanet = Vec::new();
    let mut seen_layers = BTreeSet::new();
    let mut seen_qsa = 0u32;
    let mut seen_gdn = 0u32;

    for layer_state in &page.layers {
        let row = &layer_state.row;
        let layer_idx = usize::from(row.layer_id);
        let layer_id_u32 = u32::from(row.layer_id);
        if layer_idx >= layers.len() {
            return Err(MongrelKVError::GeometryMismatch(format!(
                "MHSP layer_id {} out of bounds for {} model layers",
                row.layer_id,
                layers.len()
            )));
        }
        if !seen_layers.insert(row.layer_id) {
            return Err(MongrelKVError::Validation(format!("duplicate MHSP layer_id {}", row.layer_id)));
        }
        let Some(state_id) = owned_map[layer_idx] else {
            return Err(MongrelKVError::GeometryMismatch(format!(
                "MHSP layer {} targets a KV-sharing layer",
                row.layer_id
            )));
        };
        let mixer = layers[layer_idx].mixer.as_ref();
        let mixer_state = states[state_id].mixer.as_ref();

        match row.layer_type {
            MHSP_LAYER_TYPE_GDN => {
                let Some(gdn) = layer_state.gdn.as_ref() else {
                    return Err(MongrelKVError::Validation(format!(
                        "MHSP GDN layer {} is missing GDN state payload",
                        row.layer_id
                    )));
                };
                let (Some(conv_taps_major), Some(ssm_fp32)) = (gdn.conv_state.as_ref(), gdn.state.as_ref()) else {
                    return Err(MongrelKVError::Validation(format!(
                        "MHSP GDN layer {} is missing required conv_state or recurrent state (partial GDN state rejected fail-closed)",
                        row.layer_id
                    )));
                };
                let Some(delta_net) = (mixer as &dyn Any).downcast_ref::<DeltaNet<B>>() else {
                    return Err(MongrelKVError::GeometryMismatch(format!(
                        "MHSP layer {} is GDN but model layer is not DeltaNet",
                        row.layer_id
                    )));
                };
                let Some(delta_state) = (mixer_state as &dyn Any).downcast_ref::<DeltaNetState<B>>() else {
                    return Err(MongrelKVError::GeometryMismatch(format!(
                        "layer {} state is not DeltaNetState",
                        row.layer_id
                    )));
                };
                if delta_state.has_pending_suffix() {
                    return Err(MongrelKVError::Validation(format!(
                        "DeltaNet layer {} has an unaccepted suffix",
                        row.layer_id
                    )));
                }
                if delta_net.num_groups() != page.header.gdn_nk
                    || delta_net.num_heads() != page.header.gdn_nv
                    || delta_net.head_dim() != page.header.gdn_dk
                    || delta_net.value_head_dim() != page.header.gdn_dv
                    || delta_net.kernel_size() != page.header.gdn_dconv
                    || delta_net.conv_dim() != expected_gdn_c
                {
                    return Err(MongrelKVError::GeometryMismatch(format!(
                        "MHSP GDN layer {} geometry mismatch: model=(nk={},nv={},dk={},dv={},dconv={},c={}), \
                         page=(nk={},nv={},dk={},dv={},dconv={},c={})",
                        row.layer_id,
                        delta_net.num_groups(),
                        delta_net.num_heads(),
                        delta_net.head_dim(),
                        delta_net.value_head_dim(),
                        delta_net.kernel_size(),
                        delta_net.conv_dim(),
                        page.header.gdn_nk,
                        page.header.gdn_nv,
                        page.header.gdn_dk,
                        page.header.gdn_dv,
                        page.header.gdn_dconv,
                        expected_gdn_c,
                    )));
                }
                let conv_state_cd = transpose_mhsp_conv_state(conv_taps_major, conv_taps, expected_gdn_c as usize)?;
                if std::mem::size_of_val(conv_state_cd.as_slice()) != delta_state.conv_state_bytes() {
                    return Err(MongrelKVError::GeometryMismatch(format!(
                        "DeltaNet layer {} conv_state byte size mismatch",
                        row.layer_id
                    )));
                }
                if ssm_fp32.iter().any(|x| !x.is_finite()) {
                    return Err(MongrelKVError::Validation(format!(
                        "MHSP GDN layer {} recurrent state contains non-finite FP32 value",
                        row.layer_id
                    )));
                }
                if std::mem::size_of_val(ssm_fp32.as_slice()) != delta_state.ssm_state_bytes() {
                    return Err(MongrelKVError::GeometryMismatch(format!(
                        "DeltaNet layer {} ssm_state byte size mismatch: page={} bytes, state={} bytes",
                        row.layer_id,
                        std::mem::size_of_val(ssm_fp32.as_slice()),
                        delta_state.ssm_state_bytes(),
                    )));
                }
                staged_deltanet.push(StagedDeltaNetLayer {
                    layer_id: layer_id_u32,
                    state_id,
                    conv_state_cd,
                    ssm_state_nv_dv_dk: ssm_fp32.clone(),
                });
                seen_gdn += 1;
            },
            MHSP_LAYER_TYPE_QSA => {
                if layer_state.indexer.is_some() {
                    return Err(MongrelKVError::UnsupportedArchitecture(format!(
                        "MHSP QSA layer {} carries indexer state which uzu-engine does not yet hydrate",
                        row.layer_id
                    )));
                }
                let (Some(k_bytes), Some(v_bytes)) = (layer_state.k_bytes.as_ref(), layer_state.v_bytes.as_ref())
                else {
                    return Err(MongrelKVError::Validation(format!(
                        "MHSP QSA layer {} is missing required K/V bytes",
                        row.layer_id
                    )));
                };
                let Some(attention) = (mixer as &dyn Any).downcast_ref::<Attention<B>>() else {
                    return Err(MongrelKVError::GeometryMismatch(format!(
                        "MHSP layer {} is QSA but model layer is not Attention",
                        row.layer_id
                    )));
                };
                let Some(attn_state) = (mixer_state as &dyn Any).downcast_ref::<AttentionState<B>>() else {
                    return Err(MongrelKVError::GeometryMismatch(format!(
                        "layer {} state is not AttentionState",
                        row.layer_id
                    )));
                };
                if attention.has_indexer() || attn_state.has_indexer() {
                    return Err(MongrelKVError::UnsupportedArchitecture(format!(
                        "model layer {} uses SparseAttention indexer without hydrated indexer state",
                        row.layer_id
                    )));
                }
                if attention.has_stacked() || attn_state.has_stacked_conv() {
                    return Err(MongrelKVError::UnsupportedArchitecture(format!(
                        "model layer {} uses stacked KV convolutions unsupported for MHSP hydration",
                        row.layer_id
                    )));
                }
                if attention.ring_capacity().is_some() {
                    return Err(MongrelKVError::GeometryMismatch(format!(
                        "MHSP QSA layer {} targets a sliding-window layer",
                        row.layer_id
                    )));
                }
                if attention.num_kv_heads() != Some(page.header.n_kv_heads)
                    || attention.head_dim() != page.header.head_dim
                {
                    return Err(MongrelKVError::GeometryMismatch(format!(
                        "MHSP QSA layer {} KV geometry mismatch: model=({:?}, {}), page=({}, {})",
                        row.layer_id,
                        attention.num_kv_heads(),
                        attention.head_dim(),
                        page.header.n_kv_heads,
                        page.header.head_dim,
                    )));
                }
                if let Some(rope) = attention.rope()
                    && n_tokens > rope.max_sequence_length
                {
                    return Err(MongrelKVError::ContextLengthExceeded {
                        required: n_tokens,
                        limit: rope.max_sequence_length,
                    });
                }
                let cache = attn_state.cache();
                if cache.context_length() != 0 || cache.rope_position() != 0 || cache.unpopulated_prefix_len() != 0 {
                    return Err(MongrelKVError::PositionOffsetMismatch {
                        expected_pos_offset: 0,
                        actual_context_length: cache.context_length(),
                    });
                }
                let is_q8_0 = page.header.kv_type.is_q8_0();
                let k_f32 = dequantize_hybrid_kv_to_f32(
                    k_bytes,
                    is_q8_0,
                    n_tokens,
                    page.header.n_kv_heads,
                    page.header.head_dim,
                    "MHSP QSA K",
                )?;
                let v_f32 = dequantize_hybrid_kv_to_f32(
                    v_bytes,
                    is_q8_0,
                    n_tokens,
                    page.header.n_kv_heads,
                    page.header.head_dim,
                    "MHSP QSA V",
                )?;
                let packed_kv_f32 = pack_kv_for_prepare_kernel(
                    &k_f32,
                    &v_f32,
                    n_tokens as usize,
                    page.header.n_kv_heads as usize,
                    page.header.head_dim as usize,
                )?;
                staged_attention.push(StagedAttentionLayer {
                    layer_id: layer_id_u32,
                    state_id,
                    num_kv_heads: page.header.n_kv_heads,
                    head_dim: page.header.head_dim,
                    layout: attention.kv_layout(),
                    packed_kv_f32,
                });
                seen_qsa += 1;
            },
            other_type => {
                return Err(MongrelKVError::UnsupportedArchitecture(format!(
                    "unsupported MHSP layer type {other_type} at layer {}",
                    row.layer_id
                )));
            },
        }
    }

    if seen_layers.len() != layers.len() || seen_qsa != page.header.n_qsa || seen_gdn != page.header.n_gdn {
        return Err(MongrelKVError::GeometryMismatch(format!(
            "MHSP layer counts (total={}, qsa={seen_qsa}, gdn={seen_gdn}) disagree with model/header (total={}, qsa={}, gdn={})",
            seen_layers.len(),
            layers.len(),
            page.header.n_qsa,
            page.header.n_gdn
        )));
    }

    Ok(StagedHydration {
        pos_offset: 0,
        n_tokens,
        delta_pos: 0,
        attention_layers: staged_attention,
        skipped_swa_layers: Vec::new(),
        deltanet_layers: staged_deltanet,
    })
}

async fn commit_staged_hydration<B: Backend>(
    context: &B::Context,
    state: &mut TransformerState<B>,
    staged: StagedHydration,
    verified: &VerifiedMongrelKVPage,
) -> Result<MongrelKVHydrationReport, MongrelKVError> {
    // Phase 2a: ensure sparse KV backing pages are mapped for all populated attention layers
    // before encoding commands. Pass `suffix_length = 0` so pages with `n_tokens > 4096`
    // (`ATTENTION_SUFFIX_CAPACITY`) map the full prefix without tripping the suffix-capacity assert.
    let target_prefix_len = staged
        .pos_offset
        .checked_add(staged.n_tokens)
        .ok_or_else(|| MongrelKVError::Validation("pos_offset + n_tokens overflow".to_string()))?;
    for layer in &staged.attention_layers {
        let mixer_state = state.states_mut()[layer.state_id].mixer.as_mut();
        let attn_state =
            (mixer_state as &mut dyn Any).downcast_mut::<AttentionState<B>>().expect("validated AttentionState");
        attn_state.prepare(target_prefix_len, 0).map_err(|err| {
            MongrelKVError::Backend(format!("failed to prepare AttentionState sparse buffers: {err:?}"))
        })?;
    }

    // Phase 2b: encode all KV + DeltaNet uploads in one backend command buffer and wait.
    let mut command_buffer = context
        .create_command_buffer(Some("mongrelkv_hydrate"), None)
        .map_err(|err| MongrelKVError::Backend(format!("failed to create command buffer: {err:?}")))?;

    for layer in &staged.attention_layers {
        let mixer_state = state.states_mut()[layer.state_id].mixer.as_mut();
        let attn_state =
            (mixer_state as &mut dyn Any).downcast_mut::<AttentionState<B>>().expect("validated AttentionState");
        encode_passthrough_kv_hydrate(
            context,
            attn_state,
            &layer.packed_kv_f32,
            staged.n_tokens,
            staged.pos_offset,
            layer.num_kv_heads,
            layer.head_dim,
            layer.layout,
            &mut command_buffer,
        )?;
    }

    for layer in &staged.deltanet_layers {
        let mixer_state = state.states_mut()[layer.state_id].mixer.as_mut();
        let delta_state =
            (mixer_state as &mut dyn Any).downcast_mut::<DeltaNetState<B>>().expect("validated DeltaNetState");
        delta_state
            .encode_hydrate(&layer.conv_state_cd, &layer.ssm_state_nv_dv_dk, &mut command_buffer)
            .map_err(|err| MongrelKVError::Backend(format!("failed to encode DeltaNet hydration: {err:?}")))?;
    }

    command_buffer
        .end_encoding()
        .submit()
        .wait_until_completed()
        .await
        .map_err(|err| MongrelKVError::Backend(format!("MongrelKV hydration command buffer failed: {err:?}")))?;

    // Phase 2c: commit state cursors only AFTER backend execution completes cleanly.
    let mut populated_attention_layers = Vec::with_capacity(staged.attention_layers.len());
    for layer in &staged.attention_layers {
        let mixer_state = state.states_mut()[layer.state_id].mixer.as_mut();
        let attn_state =
            (mixer_state as &mut dyn Any).downcast_mut::<AttentionState<B>>().expect("validated AttentionState");
        attn_state
            .advance_hydrated(staged.n_tokens)
            .ok_or_else(|| MongrelKVError::Validation("AttentionState context_length overflow".to_string()))?;
        populated_attention_layers.push(layer.layer_id);
    }

    let mut skipped_swa_layers = Vec::with_capacity(staged.skipped_swa_layers.len());
    for &(layer_id, state_id) in &staged.skipped_swa_layers {
        let mixer_state = state.states_mut()[state_id].mixer.as_mut();
        let attn_state =
            (mixer_state as &mut dyn Any).downcast_mut::<AttentionState<B>>().expect("validated SWA AttentionState");
        attn_state
            .clear_expired_and_advance_unpopulated(staged.n_tokens)
            .ok_or_else(|| MongrelKVError::Validation("SWA unpopulated prefix overflow".to_string()))?;
        skipped_swa_layers.push(layer_id);
    }

    let mut populated_deltanet_layers = Vec::with_capacity(staged.deltanet_layers.len());
    for layer in &staged.deltanet_layers {
        let mixer_state = state.states_mut()[layer.state_id].mixer.as_mut();
        let delta_state =
            (mixer_state as &mut dyn Any).downcast_mut::<DeltaNetState<B>>().expect("validated DeltaNetState");
        delta_state.mark_hydrated();
        populated_deltanet_layers.push(layer.layer_id);
    }
    state
        .advance_context_length(staged.n_tokens)
        .ok_or_else(|| MongrelKVError::Validation("TransformerState context_length overflow".to_string()))?;

    Ok(MongrelKVHydrationReport {
        format: verified.format,
        page_sha256: verified.page_sha256.clone(),
        isolation_salt: verified.isolation_salt.clone(),
        pos_offset: staged.pos_offset,
        n_tokens: staged.n_tokens,
        delta_pos: staged.delta_pos,
        populated_attention_layers,
        skipped_swa_layers,
        populated_deltanet_layers,
    })
}

/// Atomically hydrate a pre-verified [`VerifiedMongrelKVPage`] into a
/// [`TransformerState`]. If any validation or geometry check fails, `state` is
/// left completely unmodified.
pub async fn hydrate_verified_into_transformer<B: Backend>(
    transformer: &Transformer<B>,
    state: &mut TransformerState<B>,
    context: &B::Context,
    has_per_layer_embedding: bool,
    max_context_length: Option<u32>,
    verified: &VerifiedMongrelKVPage,
) -> Result<MongrelKVHydrationReport, MongrelKVError> {
    let staged = match &verified.payload {
        VerifiedMongrelKVPayload::Mkkv(page) => {
            stage_mkkv_hydration(transformer, state, max_context_length, verified, page)?
        },
        VerifiedMongrelKVPayload::Mhsp(page) => {
            stage_mhsp_hydration(transformer, state, has_per_layer_embedding, max_context_length, page)?
        },
    };
    commit_staged_hydration(context, state, staged, verified).await
}

impl<B: Backend> LanguageModel<B> {
    /// Validate that an already-verified [`VerifiedMongrelKVPage`] matches this
    /// model's layer layout, geometry, RoPE, and context limits without mutating state.
    pub fn validate_verified_mongrelkv(
        &self,
        verified: &VerifiedMongrelKVPage,
        max_context_length_override: Option<u32>,
    ) -> Result<(), MongrelKVError> {
        let max_context_length = max_context_length_override.or_else(|| self.max_context_length());
        validate_verified_against_transformer(
            self.decoder.transformer(),
            self.decoder.has_per_layer_embedding(),
            max_context_length,
            verified,
        )
    }

    /// Load, cryptographically verify, and atomically hydrate a MongrelKV page
    /// into `state`.
    pub async fn hydrate_mongrelkv(
        &self,
        state: &mut LanguageModelState<B>,
        request: &MongrelKVRequest,
        config: &MongrelKVConfig,
    ) -> Result<MongrelKVHydrationReport, MongrelKVError> {
        let verified = load_and_verify_page(request, config)?;
        self.hydrate_verified_mongrelkv(state, &verified).await
    }

    /// Atomically hydrate an already-verified [`VerifiedMongrelKVPage`] into
    /// `state` (zero TOCTOU re-open).
    pub async fn hydrate_verified_mongrelkv(
        &self,
        state: &mut LanguageModelState<B>,
        verified: &VerifiedMongrelKVPage,
    ) -> Result<MongrelKVHydrationReport, MongrelKVError> {
        let max_context_length = state.max_context_length().or_else(|| self.max_context_length());
        let report = hydrate_verified_into_transformer(
            self.decoder.transformer(),
            state.transformer_state_mut(),
            &self.engine.context,
            self.decoder.has_per_layer_embedding(),
            max_context_length,
            verified,
        )
        .await?;
        state.mark_mongrelkv_hydrated(report.isolation_salt.clone(), report.n_tokens);
        Ok(report)
    }
}

#[cfg(test)]
#[path = "../unit/mongrelkv_test.rs"]
mod tests;
