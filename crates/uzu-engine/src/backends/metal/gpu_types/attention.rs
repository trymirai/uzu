//! Attention kernel parameter structs.

/// Parameters for the GEMM attention kernel.
///
/// All strides are in **elements**, not bytes.
/// Q/K/V/O are treated as 3D tensors with strides for:
/// - `[0]` batch
/// - `[1]` head (or kv-head for K/V)
/// - `[2]` sequence (row stride for [seq, head_dim])
#[repr(C)]
#[derive(Debug, Default, Copy, Clone)]
pub struct AttnParams {
    pub q_strides: [u32; 3],
    pub k_strides: [u32; 3],
    pub v_strides: [u32; 3],
    pub o_strides: [u32; 3],
    pub gqa_factor: u32,
    pub scale: f32,
    /// Query length (suffix length)
    pub q_len: u32,
    /// Key length (prefix + suffix)
    pub k_len: u32,
    /// Absolute offset of the first query token in the full key sequence.
    /// For LLM decode/prefill this is the segment prefix length.
    pub q_off: u32,
    /// Key tiling: ceil(k_len / BK)
    pub nk: u32,
}

/// Tiles of `kv_layout::TILE_KEYS` keys that one code format holds: `listed_count` listed ones, then, for INT8, a
/// contiguous tail where the `i`-th tile is `i + tail_offset`. Sparse kernels get a bit per tile instead of a list, and
/// `listed_count` is the number of bits.
#[repr(C)]
#[derive(Debug, Default, Copy, Clone)]
pub struct KeyTiles {
    pub listed_count: u32,
    /// How many tiles the other format holds. All of them come before the tail.
    pub tail_offset: u32,
}
