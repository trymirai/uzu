/// The most sources one `AttnResRead` dispatch can mix.
/// Bounds the scores held in threadgroup memory. 64 is arbitrary.
pub const ATTN_RES_MAX_SOURCES: u32 = 64;
/// The most queries one `AttnResRead` dispatch can mix.
/// One per QKV input. Vulkan packs these plus the sum of squares into a `float4`, so it can't go higher.
pub const ATTN_RES_MAX_QUERIES: u32 = 3;
/// Threads per row in `AttnResRead`.
pub const ATTN_RES_READ_THREADS: u32 = 1024;
