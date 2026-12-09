// The most sources one `AttnResRead` dispatch can mix.
// Bounds the scores held in threadgroup memory. 64 is arbitrary.
static const uint ATTN_RES_MAX_SOURCES = 64;

// The most queries one `AttnResRead` dispatch can mix.
// One per QKV input. Vulkan packs these plus the sum of squares into a `float4`, so it can't go higher.
static const uint ATTN_RES_MAX_QUERIES = 3;

// Threads per row in `AttnResRead`.
static const uint ATTN_RES_READ_THREADS = 1024;