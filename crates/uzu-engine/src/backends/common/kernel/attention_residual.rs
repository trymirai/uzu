/// The most sources one `AttnResRead` dispatch can mix.
// The Metal and Vulkan kernels keep every source's score in threadgroup memory until the softmax, so they
// need a fixed size. Their `MAX_SOURCES` must match this one (like `MAX_K` in `radix_top_k_small.rs`). 64 is
// arbitrary; raising it just uses more threadgroup memory.
pub const MAX_SOURCES: u32 = 64;
