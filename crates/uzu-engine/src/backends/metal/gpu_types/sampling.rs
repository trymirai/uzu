// The last threadgroup of a row merges one partial per SIMD lane.
pub const MAX_THREADGROUPS_PER_ROW: u32 = 32;
pub const ROW_ARRIVAL_COUNTER_WORDS: u32 = 32;
// One Logit (2 words) per threadgroup of a row.
pub const ROW_SYNC_SCRATCH_WORDS: u32 = ROW_ARRIVAL_COUNTER_WORDS + 2 * MAX_THREADGROUPS_PER_ROW;
