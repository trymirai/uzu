use bytemuck::NoUninit;

pub const MODEL_MAX: u32 = 64;
pub const POOL_HIDDEN_MAX: u32 = 16;
pub const EDGE_HIDDEN_MAX: u32 = 128;
pub const CHILDREN_MAX: u32 = 4;
pub const SLOT_NUMBERS: u32 = 4;
pub const POOL_FEATURES: u32 = 3;
pub const POOL_INPUTS: u32 = 3;
pub const RELATIONS: u32 = 6;
pub const TREE_ROWS_MAX: u32 = 1024;

#[derive(Clone, Copy, Debug, NoUninit)]
#[repr(C)]
pub struct ConfidenceHeadParams {
    pub candidates: u32,
    pub children: u32,
    pub tree_slot_count: u32,
    pub vocab_size: u32,
    pub logit_cap: f32,
    pub epsilon: f32,
}

/// One round of the head in a single dispatch: the expanded nodes' children, their edge scores and, when a round
/// follows, the selection of its nodes.
#[derive(Clone, Copy, Debug, NoUninit)]
#[repr(C)]
pub struct ConfidenceHeadRoundParams {
    pub candidates: u32,
    pub children: u32,
    pub tree_slot_count: u32,
    pub vocab_size: u32,
    pub logit_cap: f32,
    pub epsilon: f32,
    pub noise_scale: f32,
    pub children_from_pool: u32,
    pub next_rows: u32,
    pub next_start_slot: u32,
    pub ancestor_stride: u32,
    pub lookahead_count: u32,
    pub candidate_depth_count: u32,
    pub probe: u32,
}

/// The per-round parameters of the head in the order they are packed into one buffer for the round dispatch, each
/// segment starting on a multiple of ROUND_WEIGHT_ALIGN elements.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConfidenceHeadRoundWeight {
    PoolEntryWeights,
    PoolEntryBiases,
    PoolHiddenWeights,
    PoolHiddenBiases,
    PoolOutWeights,
    PoolOutBiases,
    SlotStats,
    InputNorm,
    EntryWeights,
    EntryBiases,
    BlockNorm,
    UpWeights,
    UpBiases,
    DownWeights,
    DownBiases,
    FinalNorm,
    ReadoutWeights,
    ReadoutBiases,
}

pub const ROUND_WEIGHT_ALIGN: u32 = 8;

impl ConfidenceHeadRoundWeight {
    pub const COUNT: usize = Self::ReadoutBiases as usize + 1;
    pub const ALL: [Self; Self::COUNT] = [
        Self::PoolEntryWeights,
        Self::PoolEntryBiases,
        Self::PoolHiddenWeights,
        Self::PoolHiddenBiases,
        Self::PoolOutWeights,
        Self::PoolOutBiases,
        Self::SlotStats,
        Self::InputNorm,
        Self::EntryWeights,
        Self::EntryBiases,
        Self::BlockNorm,
        Self::UpWeights,
        Self::UpBiases,
        Self::DownWeights,
        Self::DownBiases,
        Self::FinalNorm,
        Self::ReadoutWeights,
        Self::ReadoutBiases,
    ];

    /// Elements of the segment for a head of width `width`, pool width `pool` and edge width `hidden`.
    pub const fn size(
        self,
        width: u32,
        pool: u32,
        hidden: u32,
    ) -> u32 {
        let inputs = 3 * width + SLOT_NUMBERS;
        match self {
            Self::PoolEntryWeights => POOL_INPUTS * pool,
            Self::PoolEntryBiases | Self::PoolHiddenBiases => pool,
            Self::PoolHiddenWeights => pool * pool,
            Self::PoolOutWeights => width * 2 * pool,
            Self::PoolOutBiases | Self::EntryBiases | Self::DownBiases => width,
            Self::SlotStats => 2 * SLOT_NUMBERS,
            Self::InputNorm => 2 * inputs,
            Self::EntryWeights => width * inputs,
            Self::BlockNorm | Self::FinalNorm => 2 * width,
            Self::UpWeights | Self::DownWeights => hidden * width,
            Self::UpBiases => hidden,
            Self::ReadoutWeights => 3 * width,
            Self::ReadoutBiases => 3,
        }
    }

    /// First element of the segment in the packed buffer.
    pub const fn offset(
        self,
        width: u32,
        pool: u32,
        hidden: u32,
    ) -> u32 {
        let mut offset = 0;
        let mut index = 0;
        while index < self as usize {
            offset += Self::ALL[index].size(width, pool, hidden).div_ceil(ROUND_WEIGHT_ALIGN) * ROUND_WEIGHT_ALIGN;
            index += 1;
        }
        offset
    }

    /// Elements of the whole packed buffer.
    pub const fn total(
        width: u32,
        pool: u32,
        hidden: u32,
    ) -> u32 {
        let last = Self::ReadoutBiases;
        last.offset(width, pool, hidden)
            + last.size(width, pool, hidden).div_ceil(ROUND_WEIGHT_ALIGN) * ROUND_WEIGHT_ALIGN
    }
}
