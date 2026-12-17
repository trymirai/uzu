use bitflags::bitflags;
use derive_more::Display;

#[repr(C)]
#[derive(Debug, Display, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GemmAPrologueKind {
    FullPrecision,
    Int8Symmetric,
    PackedHalf,
}

#[repr(C)]
#[derive(Debug, Display, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GemmBLayout {
    #[default]
    RowMajor,
    MxuTiled,
    InterleavedRows,
}

#[repr(C)]
#[derive(Debug, Display, Clone, Copy, PartialEq, Eq, Hash)]
#[allow(non_camel_case_types)]
pub enum GemmTiling {
    Tile8x32x32_Simdgroups1x1,
    Tile64x32x32_Simdgroups2x2,
    Tile64x64x32_Simdgroups2x2,
    Tile32x32x32_Simdgroups2x2,
    Tile16x32x256_Simdgroups1x1,
    Tile16x32x256_Simdgroups1x1x4,
    Tile16x128x256_Simdgroups1x4,
    Tile32x64x256_Simdgroups2x2,
    Tile64x32x256_Simdgroups4x1,
    Tile64x64x256_Simdgroups2x2,
    Tile128x128x256_Simdgroups4x4,
    Tile8x32x64_Simdgroups1x2x4,
    Tile8x32x128_Simdgroups1x2x4,
    Tile16x32x32_Simdgroups2x1,
    Tile8x32x64_Simdgroups1x1x4,
    Tile16x32x128_Simdgroups1x2x2,
    Tile16x16x256_Simdgroups1x1x4,
    Tile64x32x256_Simdgroups1x2,
    Tile64x16x256_Simdgroups1x1x4,
    Tile64x32x128_Simdgroups1x2x2,
}

pub const MXU_SIMDGROUP_BLOCK_K: u32 = 32;
pub const TRELLIS_DECODE_MAX_BATCH: u32 = 8;

impl GemmTiling {
    pub const fn block_m(self) -> u32 {
        match self {
            Self::Tile8x32x32_Simdgroups1x1 => 8,
            Self::Tile64x32x32_Simdgroups2x2 => 64,
            Self::Tile64x64x32_Simdgroups2x2 => 64,
            Self::Tile32x32x32_Simdgroups2x2 => 32,
            Self::Tile16x32x256_Simdgroups1x1 => 16,
            Self::Tile16x32x256_Simdgroups1x1x4 => 16,
            Self::Tile16x128x256_Simdgroups1x4 => 16,
            Self::Tile32x64x256_Simdgroups2x2 => 32,
            Self::Tile16x32x128_Simdgroups1x2x2 => 16,
            Self::Tile16x16x256_Simdgroups1x1x4 => 16,
            Self::Tile64x32x256_Simdgroups1x2
            | Self::Tile64x16x256_Simdgroups1x1x4
            | Self::Tile64x32x128_Simdgroups1x2x2 => 64,
            Self::Tile64x32x256_Simdgroups4x1 => 64,
            Self::Tile64x64x256_Simdgroups2x2 => 64,
            Self::Tile128x128x256_Simdgroups4x4 => 128,
            Self::Tile8x32x64_Simdgroups1x2x4
            | Self::Tile8x32x64_Simdgroups1x1x4
            | Self::Tile8x32x128_Simdgroups1x2x4 => 8,
            Self::Tile16x32x32_Simdgroups2x1 => 16,
        }
    }

    pub const fn block_n(self) -> u32 {
        match self {
            Self::Tile8x32x32_Simdgroups1x1 => 32,
            Self::Tile64x32x32_Simdgroups2x2 => 32,
            Self::Tile64x64x32_Simdgroups2x2 => 64,
            Self::Tile32x32x32_Simdgroups2x2 => 32,
            Self::Tile16x32x256_Simdgroups1x1 => 32,
            Self::Tile16x32x256_Simdgroups1x1x4 => 32,
            Self::Tile16x128x256_Simdgroups1x4 => 128,
            Self::Tile32x64x256_Simdgroups2x2 => 64,
            Self::Tile16x32x128_Simdgroups1x2x2 => 32,
            Self::Tile16x16x256_Simdgroups1x1x4 => 16,
            Self::Tile64x32x256_Simdgroups1x2 | Self::Tile64x32x128_Simdgroups1x2x2 => 32,
            Self::Tile64x16x256_Simdgroups1x1x4 => 16,
            Self::Tile64x32x256_Simdgroups4x1 => 32,
            Self::Tile64x64x256_Simdgroups2x2 => 64,
            Self::Tile128x128x256_Simdgroups4x4 => 128,
            Self::Tile8x32x64_Simdgroups1x2x4
            | Self::Tile8x32x64_Simdgroups1x1x4
            | Self::Tile8x32x128_Simdgroups1x2x4 => 32,
            Self::Tile16x32x32_Simdgroups2x1 => 32,
        }
    }

    pub const fn block_k(self) -> u32 {
        match self {
            Self::Tile8x32x32_Simdgroups1x1 => 32,
            Self::Tile64x32x32_Simdgroups2x2 => 32,
            Self::Tile64x64x32_Simdgroups2x2 => 32,
            Self::Tile32x32x32_Simdgroups2x2 => 32,
            Self::Tile16x32x256_Simdgroups1x1 => 256,
            Self::Tile16x32x256_Simdgroups1x1x4 => 256,
            Self::Tile16x128x256_Simdgroups1x4 => 256,
            Self::Tile32x64x256_Simdgroups2x2 => 256,
            Self::Tile16x32x128_Simdgroups1x2x2 => 128,
            Self::Tile16x16x256_Simdgroups1x1x4 => 256,
            Self::Tile64x32x256_Simdgroups1x2 | Self::Tile64x16x256_Simdgroups1x1x4 => 256,
            Self::Tile64x32x128_Simdgroups1x2x2 => 128,
            Self::Tile64x32x256_Simdgroups4x1 => 256,
            Self::Tile64x64x256_Simdgroups2x2 => 256,
            Self::Tile128x128x256_Simdgroups4x4 => 256,
            Self::Tile8x32x64_Simdgroups1x2x4 | Self::Tile8x32x64_Simdgroups1x1x4 => 64,
            Self::Tile8x32x128_Simdgroups1x2x4 => 128,
            Self::Tile16x32x32_Simdgroups2x1 => 32,
        }
    }

    pub const fn simdgroups_m(self) -> u32 {
        match self {
            Self::Tile8x32x32_Simdgroups1x1 => 1,
            Self::Tile64x32x32_Simdgroups2x2 => 2,
            Self::Tile64x64x32_Simdgroups2x2 => 2,
            Self::Tile32x32x32_Simdgroups2x2 => 2,
            Self::Tile16x32x256_Simdgroups1x1 => 1,
            Self::Tile16x32x256_Simdgroups1x1x4 => 1,
            Self::Tile16x128x256_Simdgroups1x4 => 1,
            Self::Tile32x64x256_Simdgroups2x2 => 2,
            Self::Tile16x32x128_Simdgroups1x2x2 => 1,
            Self::Tile16x16x256_Simdgroups1x1x4 => 1,
            Self::Tile64x32x256_Simdgroups1x2
            | Self::Tile64x16x256_Simdgroups1x1x4
            | Self::Tile64x32x128_Simdgroups1x2x2 => 1,
            Self::Tile64x32x256_Simdgroups4x1 => 4,
            Self::Tile64x64x256_Simdgroups2x2 => 2,
            Self::Tile128x128x256_Simdgroups4x4 => 4,
            Self::Tile8x32x64_Simdgroups1x2x4
            | Self::Tile8x32x64_Simdgroups1x1x4
            | Self::Tile8x32x128_Simdgroups1x2x4 => 1,
            Self::Tile16x32x32_Simdgroups2x1 => 2,
        }
    }

    pub const fn simdgroups_n(self) -> u32 {
        match self {
            Self::Tile8x32x32_Simdgroups1x1 => 1,
            Self::Tile64x32x32_Simdgroups2x2 => 2,
            Self::Tile64x64x32_Simdgroups2x2 => 2,
            Self::Tile32x32x32_Simdgroups2x2 => 2,
            Self::Tile16x32x256_Simdgroups1x1 => 1,
            Self::Tile16x32x256_Simdgroups1x1x4 => 1,
            Self::Tile16x128x256_Simdgroups1x4 => 4,
            Self::Tile32x64x256_Simdgroups2x2 => 2,
            Self::Tile16x32x128_Simdgroups1x2x2 => 2,
            Self::Tile16x16x256_Simdgroups1x1x4 | Self::Tile64x16x256_Simdgroups1x1x4 => 1,
            Self::Tile64x32x256_Simdgroups1x2 | Self::Tile64x32x128_Simdgroups1x2x2 => 2,
            Self::Tile64x32x256_Simdgroups4x1 => 1,
            Self::Tile64x64x256_Simdgroups2x2 => 2,
            Self::Tile128x128x256_Simdgroups4x4 => 4,
            Self::Tile8x32x64_Simdgroups1x2x4 | Self::Tile8x32x128_Simdgroups1x2x4 => 2,
            Self::Tile8x32x64_Simdgroups1x1x4 | Self::Tile16x32x32_Simdgroups2x1 => 1,
        }
    }

    pub const fn simdgroups_k(self) -> u32 {
        match self {
            Self::Tile16x32x128_Simdgroups1x2x2 | Self::Tile64x32x128_Simdgroups1x2x2 => 2,
            Self::Tile16x16x256_Simdgroups1x1x4
            | Self::Tile64x16x256_Simdgroups1x1x4
            | Self::Tile16x32x256_Simdgroups1x1x4
            | Self::Tile8x32x64_Simdgroups1x2x4
            | Self::Tile8x32x64_Simdgroups1x1x4
            | Self::Tile8x32x128_Simdgroups1x2x4 => 4,
            _ => 1,
        }
    }

    pub const fn is_mxu_variant(self) -> bool {
        matches!(
            self,
            Self::Tile16x32x256_Simdgroups1x1
                | Self::Tile16x32x256_Simdgroups1x1x4
                | Self::Tile16x128x256_Simdgroups1x4
                | Self::Tile32x64x256_Simdgroups2x2
                | Self::Tile16x32x128_Simdgroups1x2x2
                | Self::Tile16x16x256_Simdgroups1x1x4
                | Self::Tile64x32x256_Simdgroups1x2
                | Self::Tile64x16x256_Simdgroups1x1x4
                | Self::Tile64x32x128_Simdgroups1x2x2
                | Self::Tile64x32x256_Simdgroups4x1
                | Self::Tile64x64x256_Simdgroups2x2
                | Self::Tile128x128x256_Simdgroups4x4
        )
    }

    pub const fn is_small_batch_variant(self) -> bool {
        matches!(
            self,
            Self::Tile8x32x64_Simdgroups1x2x4 | Self::Tile8x32x64_Simdgroups1x1x4 | Self::Tile8x32x128_Simdgroups1x2x4
        )
    }
}

pub const fn gemm_tiling_simdgroups_per_row(t: GemmTiling) -> u32 {
    t.simdgroups_m()
}
pub const fn gemm_tiling_output_elements(t: GemmTiling) -> u32 {
    t.block_m() * t.block_n()
}

pub const fn gemm_tiling_simdgroups_per_column(t: GemmTiling) -> u32 {
    t.simdgroups_n()
}
pub const fn gemm_tiling_simdgroups_per_k(t: GemmTiling) -> u32 {
    t.simdgroups_k()
}

bitflags! {
    #[repr(transparent)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct GemmAlignment: u32 {
        const M = 1 << 0;
        const N = 1 << 1;
        const K = 1 << 2;
    }
}

impl GemmAlignment {
    pub fn new(
        m: bool,
        n: bool,
        k: bool,
    ) -> Self {
        let mut bits = Self::empty();
        bits.set(Self::M, m);
        bits.set(Self::N, n);
        bits.set(Self::K, k);
        bits
    }
}
