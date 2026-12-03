use bytemuck::NoUninit;
use derive_more::Display;

pub const INT8_FOLD_ENTRIES: u32 = 2 * 64;

pub const GEMV_INPUT_ROW_TILE: u32 = 8;

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, NoUninit)]
pub struct GemmArgs {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub d_row_stride: u32,
    pub scale_output_stride: u32,
    pub scale_group_stride: u32,
    pub zero_point_output_stride: u32,
    pub zero_point_group_stride: u32,
    pub ab_scale: f32,
    pub soft_cap: f32,
    pub gather_first_row: u32,
    pub gather_row_count: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Debug, Display, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GemmBLayout {
    #[default]
    RowMajor,
    Tiled,
    Tiled64,
}

#[repr(C)]
#[derive(Debug, Display, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GemmTiling {
    Tile8x32x32Simdgroups1x1,
    Tile64x32x32Simdgroups2x2,
    Tile64x64x16Simdgroups2x2,
    Tile64x64x32Simdgroups2x2,
    Tile32x32x32Simdgroups2x2,
    Tile16x64x64Simdgroups1x4x2,
    Tile32x64x64Simdgroups1x4x2,
    Tile64x128x32Simdgroups2x4x1,
    Tile128x128x32Simdgroups2x4x1,
}

impl GemmTiling {
    const fn shape(self) -> [u32; 6] {
        match self {
            Self::Tile8x32x32Simdgroups1x1 => [8, 32, 32, 1, 1, 1],
            Self::Tile64x32x32Simdgroups2x2 => [64, 32, 32, 2, 2, 1],
            Self::Tile64x64x16Simdgroups2x2 => [64, 64, 16, 2, 2, 1],
            Self::Tile64x64x32Simdgroups2x2 => [64, 64, 32, 2, 2, 1],
            Self::Tile32x32x32Simdgroups2x2 => [32, 32, 32, 2, 2, 1],
            Self::Tile16x64x64Simdgroups1x4x2 => [16, 64, 64, 1, 4, 2],
            Self::Tile32x64x64Simdgroups1x4x2 => [32, 64, 64, 1, 4, 2],
            Self::Tile64x128x32Simdgroups2x4x1 => [64, 128, 32, 2, 4, 1],
            Self::Tile128x128x32Simdgroups2x4x1 => [128, 128, 32, 2, 4, 1],
        }
    }

    pub const fn block_m(self) -> u32 {
        self.shape()[0]
    }

    pub const fn block_n(self) -> u32 {
        self.shape()[1]
    }

    pub const fn block_k(self) -> u32 {
        self.shape()[2]
    }

    pub const fn simdgroups(self) -> u32 {
        let [.., m, n, k] = self.shape();
        m * n * k
    }

    pub const fn is_tensor(self) -> bool {
        matches!(
            self,
            Self::Tile16x64x64Simdgroups1x4x2
                | Self::Tile32x64x64Simdgroups1x4x2
                | Self::Tile64x128x32Simdgroups2x4x1
                | Self::Tile128x128x32Simdgroups2x4x1
        )
    }

    pub const fn scalar_staging(
        self,
        left: bool,
        element_bytes: u32,
    ) -> u32 {
        let rows = if left {
            self.block_m()
        } else {
            self.block_n()
        };
        rows * (self.block_k() + 16 / element_bytes)
    }

    pub const fn tensor_staging(self) -> u32 {
        2 * (self.block_m() + self.block_n()) * (self.block_k() + 8) / 8
    }
}
