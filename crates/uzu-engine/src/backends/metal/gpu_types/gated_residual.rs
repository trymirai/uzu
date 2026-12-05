use derive_more::Display;

#[repr(C)]
#[derive(Debug, Display, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GatedResidualMatmul {
    Simd,
    Mxu16x16x16,
    Mxu8x16x16,
}

impl GatedResidualMatmul {
    pub fn tgm_floats(self) -> u32 {
        match self {
            Self::Mxu16x16x16 => 16 * 64,
            Self::Mxu8x16x16 => 8 * 64,
            Self::Simd => 4 * 64,
        }
    }
}
