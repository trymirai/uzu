use std::mem::size_of;

use crate::backends::common::kernel::ActivationQuantization;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Int8CodeLayout {
    Sequential,
    GroupedByNibble,
}

impl Int8CodeLayout {
    pub const fn from_grouped_by_nibble(grouped: bool) -> Self {
        match grouped {
            true => Self::GroupedByNibble,
            false => Self::Sequential,
        }
    }

    pub const fn for_right_bits(bits: u32) -> Option<Self> {
        match bits {
            2 | 8 => Some(Self::Sequential),
            4 => Some(Self::GroupedByNibble),
            _ => None,
        }
    }

    pub const fn is_grouped_by_nibble(self) -> bool {
        matches!(self, Self::GroupedByNibble)
    }

    pub const fn index(
        self,
        index: usize,
    ) -> usize {
        match self {
            Self::Sequential => index,
            Self::GroupedByNibble => {
                // [0, 1, 2, 3, 4, 5, 6, 7] -> [0, 4, 1, 5, 2, 6, 3, 7]
                const NIBBLES_PER_BYTE: usize = 2;
                const CODES_PER_WORD: usize = size_of::<u32>() * NIBBLES_PER_BYTE;
                const NIBBLE_GROUP_SIZE: usize = CODES_PER_WORD / NIBBLES_PER_BYTE;
                let offset = index % CODES_PER_WORD;
                index - offset + (offset % NIBBLES_PER_BYTE) * NIBBLE_GROUP_SIZE + offset / NIBBLES_PER_BYTE
            },
        }
    }
}

#[derive(Clone, Copy)]
pub enum MatmulA<T> {
    FullPrecision {
        values: T,
        offset: usize,
    },
    PackedHalf {
        values: T,
        block_k: u32,
        bits: u32,
    },
    Int8Symmetric {
        values: T,
        scales: T,
        group_sums: Option<T>,
        quantization: ActivationQuantization,
    },
    OpenTrellis {
        values: T,
        column_group_sums: T,
        scales: T,
    },
}

impl<T> MatmulA<T> {
    pub fn full_precision(values: T) -> Self {
        Self::FullPrecision {
            values,
            offset: 0,
        }
    }

    pub fn as_ref(&self) -> MatmulA<&T> {
        match self {
            Self::FullPrecision {
                values,
                offset,
            } => MatmulA::FullPrecision {
                values,
                offset: *offset,
            },
            Self::PackedHalf {
                values,
                block_k,
                bits,
            } => MatmulA::PackedHalf {
                values,
                block_k: *block_k,
                bits: *bits,
            },
            Self::Int8Symmetric {
                values,
                scales,
                group_sums,
                quantization,
            } => MatmulA::Int8Symmetric {
                values,
                scales,
                group_sums: group_sums.as_ref(),
                quantization: *quantization,
            },
            Self::OpenTrellis {
                values,
                column_group_sums,
                scales,
            } => MatmulA::OpenTrellis {
                values,
                column_group_sums,
                scales,
            },
        }
    }
}

/// Matches `PackedHalfLayout` in `packed_half_layout.h`.
pub fn packed_half_bytes(
    k: u32,
    block_k: u32,
    bits: u32,
) -> usize {
    assert!(matches!((bits, block_k), (4, 32 | 64) | (2, 128)) && k.is_multiple_of(block_k));
    (k / block_k) as usize * (32 * (block_k as usize / 8) + 16) * size_of::<u32>()
}
