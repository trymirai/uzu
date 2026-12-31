use crate::{
    backends::common::{
        Backend,
        gpu_types::{
            quantization::QuantizationMode, quantization_method::QuantizationMethod, trellis_open::OpenTrellisCodebook,
            trellis_tail_biting::TailBitingParams,
        },
        kernel::matmul::{AffineFormat, QuantParams, QuantParamsStrides, WeightFormat, WeightsLayout},
    },
    data_type::DataType,
};

pub enum MatmulB<B: Backend, T> {
    FullPrecision {
        values: T,
        weights_layout: WeightsLayout<B>,
    },
    Affine {
        codes: T,
        quantization: AffineQuantization<T>,
        weights_layout: WeightsLayout<B>,
    },
    Trellis {
        codes: T,
        row_scales: T,
        encoding: TrellisEncoding,
    },
}

impl<B: Backend, T> MatmulB<B, T> {
    pub fn full_precision(values: T) -> Self {
        Self::FullPrecision {
            values,
            weights_layout: Default::default(),
        }
    }

    pub fn as_ref(&self) -> MatmulB<B, &T> {
        match self {
            Self::FullPrecision {
                values,
                weights_layout,
            } => MatmulB::FullPrecision {
                values,
                weights_layout: *weights_layout,
            },
            Self::Affine {
                codes,
                quantization,
                weights_layout,
            } => MatmulB::Affine {
                codes,
                quantization: quantization.as_ref(),
                weights_layout: *weights_layout,
            },
            Self::Trellis {
                codes,
                row_scales,
                encoding,
            } => MatmulB::Trellis {
                codes,
                row_scales,
                encoding: *encoding,
            },
        }
    }

    pub fn format(&self) -> WeightFormat {
        match self {
            Self::FullPrecision {
                ..
            } => WeightFormat::FullPrecision,
            Self::Affine {
                quantization: q,
                ..
            } => WeightFormat::Affine(AffineFormat {
                bits: q.bits(),
                group_size: q.group_size,
                signed_codes: q.signed_codes,
                method: q.offset.method(),
                params_layout: q.params.layout(),
            }),
            Self::Trellis {
                encoding,
                ..
            } => WeightFormat::Trellis(encoding.layout()),
        }
    }

    pub fn weights_layout(&self) -> WeightsLayout<B> {
        match self {
            Self::FullPrecision {
                weights_layout,
                ..
            }
            | Self::Affine {
                weights_layout,
                ..
            } => *weights_layout,
            Self::Trellis {
                ..
            } => Default::default(),
        }
    }
}

pub struct AffineQuantization<T> {
    pub scales: T,
    pub offset: AffineOffset<T>,
    pub params: QuantParams,
    pub mode: QuantizationMode,
    pub group_size: u32,
    pub signed_codes: bool,
}

#[derive(Clone, Copy)]
pub enum AffineOffset<T> {
    Symmetric,
    Biases(T),
    ZeroPoints(T),
}

impl<T> AffineOffset<T> {
    pub fn method(&self) -> QuantizationMethod {
        match self {
            Self::Symmetric => QuantizationMethod::ScaleSymmetric,
            Self::Biases(_) => QuantizationMethod::ScaleBias,
            Self::ZeroPoints(_) => QuantizationMethod::ScaleZeroPoint,
        }
    }

    fn as_ref(&self) -> AffineOffset<&T> {
        match self {
            Self::Symmetric => AffineOffset::Symmetric,
            Self::Biases(biases) => AffineOffset::Biases(biases),
            Self::ZeroPoints(zero_points) => AffineOffset::ZeroPoints(zero_points),
        }
    }

    pub fn biases(self) -> Option<T> {
        match self {
            Self::Biases(biases) => Some(biases),
            Self::Symmetric | Self::ZeroPoints(_) => None,
        }
    }

    pub fn zero_points(self) -> Option<T> {
        match self {
            Self::ZeroPoints(zero_points) => Some(zero_points),
            Self::Symmetric | Self::Biases(_) => None,
        }
    }
}

impl<T> AffineQuantization<T> {
    fn as_ref(&self) -> AffineQuantization<&T> {
        AffineQuantization {
            scales: &self.scales,
            offset: self.offset.as_ref(),
            params: self.params,
            mode: self.mode,
            group_size: self.group_size,
            signed_codes: self.signed_codes,
        }
    }

    pub fn bits(&self) -> u32 {
        DataType::from(self.mode).size_in_bits() as u32
    }

    pub fn zero_point_strides(&self) -> QuantParamsStrides {
        self.params.zero_point_strides(self.mode)
    }
}

#[derive(Clone, Copy)]
pub enum TrellisEncoding {
    /// Each row or restart block stores its own 16-bit initial state.
    Open(OpenTrellisEncoding),
    /// The last transitions in a tile supply the starting state of the same tile.
    TailBiting(TailBitingEncoding),
}

impl TrellisEncoding {
    pub fn layout(self) -> TrellisLayout {
        match self {
            Self::Open(t) => TrellisLayout::Open(t.layout),
            Self::TailBiting(t) => TrellisLayout::TailBiting(t.layout),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TrellisLayout {
    Open(OpenTrellisLayout),
    TailBiting(TailBitingLayout),
}

#[derive(Clone, Copy)]
pub struct OpenTrellisEncoding {
    pub layout: OpenTrellisLayout,
    pub codebook: OpenTrellisCodebook,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct OpenTrellisLayout {
    pub vector_width: u32,
    pub transition_bits: u32,
    pub restart_columns: Option<u32>,
}

impl OpenTrellisLayout {
    /// Bytes per code row: restart rows pad to 16 bytes, connected rows to a byte.
    pub fn code_row_bytes(
        self,
        columns: u32,
    ) -> u32 {
        let block_columns = self.restart_columns.unwrap_or(columns);
        let block_bits = 16 + (block_columns / self.vector_width - 1) * self.transition_bits;
        let bytes = (columns / block_columns * block_bits).div_ceil(8);
        if self.restart_columns.is_some() {
            bytes.next_multiple_of(16)
        } else {
            bytes
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TailBitingLayout {
    pub coarse_bits: u32,
    pub fine_bits: u32,
}

impl TailBitingLayout {
    /// At 2.5 bits a joined run has one history of 32 bits, at every other rate two of 16.
    pub fn has_one_history(self) -> bool {
        self.coarse_bits == 10 && self.fine_bits == 0
    }

    pub fn words_per_tile(self) -> u32 {
        2 * self.coarse_bits + 8 * self.fine_bits
    }

    pub fn code_words(
        self,
        rows: u32,
        columns: u32,
    ) -> u32 {
        rows.div_ceil(16) * (columns / 16) * self.words_per_tile()
    }
}

/// A 16x16 tile has 64 circular transitions, each producing four adjacent weights.
#[derive(Clone, Copy, Debug)]
pub struct TailBitingEncoding {
    pub layout: TailBitingLayout,
    pub params: TailBitingParams,
}

impl TailBitingEncoding {
    /// Runs that continue from tile to tile along the inputs instead of wrapping onto themselves. Dense matrices use
    /// these, experts use [`Self::new`].
    pub fn joined(
        bits: f32,
        code_scale: f32,
    ) -> Option<Self> {
        let (coarse_bits, fine_bits, center) = match bits {
            1.5 => (6, 0, 127.5),
            2.0 => (8, 0, 127.5),
            2.5 => (10, 0, 127.5),
            3.0 => (12, 0, 127.5),
            3.5 => (10, 1, 67.0),
            4.0 => (8, 2, 71.0),
            5.0 => (8, 3, 73.0),
            _ => return None,
        };
        Some(Self {
            layout: TailBitingLayout {
                coarse_bits,
                fine_bits,
            },
            params: TailBitingParams {
                center,
                code_scale,
            },
        })
    }

    pub fn new(
        bits: f32,
        code_scale: f32,
    ) -> Option<Self> {
        let (coarse_bits, fine_bits, center) = match bits {
            1.0 => (4, 0, 32347.0 / 256.0),
            1.5 => (6, 0, 32347.0 / 256.0),
            2.0 => (8, 0, 32347.0 / 256.0),
            2.5 => (10, 0, 32347.0 / 256.0),
            3.0 => (12, 0, 32347.0 / 256.0),
            3.5 => (6, 2, 21.0),
            4.0 => (8, 2, 28.5),
            5.0 => (8, 3, 114.5),
            6.0 => (8, 4, 112.5),
            _ => return None,
        };
        Some(Self {
            layout: TailBitingLayout {
                coarse_bits,
                fine_bits,
            },
            params: TailBitingParams {
                center,
                code_scale,
            },
        })
    }
}
