use crate::backends::{
    common::{
        Backend,
        gpu_types::gemm::GemmBPrologueKind,
        kernel::matmul::{MatmulB, QuantParamsStrides, WeightFormat},
    },
    metal::kernel::matmul::weight_block_k,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WeightSpec {
    pub kind: GemmBPrologueKind,
    pub bits: u32,
    pub block_k: u32,
    pub signed_codes: bool,
}

impl WeightSpec {
    pub fn new(format: WeightFormat) -> Option<Self> {
        match format {
            WeightFormat::FullPrecision => Some(Self {
                kind: GemmBPrologueKind::FullPrecision,
                bits: 0,
                block_k: 0,
                signed_codes: false,
            }),
            WeightFormat::Affine(q) => Some(Self {
                kind: q.prologue(),
                bits: q.bits,
                block_k: weight_block_k(q),
                signed_codes: q.signed_codes,
            }),
            WeightFormat::Trellis(_) => None,
        }
    }
}

pub struct WeightBuffers<T> {
    pub values: T,
    pub scales: Option<T>,
    pub biases: Option<T>,
    pub zero_points: Option<T>,
    pub scale_strides: QuantParamsStrides,
    pub zero_point_strides: QuantParamsStrides,
    pub row_scaled: bool,
}

impl<T: Copy> WeightBuffers<T> {
    pub fn new<B: Backend>(b: MatmulB<B, T>) -> Option<Self> {
        match b {
            MatmulB::FullPrecision {
                values,
                ..
            } => Some(Self {
                values,
                scales: None,
                biases: None,
                zero_points: None,
                scale_strides: Default::default(),
                zero_point_strides: Default::default(),
                row_scaled: false,
            }),
            MatmulB::Affine {
                codes,
                quantization: q,
                ..
            } => Some(Self {
                values: codes,
                scales: Some(q.scales),
                biases: q.offset.biases(),
                zero_points: q.offset.zero_points(),
                scale_strides: q.params.scale_strides(),
                zero_point_strides: q.zero_point_strides(),
                row_scaled: q.params.is_per_row(),
            }),
            MatmulB::Trellis {
                ..
            } => None,
        }
    }
}
