use crate::backends::common::{
    Backend, BufferMut, BufferRef,
    gpu_types::{
        gemm::{GemmBPrologueKind, GemmDTransform},
        quantization_method::QuantizationMethod,
    },
    kernel::{
        ActivationQuantization,
        matmul::{MatmulA, MatmulArguments, QuantParamsLayout, TrellisLayout},
    },
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActivationFormat {
    Bf16,
    Int8(ActivationQuantization),
    PackedHalf {
        block_k: u32,
        bits: u32,
    },
    PairedRows,
    OpenTrellis,
}

#[derive(Debug, Clone, Copy)]
pub enum WeightFormat {
    FullPrecision,
    Affine(AffineFormat),
    Trellis(TrellisLayout),
}

#[derive(Debug, Clone, Copy)]
pub struct AffineFormat {
    pub bits: u32,
    pub group_size: u32,
    pub signed_codes: bool,
    pub method: QuantizationMethod,
    pub params_layout: QuantParamsLayout,
}

impl AffineFormat {
    pub fn prologue(self) -> GemmBPrologueKind {
        match self.method {
            QuantizationMethod::ScaleSymmetric => GemmBPrologueKind::ScaleSymmetricDequant,
            QuantizationMethod::ScaleBias => GemmBPrologueKind::ScaleBiasDequant,
            QuantizationMethod::ScaleZeroPoint => GemmBPrologueKind::ScaleZeroPointDequant,
        }
    }
}

#[derive(Clone, Copy)]
pub struct MatmulShape {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub a: ActivationFormat,
    pub b: WeightFormat,
    pub b_transpose: bool,
    pub b_leading_dimension: Option<u32>,
    pub gathered: bool,
    pub d_transform: GemmDTransform,
}

impl MatmulShape {
    pub fn from_arguments<B: Backend>(
        arguments: &MatmulArguments<'_, B, impl BufferRef<B>, impl BufferRef<B>, impl BufferMut<B>, impl BufferRef<B>>
    ) -> Self {
        Self {
            m: arguments.m,
            n: arguments.n,
            k: arguments.k,
            a: match &arguments.a {
                MatmulA::FullPrecision {
                    ..
                } => ActivationFormat::Bf16,
                MatmulA::PackedHalf {
                    block_k,
                    bits,
                    ..
                } => ActivationFormat::PackedHalf {
                    block_k: *block_k,
                    bits: *bits,
                },
                MatmulA::PairedRows {
                    ..
                } => ActivationFormat::PairedRows,
                MatmulA::Int8Symmetric {
                    quantization,
                    ..
                } => ActivationFormat::Int8(*quantization),
                MatmulA::OpenTrellis {
                    ..
                } => ActivationFormat::OpenTrellis,
            },
            b: arguments.b.format(),
            b_transpose: arguments.b_transpose,
            b_leading_dimension: arguments.b_leading_dimension,
            gathered: arguments.gather.is_some(),
            d_transform: arguments.output.ops.mask(),
        }
    }

    pub fn is_open_trellis(&self) -> bool {
        matches!(self.b, WeightFormat::Trellis(TrellisLayout::Open(_)))
    }

    pub fn is_affine(&self) -> bool {
        matches!(self.b, WeightFormat::Affine(_))
    }

    pub fn a_is_quantized(&self) -> bool {
        matches!(self.a, ActivationFormat::Int8(_) | ActivationFormat::OpenTrellis)
    }
}
