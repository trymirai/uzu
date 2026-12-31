use derive_more::Debug;
use thiserror::Error;

use crate::{
    backends::common::{
        Backend,
        gpu_types::{quantization::QuantizationMode, quantization_method::QuantizationMethod},
        kernel::matmul::{
            AffineOffset, AffineQuantization, MatmulB, OpenTrellisEncoding, OpenTrellisLayout, QuantParams,
            QuantParamsLayout, TailBitingEncoding, TrellisEncoding, WeightsLayout,
        },
    },
    config::weight_matrix::{AnyWeightMatrixSpec, Layout},
    data_type::DataType,
    safetensors::{ParameterLoaderError, ParameterTree},
};

#[derive(Debug, Error)]
pub enum WeightMatrixError<B: Backend> {
    #[error("Parameter loading error: {0}")]
    ParameterError(#[from] ParameterLoaderError<B>),
    #[error("Unsupported weight matrix configuration: {0}")]
    UnsupportedConfiguration(String),
}

pub struct WeightMatrix<B: Backend> {
    pub(super) operand: MatmulB<B, B::GlobalGpuBuffer>,
}

impl<B: Backend> WeightMatrix<B> {
    pub async fn load(
        output_dim: u32,
        input_dim: u32,
        data_type: DataType,
        spec: AnyWeightMatrixSpec,
        required_layout: Layout,
        tree: &ParameterTree<'_, B>,
    ) -> Result<Self, WeightMatrixError<B>> {
        let (layout, quantized) = match spec {
            AnyWeightMatrixSpec::FullPrecisionSpec(spec) => (spec.layout, None),
            AnyWeightMatrixSpec::MLXSpec(spec) => {
                (spec.layout, Some((spec.bits, spec.group_size, QuantizationMethod::ScaleBias)))
            },
            AnyWeightMatrixSpec::IntSpec(spec) => (
                spec.layout,
                Some((
                    spec.bits,
                    spec.group_size,
                    if spec.is_symmetric {
                        QuantizationMethod::ScaleSymmetric
                    } else {
                        QuantizationMethod::ScaleZeroPoint
                    },
                )),
            ),
            AnyWeightMatrixSpec::QtipGaussianSpec(spec) => {
                if spec.layout != Layout::OutputInput || required_layout != Layout::OutputInput {
                    return Err(WeightMatrixError::UnsupportedConfiguration(format!(
                        "Open trellis requires OutputInput layout, got stored={:?}, requested={required_layout:?}",
                        spec.layout
                    )));
                }
                let encoding = OpenTrellisEncoding {
                    layout: OpenTrellisLayout {
                        vector_width: spec.vector_width,
                        transition_bits: spec.transition_bits,
                        restart_columns: (spec.restart_columns != 0).then_some(spec.restart_columns),
                    },
                    codebook: spec.codebook,
                };
                let code_shape = [output_dim, encoding.layout.code_row_bytes(input_dim)];
                let codes = tree.read_buffer("codes", &code_shape, DataType::U8).await?;
                let row_scales = tree.read_buffer("scales", &[output_dim], DataType::F32).await?;
                return Ok(Self {
                    operand: MatmulB::Trellis {
                        codes,
                        row_scales,
                        encoding: TrellisEncoding::Open(encoding),
                    },
                });
            },
            AnyWeightMatrixSpec::TailBitingTrellisSpec(spec) => {
                if required_layout != Layout::OutputInput {
                    return Err(WeightMatrixError::UnsupportedConfiguration(
                        "tail-biting weights require OutputInput layout".into(),
                    ));
                }
                let ([bits], [scale]) = (&*spec.bits_per_weight, &*spec.code_scales) else {
                    return Err(WeightMatrixError::UnsupportedConfiguration(
                        "dense tail-biting weights require one code and one scale".into(),
                    ));
                };
                let encoding = TailBitingEncoding::joined(*bits, *scale)
                    .ok_or_else(|| WeightMatrixError::UnsupportedConfiguration(format!("tail-biting rate {bits}")))?;
                if !output_dim.is_multiple_of(16) || !input_dim.is_multiple_of(16) {
                    return Err(WeightMatrixError::UnsupportedConfiguration(format!(
                        "tail-biting weights require whole 16x16 tiles, got {output_dim}x{input_dim}"
                    )));
                }
                let code_shape = [encoding.layout.code_words(output_dim, input_dim)];
                let codes = tree.read_buffer("codes", &code_shape, DataType::U32).await?;
                let row_scales = tree.read_buffer("row_scales", &[output_dim], DataType::F16).await?;
                return Ok(Self {
                    operand: MatmulB::Trellis {
                        codes,
                        row_scales,
                        encoding: TrellisEncoding::TailBiting(encoding),
                    },
                });
            },
            spec => return Err(WeightMatrixError::UnsupportedConfiguration(format!("{spec:?}"))),
        };
        if layout != required_layout {
            return Err(WeightMatrixError::UnsupportedConfiguration(format!(
                "expected {required_layout:?} weight layout, got {layout:?}"
            )));
        }
        let (rows, columns) = match layout {
            Layout::OutputInput => (output_dim, input_dim),
            Layout::InputOutput => (input_dim, output_dim),
        };

        let Some((bits, group_size, method)) = quantized else {
            let values = tree.read_buffer("weights", &[rows, columns], data_type).await?;
            return Ok(Self {
                operand: MatmulB::full_precision(values),
            });
        };
        let mode = QuantizationMode::from_unsigned_bits(bits).ok_or_else(|| {
            WeightMatrixError::UnsupportedConfiguration(format!("{method} bits={bits}, group_size={group_size}"))
        })?;
        // Parameters swap the weight axes once K is grouped: output-input stores [G, N], input-output stores [N, G].
        let params_layout = match layout {
            Layout::OutputInput => QuantParamsLayout::GroupOutput,
            Layout::InputOutput => QuantParamsLayout::OutputGroup,
        };

        let packing_divisor = mode.packing_divisor();
        if !columns.is_multiple_of(packing_divisor) {
            return Err(WeightMatrixError::UnsupportedConfiguration(format!(
                "stored columns {columns} are not divisible by packing divisor {packing_divisor}"
            )));
        }
        let codes = tree.read_buffer("weights", &[rows, columns / packing_divisor], mode.storage_type()).await?;
        let params = QuantParams::new(params_layout, rows, columns.div_ceil(group_size));
        let scale_shape = params.scale_shape();
        let scales = tree.read_buffer("scales", &scale_shape, data_type).await?;
        let offset = match method {
            QuantizationMethod::ScaleBias => {
                AffineOffset::Biases(tree.read_buffer("biases", &scale_shape, data_type).await?)
            },
            QuantizationMethod::ScaleZeroPoint => AffineOffset::ZeroPoints(
                tree.read_buffer("zero_points", &params.zero_point_shape(mode), mode.storage_type()).await?,
            ),
            QuantizationMethod::ScaleSymmetric => AffineOffset::Symmetric,
        };

        Ok(Self {
            operand: MatmulB::Affine {
                codes,
                quantization: AffineQuantization {
                    scales,
                    offset,
                    params,
                    mode,
                    group_size,
                    signed_codes: false,
                },
                weights_layout: Default::default(),
            },
        })
    }

    pub fn optimize_weights_layout<E>(
        &mut self,
        optimize: impl FnOnce(&mut B::GlobalGpuBuffer) -> Result<(WeightsLayout<B>, bool), E>,
    ) -> Result<(), E> {
        if self.operand.weights_layout() != WeightsLayout::<B>::default() {
            return Ok(());
        }
        match &mut self.operand {
            MatmulB::FullPrecision {
                values,
                weights_layout,
            } => (*weights_layout, _) = optimize(values)?,
            MatmulB::Affine {
                codes,
                quantization,
                weights_layout,
            } => {
                (*weights_layout, quantization.signed_codes) = optimize(codes)?;
            },
            MatmulB::Trellis {
                ..
            } => {},
        }
        Ok(())
    }
}
