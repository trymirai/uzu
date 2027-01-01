use thiserror::Error;

use crate::{
    backends::{
        common::{
            gpu_types::{
                gemm::GemmDTransform, hadamard_order::HADAMARD_TRANSFORM_BLOCK_SIZE,
                quantization_method::QuantizationMethod,
            },
            kernel::{
                activation_transform::ACTIVATION_SCALE_GROUP_SIZE,
                matmul::{ActivationFormat, AffineFormat, MatmulShape, TrellisLayout, WeightFormat},
            },
        },
        metal::{
            gpu_types::gemm::{GemmBLayout, GemmTiling},
            kernel::matmul::{
                gemm::{GemmEngine, GemmPlan, policy},
                weight_block_k,
            },
        },
    },
    data_type::DataType,
};

const TRELLIS_K_STEP: u32 = 64;

#[derive(Clone, Copy)]
pub struct GemmProblem {
    shape: MatmulShape,
    weights_data_type: DataType,
    output_data_type: DataType,
    supports_mxu: bool,
    gpu_core_count: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Error)]
pub enum GemmPlanError {
    #[error("MXU engine is not available for this GEMM")]
    MxuUnavailable,
    #[error("GEMM input layout is unsupported: {0}")]
    UnsupportedLayout(&'static str),
}

/// Activation format, tiling and K alignment of the small-M GEMM for W4 and W8 (group 32 or 64) and W2 (group 128).
pub fn small_m_weights(q: AffineFormat) -> Option<(ActivationFormat, GemmTiling, u32)> {
    let bits = q.bits;
    let group_size = weight_block_k(q);
    let packed_half = ActivationFormat::PackedHalf {
        block_k: group_size,
        bits,
    };
    match (q.method, bits, group_size) {
        (QuantizationMethod::ScaleBias, 2, 128) => Some((packed_half, GemmTiling::Tile8x32x128_Simdgroups1x2x4, 512)),
        (QuantizationMethod::ScaleZeroPoint | QuantizationMethod::ScaleBias, 4, 32 | 64) => {
            Some((packed_half, GemmTiling::Tile8x32x64_Simdgroups1x2x4, 512))
        },
        (QuantizationMethod::ScaleSymmetric, 4, 64) => {
            Some((packed_half, GemmTiling::Tile8x32x64_Simdgroups1x2x4, 512))
        },
        (QuantizationMethod::ScaleSymmetric, 8, 32 | 64) => {
            Some((ActivationFormat::Bf16, GemmTiling::Tile8x32x128_Simdgroups1x2x4, 256))
        },
        _ => None,
    }
}

pub fn small_batch_format(
    shape: MatmulShape,
    layout: GemmBLayout,
) -> Option<(ActivationFormat, GemmTiling)> {
    let WeightFormat::Affine(q) = shape.b else {
        return None;
    };
    let (activation, row_major_tiling, k_alignment) = small_m_weights(q)?;
    let tiling = match layout {
        GemmBLayout::RowMajor => row_major_tiling,
        GemmBLayout::InterleavedRows if q.bits == 4 => GemmTiling::Tile8x32x64_Simdgroups1x1x4,
        _ => return None,
    };
    (shape.b_transpose
        && !shape.gathered
        && shape.b_leading_dimension.is_none()
        && shape.k.is_multiple_of(k_alignment)
        && (!shape.d_transform.contains(GemmDTransform::RHT) || shape.n.is_multiple_of(HADAMARD_TRANSFORM_BLOCK_SIZE)))
    .then_some((activation, tiling))
}

impl GemmProblem {
    pub fn new(
        shape: MatmulShape,
        weights_data_type: DataType,
        output_data_type: DataType,
        supports_mxu: bool,
        gpu_core_count: u32,
    ) -> Self {
        Self {
            shape,
            weights_data_type,
            output_data_type,
            supports_mxu,
            gpu_core_count,
        }
    }

    pub fn select_plan(self) -> GemmPlan {
        let engine = if self.supports_mxu && mxu_is_eligible(self.shape) {
            GemmEngine::Mxu
        } else {
            GemmEngine::Simdgroup
        };

        self.plan_for_engine(engine)
    }

    pub fn plan_for_engine(
        self,
        engine: GemmEngine,
    ) -> GemmPlan {
        let shape = self.shape;
        if engine == GemmEngine::Simdgroup
            && let Some((tiling, target)) = policy::simdgroup_quant_tile16(shape, self.gpu_core_count)
        {
            let plan = self.finish_plan(engine, tiling, target);
            if plan.split_k >= policy::SIMDGROUP_QUANT_TILE16_SPLIT_K_MIN {
                return plan;
            }
        }
        let (tiling, target) = if let WeightFormat::Trellis(layout) = shape.b {
            policy::trellis_tile(shape, layout, engine, self.gpu_core_count)
        } else {
            let tiling = select_tiling(shape, engine);
            (tiling, policy::split_k_target_tiles(shape, tiling))
        };
        self.finish_plan(engine, tiling, target)
    }

    pub fn small_batch_plan(
        self,
        layout: GemmBLayout,
    ) -> Option<GemmPlan> {
        let (activation, tiling) = small_batch_format(self.shape, layout)?;
        let plan = self.finish_plan(GemmEngine::Simdgroup, tiling, policy::split_k_target_tiles(self.shape, tiling));
        let partition_alignment = if plan.split_k == 1 {
            256
        } else {
            tiling.simdgroups_k() * tiling.block_k()
        };
        (self.shape.a == activation
            && (2..=8).contains(&self.shape.m)
            && (self.shape.m >= 4 || matches!(self.shape.b, WeightFormat::Affine(q) if q.bits == 2))
            && self.shape.k.is_multiple_of(partition_alignment * plan.split_k))
        .then_some(plan)
    }

    pub fn validate_engine(
        &self,
        engine: GemmEngine,
    ) -> Result<(), GemmPlanError> {
        if engine == GemmEngine::Mxu && !self.supports_mxu {
            return Err(GemmPlanError::MxuUnavailable);
        }
        match self.shape.b {
            WeightFormat::Affine(_) if !self.shape.b_transpose || self.shape.b_leading_dimension.is_some() => {
                Err(GemmPlanError::UnsupportedLayout("quantized weights require transposed contiguous B"))
            },
            WeightFormat::Trellis(TrellisLayout::Open(_)) if !self.shape.k.is_multiple_of(TRELLIS_K_STEP) => {
                Err(GemmPlanError::UnsupportedLayout("Trellis K must be divisible by 64"))
            },
            WeightFormat::Trellis(TrellisLayout::TailBiting(_))
                if engine == GemmEngine::Mxu && !mxu_is_eligible(self.shape) =>
            {
                Err(GemmPlanError::UnsupportedLayout("unsupported trellis encoding or K for MXU"))
            },
            _ => Ok(()),
        }
    }

    fn finish_plan(
        &self,
        engine: GemmEngine,
        tiling: GemmTiling,
        target_tiles: u32,
    ) -> GemmPlan {
        GemmPlan {
            engine,
            tiling,
            split_k: self.select_split_k(engine, tiling, target_tiles),
        }
    }

    fn select_split_k(
        &self,
        engine: GemmEngine,
        tiling: GemmTiling,
        target_tiles: u32,
    ) -> u32 {
        let shape = self.shape;
        let splittable = shape.is_affine() || (shape.b_transpose && shape.b_leading_dimension.is_none());
        if !splittable
            || !self.split_k_output_supported()
            || (matches!(shape.b, WeightFormat::Affine(q) if q.bits == 2)
                && tiling == GemmTiling::Tile8x32x128_Simdgroups1x2x4)
            || tiling == GemmTiling::Tile8x32x64_Simdgroups1x1x4
        {
            return 1;
        }
        let base_tiles = shape.n.div_ceil(tiling.block_n()).saturating_mul(shape.m.div_ceil(tiling.block_m()));
        // The split-K reduce reads four partial sums at a time.
        let outputs = if matches!(shape.b, WeightFormat::Trellis(_)) {
            u64::from(shape.n)
        } else {
            u64::from(shape.m) * u64::from(shape.n)
        };
        if base_tiles == 0 || !outputs.is_multiple_of(4) {
            return 1;
        }
        let Some(step) = outer_block_k(shape, engine, tiling) else {
            return 1;
        };
        let align = if shape.is_open_trellis() {
            TRELLIS_K_STEP
        } else {
            step.max(ACTIVATION_SCALE_GROUP_SIZE) * tiling.simdgroups_k()
        };
        // The four K simdgroups of this tile already split K inside a threadgroup: once every core has a tile, a
        // split across threadgroups only adds the partial buffer and the reduce dispatch.
        if tiling == GemmTiling::Tile16x32x256_Simdgroups1x1x4 && base_tiles >= self.gpu_core_count {
            return 1;
        }
        let mut max_split_k = (target_tiles / base_tiles).max(1).min((shape.k / align).max(1));
        if matches!(shape.a, ActivationFormat::Int8(_)) && engine == GemmEngine::Mxu && tiling.block_k() != 0 {
            max_split_k = max_split_k.min((shape.k / tiling.block_k()).max(1));
        }
        let split_k = largest_even_split(shape.k, align, max_split_k);
        // With three output tiles per core, W8 and ScaleBias benefit from avoiding RHT partials.
        let direct_rht = engine == GemmEngine::Mxu
            && shape.a_is_quantized()
            && shape.d_transform.contains(GemmDTransform::RHT)
            && matches!(shape.b, WeightFormat::Affine(q) if q.bits == 8 || q.method == QuantizationMethod::ScaleBias);
        if split_k == 2 && direct_rht && base_tiles >= self.gpu_core_count.saturating_mul(3) {
            return 1;
        }
        split_k
    }

    fn split_k_output_supported(&self) -> bool {
        let mut output_transform = self.shape.d_transform;
        if self.shape.is_affine()
            && output_transform.contains(GemmDTransform::RHT)
            && output_transform.contains(GemmDTransform::BIAS)
        {
            output_transform.remove(GemmDTransform::BIAS);
        }
        !output_transform.contains(GemmDTransform::BIAS)
            || (self.shape.n.is_multiple_of(4) && self.weights_data_type == self.output_data_type)
    }
}

pub fn outer_block_k(
    shape: MatmulShape,
    engine: GemmEngine,
    tiling: GemmTiling,
) -> Option<u32> {
    let step = match (engine, shape.b) {
        (GemmEngine::Mxu, WeightFormat::Trellis(_)) => TRELLIS_K_STEP,
        (GemmEngine::Mxu, WeightFormat::Affine(q)) => weight_block_k(q),
        _ => tiling.block_k(),
    };
    (step != 0).then_some(step)
}

/// The largest split up to `max_split_k` that gives every part the same number of whole `align` steps.
fn largest_even_split(
    k: u32,
    align: u32,
    max_split_k: u32,
) -> u32 {
    let mut split_k = max_split_k;
    while split_k > 1 && !k.is_multiple_of(split_k * align) {
        split_k -= 1;
    }
    split_k
}

fn mxu_is_eligible(shape: MatmulShape) -> bool {
    if let WeightFormat::Trellis(TrellisLayout::TailBiting(layout)) = shape.b {
        // Only fine codes have centered levels that fit exactly in BF16. Int8 products keep the levels as integers.
        // Single rows decode faster on SIMD groups, except at three fine bits.
        let fine = layout.fine_bits == 3 || (layout.fine_bits != 0 && shape.m > 1);
        return (fine || shape.a_is_quantized()) && shape.k.is_multiple_of(TRELLIS_K_STEP);
    }
    if shape.a_is_quantized() || !shape.is_affine() {
        return true;
    }
    shape.b_transpose
        && shape.b_leading_dimension.is_none()
        && shape.k.is_multiple_of(policy::mxu_mn_tile(shape.a_is_quantized(), shape.m, shape.n).block_k())
}

fn select_tiling(
    shape: MatmulShape,
    engine: GemmEngine,
) -> GemmTiling {
    match (engine, shape.b) {
        (GemmEngine::Simdgroup, WeightFormat::Affine(_)) => policy::simdgroup_quant_tile(shape.m),
        (GemmEngine::Simdgroup, _) => GemmTiling::Tile64x32x32_Simdgroups2x2,
        (GemmEngine::Mxu, WeightFormat::Affine(q)) if shape.a_is_quantized() => {
            let tiling = policy::mxu_int8_gemm_tile(shape.m, shape.n, q.bits);
            let weight_group_k = weight_block_k(q);
            let simdgroup_k_alignment = tiling.simdgroups_k() * weight_group_k;
            if tiling.simdgroups_k() > 1 && !shape.k.is_multiple_of(simdgroup_k_alignment) {
                GemmTiling::Tile16x32x256_Simdgroups1x1
            } else {
                tiling
            }
        },
        (GemmEngine::Mxu, WeightFormat::Affine(_)) => policy::mxu_mn_tile(false, shape.m, shape.n),
        (GemmEngine::Mxu, _) if shape.b_transpose => policy::mxu_fp_tile(shape.m, shape.n, shape.k),
        (GemmEngine::Mxu, _) => policy::mxu_mn_tile(false, shape.m, shape.n),
    }
}

#[cfg(test)]
#[path = "../../../../../../unit/backends/metal/kernel/matmul/gemm/selection_test.rs"]
mod tests;
