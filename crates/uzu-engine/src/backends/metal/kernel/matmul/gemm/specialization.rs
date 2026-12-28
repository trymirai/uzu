use crate::backends::{
    common::{
        gpu_types::gemm::{GemmBPrologueKind, GemmDTransform},
        kernel::{activation_transform::ACTIVATION_SCALE_GROUP_SIZE, matmul::MatmulShape},
    },
    metal::{
        gpu_types::gemm::{GemmAPrologueKind, GemmAlignment, GemmBLayout, GemmTiling},
        kernel::matmul::{
            gemm::{GemmEngine, GemmPlan, GemmSpecializationError, policy},
            weights::WeightSpec,
        },
    },
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GemmSpecialization {
    pub tiling: GemmTiling,
    pub use_mxu: bool,
    pub stage_rht: bool,
    pub stream_weights: bool,
    pub output_transform: GemmDTransform,
    pub alignment: GemmAlignment,
    pub transpose_b: bool,
    pub a_prologue: GemmAPrologueKind,
    pub weights: WeightSpec,
    pub gemm_b_layout: GemmBLayout,
    pub hoist_row_metadata: bool,
    pub a_group_size: Option<u32>,
}

impl GemmSpecialization {
    pub fn from_plan(
        plan: GemmPlan,
        shape: MatmulShape,
        gemm_b_layout: GemmBLayout,
        output_transform: GemmDTransform,
        alignment: GemmAlignment,
        a_prologue: GemmAPrologueKind,
        a_group_size: Option<u32>,
        row_scaled_weights: bool,
    ) -> Result<Self, GemmSpecializationError> {
        let use_mxu = plan.engine == GemmEngine::Mxu;
        let weights = WeightSpec::new(shape.b).ok_or(GemmSpecializationError::TrellisWeights)?;
        let specialization = Self {
            weights,
            tiling: plan.tiling,
            use_mxu,
            stage_rht: policy::stage_rht(plan, shape, output_transform),
            // A single M tile reads each packet once. Preserve L2 for data shared across dispatches.
            stream_weights: shape.m <= 16
                && gemm_b_layout == GemmBLayout::MxuTiled
                && weights.bits == 8
                && plan.tiling == GemmTiling::Tile16x32x256_Simdgroups1x1x4,
            output_transform,
            alignment,
            transpose_b: shape.b_transpose,
            a_prologue,
            gemm_b_layout,
            hoist_row_metadata: row_scaled_weights
                && matches!(a_prologue, GemmAPrologueKind::Int8Symmetric | GemmAPrologueKind::PackedHalf)
                && weights.kind == GemmBPrologueKind::ScaleBiasDequant,
            a_group_size,
        };
        specialization.validate()?;
        Ok(specialization)
    }

    fn validate(&self) -> Result<(), GemmSpecializationError> {
        let valid_activation_group = match self.a_prologue {
            GemmAPrologueKind::FullPrecision => self.a_group_size.is_none(),
            GemmAPrologueKind::Int8Symmetric => self.a_group_size == Some(ACTIVATION_SCALE_GROUP_SIZE),
            GemmAPrologueKind::PackedHalf => self.a_group_size.is_none(),
        };
        if !valid_activation_group {
            return Err(GemmSpecializationError::InvalidAGroupSize {
                a_group_size: self.a_group_size,
            });
        }
        if self.use_mxu != self.tiling.is_mxu_variant() {
            return Err(GemmSpecializationError::TilingUseMxuMismatch {
                tiling: self.tiling,
                use_mxu: self.use_mxu,
            });
        }
        if self.weights.kind != GemmBPrologueKind::FullPrecision && !self.transpose_b {
            return Err(GemmSpecializationError::QuantizedRequiresTransposedB);
        }
        Ok(())
    }
}
