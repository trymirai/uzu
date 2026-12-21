use derive_more::Display;
use uzu_engine_macros::gpu_type;

use crate::backends::{
    common::{BufferMut, GpuBuffer, gpu_types::moe::MoeExpertFormat},
    metal::Metal,
};

#[repr(C)]
#[derive(Debug, Display, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MoeMatmul {
    Simd,
    SimdMat8x8x8,
    Mxu16x16x16,
    Mxu8x16x16,
}

impl MoeMatmul {
    pub fn is_mxu(self) -> bool {
        matches!(self, Self::Mxu16x16x16 | Self::Mxu8x16x16)
    }

    pub fn tgm_floats(
        self,
        batch_dim: u32,
        format: MoeExpertFormat,
    ) -> u32 {
        let max_rows = match self {
            Self::Mxu16x16x16 | Self::Mxu8x16x16 => 32,
            Self::SimdMat8x8x8 => 16,
            Self::Simd => 4,
        };
        let stride = if format == MoeExpertFormat::MiraiS {
            128
        } else {
            64
        };
        batch_dim.clamp(4, max_rows) * stride
    }

    pub fn router_token_tiles(
        self,
        batch_dim: u32,
    ) -> u32 {
        if self.is_mxu() {
            if batch_dim <= 128 {
                batch_dim.div_ceil(16)
            } else {
                batch_dim.div_ceil(32)
            }
        } else {
            batch_dim.div_ceil(16)
        }
    }

    pub fn router_expert_tiles(
        self,
        num_routed: u32,
    ) -> u32 {
        if self.is_mxu() {
            num_routed.div_ceil(16)
        } else {
            num_routed.div_ceil(8)
        }
    }

    pub fn staged_gate_up_tgm_floats(
        self,
        format: MoeExpertFormat,
        grouped: bool,
        int8_mxu: bool,
    ) -> u32 {
        if format == MoeExpertFormat::MiraiS {
            // Stores up + gate as bfloat (256 bfloat = 128 floats per token) to stay <= 16 KiB (4 TGs/core on M5).
            if !grouped {
                128
            } else if self.is_mxu() {
                32 * 128
            } else {
                16 * 128
            }
        } else if !grouped {
            64
        } else if int8_mxu {
            32 * 128
        } else if self.is_mxu() {
            32 * 64
        } else {
            16 * 64
        }
    }

    pub fn staged_gate_up_workers(
        self,
        grouped: bool,
        int8_mxu: bool,
        gpu_core_count: u32,
    ) -> u32 {
        let workers_per_core = if grouped && int8_mxu && gpu_core_count >= 20 {
            8
        } else {
            4
        };
        workers_per_core * gpu_core_count
    }

    pub fn staged_down_tgm_floats(
        self,
        format: MoeExpertFormat,
        grouped: bool,
    ) -> u32 {
        if format != MoeExpertFormat::MiraiS {
            1
        } else if !grouped {
            128
        } else if self.is_mxu() {
            32 * 128
        } else {
            16 * 128
        }
    }

    pub fn staged_down_workers(
        self,
        format: MoeExpertFormat,
        grouped: bool,
        gpu_core_count: u32,
    ) -> u32 {
        let workers_per_core = if format == MoeExpertFormat::MiraiS && grouped && self.is_mxu() && gpu_core_count >= 20
        {
            8
        } else {
            4
        };
        workers_per_core * gpu_core_count
    }
}

#[gpu_type]
pub struct MoeScratch<'a, S: GpuBuffer<Metal>, ExpertIds: BufferMut<Metal>> {
    #[buffer(atomic, type = f32)]
    pub logits: Option<&'a mut S>,
    #[buffer(atomic, type = f32)]
    pub down_accum: &'a mut S,
    #[buffer(coherent, type = u32)]
    pub routed_work: Option<&'a mut S>,
    #[buffer(coherent, type = u32)]
    pub grouped_pairs: Option<&'a mut S>,
    #[buffer(coherent, type = u32)]
    pub expert_ids: ExpertIds,
    #[buffer(coherent, type = f32)]
    pub expert_scores: &'a mut S,
    #[buffer(coherent, type = bf16)]
    pub hidden_output: &'a mut S,
    #[buffer(coherent, type = u8)]
    pub rotated_input: Option<&'a mut S>,
    #[buffer(coherent, type = f32)]
    pub input_scales: Option<&'a mut S>,
    #[buffer(coherent, type = f32)]
    pub hidden_scales: Option<&'a mut S>,
    #[buffer(coherent, type = bf16)]
    pub up_gate_tmp: Option<&'a mut S>,
}
