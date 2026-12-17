use half::{bf16, f16};
use rand::{RngExt, rngs::SmallRng};

use crate::{
    backends::common::{
        Backend,
        gpu_types::moe::MoeExpertFormat,
        kernel::matmul::{TrellisFormat, tail_biting_trellis::TailBitingTrellisCode},
    },
    tests::helpers::create_buffer_with_data,
};

pub struct ProjectionParameters {
    pub scales: Vec<u8>,
    pub zero_points: Option<Vec<u8>>,
    pub global_scales: Option<Vec<f32>>,
}

pub struct ProjectionBuffers<B: Backend> {
    pub scales: B::GlobalGpuBuffer,
    pub zero_points: Option<B::GlobalGpuBuffer>,
    pub global_scales: Option<B::GlobalGpuBuffer>,
}

impl ProjectionParameters {
    pub fn random(
        rng: &mut SmallRng,
        format: MoeExpertFormat,
        experts: usize,
        rows: usize,
        cols: usize,
    ) -> Self {
        match format {
            MoeExpertFormat::MiraiM => {
                let count = experts * rows.next_multiple_of(4) * cols.div_ceil(64);
                let scales = (0..count)
                    .flat_map(|_| bf16::from_f32(rng.random_range(-1.0..1.0) / 256.0).to_le_bytes())
                    .collect();
                Self {
                    scales,
                    zero_points: Some((0..count / 2).map(|_| rng.random()).collect()),
                    global_scales: None,
                }
            },
            MoeExpertFormat::MiraiS => unreachable!("trellis experts come from trellis_projection"),
            MoeExpertFormat::TailBitingTrellis => {
                unreachable!("tail-biting trellis experts have no random projection here")
            },
            MoeExpertFormat::Nvfp4 => Self {
                scales: (0..experts * rows * (cols / 16)).map(|_| rng.random_range(0u8..=126)).collect(),
                zero_points: None,
                global_scales: Some((0..experts).map(|_| rng.random_range(0.0002..0.0008)).collect()),
            },
        }
    }

    pub fn trellis_projection(
        rng: &mut SmallRng,
        experts: usize,
        rows: usize,
        cols: usize,
        row_scale: f32,
        bits: impl Fn(usize) -> u32,
    ) -> (Vec<u8>, Self) {
        let mut table = Vec::with_capacity(2 * experts);
        let mut bytes = 0u32;
        for expert in 0..experts {
            let format = TrellisFormat {
                vector_width: 2,
                transition_bits: bits(expert),
                restart_columns: None,
            };
            table.extend([bytes, format.transition_bits]);
            bytes += rows as u32 * format.code_row_bytes(cols as u32);
        }
        let row_scales: Vec<f32> = (0..experts * rows).map(|_| rng.random_range(0.5f32..1.5) * row_scale).collect();
        (
            (0..bytes).map(|_| rng.random()).collect(),
            Self {
                scales: bytemuck::cast_slice(&row_scales).to_vec(),
                zero_points: Some(bytemuck::cast_slice(&table).to_vec()),
                global_scales: None,
            },
        )
    }

    // `load_tail_biting_projection`'s layout; any word stream is a valid tail-biting trellis matrix.
    pub fn tail_biting_projection(
        rng: &mut SmallRng,
        experts: usize,
        rows: usize,
        cols: usize,
        code_scale: f32,
        code: impl Fn(usize) -> usize,
    ) -> (Vec<u8>, Self) {
        let mut table = Vec::with_capacity(2 * experts);
        let mut words = 0u32;
        for expert in 0..experts {
            let code = TailBitingTrellisCode::ALL[code(expert)];
            table.extend([words, code as u32]);
            words += code.matrix_words(rows as u32, cols as u32) as u32;
        }
        let row_scales: Vec<f16> = (0..experts * rows).map(|_| f16::from_f32(rng.random_range(0.5f32..1.5))).collect();
        (
            (0..4 * words).map(|_| rng.random()).collect(),
            Self {
                scales: bytemuck::cast_slice(&row_scales).to_vec(),
                zero_points: Some(bytemuck::cast_slice(&table).to_vec()),
                global_scales: Some((0..experts).map(|_| rng.random_range(0.5f32..1.5) * code_scale).collect()),
            },
        )
    }

    pub fn upload<B: Backend>(
        &self,
        context: &B::Context,
    ) -> ProjectionBuffers<B> {
        ProjectionBuffers {
            scales: create_buffer_with_data::<B, _>(context, &self.scales),
            zero_points: self.zero_points.as_ref().map(|p| create_buffer_with_data::<B, _>(context, p)),
            global_scales: self.global_scales.as_ref().map(|p| create_buffer_with_data::<B, _>(context, p)),
        }
    }

    pub fn bytes(&self) -> usize {
        self.scales.len()
            + self.zero_points.as_ref().map_or(0, Vec::len)
            + self.global_scales.as_ref().map_or(0, |s| s.len() * size_of::<f32>())
    }
}

/// The `[up, down]` codebooks of every trellis expert.
pub fn trellis_codebooks() -> [f32; 10] {
    std::array::from_fn(|i| [1.0, -1.5769348, -1.4910126, -1.5769348, -1.4910126][i % 5] / 19.183672)
}
