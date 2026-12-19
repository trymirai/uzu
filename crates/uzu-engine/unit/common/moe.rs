use half::{bf16, f16};
use rand::{RngExt, rngs::SmallRng};

use crate::{
    backends::common::{Backend, gpu_types::moe::MoeExpertFormat, kernel::matmul::TailBitingEncoding},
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
            MoeExpertFormat::MiraiS => panic!("use ProjectionParameters::mirai_s for MiraiS"),
            MoeExpertFormat::Nvfp4 => Self {
                scales: (0..experts * rows * (cols / 16)).map(|_| rng.random_range(0u8..=126)).collect(),
                zero_points: None,
                global_scales: Some((0..experts).map(|_| rng.random_range(0.0002..0.0008)).collect()),
            },
        }
    }

    pub fn mirai_s(
        rng: &mut SmallRng,
        rows: usize,
        cols: usize,
        encodings: &[TailBitingEncoding],
    ) -> (Vec<u8>, Self) {
        let total_words: u32 = encodings.iter().map(|e| e.layout.code_words(rows as u32, cols as u32)).sum();
        let codes: Vec<u32> = (0..total_words).map(|_| rng.random()).collect();
        let scales: Vec<f16> =
            (0..encodings.len() * rows).map(|_| f16::from_f32(rng.random_range(0.01..0.05))).collect();
        (
            bytemuck::cast_slice(&codes).to_vec(),
            Self {
                scales: bytemuck::cast_slice(&scales).to_vec(),
                zero_points: None,
                global_scales: None,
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
