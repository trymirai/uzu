use serde::{Deserialize, Serialize};

#[cfg(any(backend = "webgpu", backend = "vulkan"))]
use crate::backends::common::kernel::Unsupported;
use crate::{
    backends::common::{Backend, BufferMut, BufferRef, Encoder},
    utils::strict_serde::DeserializeStrict,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "f32", into = "f32")]
pub enum TailBitingTrellisCode {
    Bits1,
    Bits1p5,
    Bits2,
    Bits2p5,
    Bits3,
    Bits3p5,
    Bits4,
    Bits5,
    Bits6,
}

impl TryFrom<f32> for TailBitingTrellisCode {
    type Error = String;

    fn try_from(bits_per_weight: f32) -> Result<Self, String> {
        Self::ALL
            .into_iter()
            .find(|code| f32::from(*code) == bits_per_weight)
            .ok_or_else(|| format!("unsupported tail-biting trellis bits_per_weight: {bits_per_weight}"))
    }
}

impl From<TailBitingTrellisCode> for f32 {
    fn from(code: TailBitingTrellisCode) -> f32 {
        [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0][code as usize]
    }
}

impl<'de> DeserializeStrict<'de> for TailBitingTrellisCode {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TailBitingTrellisCodeSpec {
    pub l: u32,
    pub coarse_bits: u32,
    pub fine_bits: u32,
    pub one_multiply: bool,
    pub coarse_scale: u32,
    pub fine_scale: u32,
    pub centre256: u32,
}

impl TailBitingTrellisCodeSpec {
    const fn new(
        l: u32,
        coarse_bits: u32,
        fine_bits: u32,
        one_multiply: bool,
        coarse_scale: u32,
        fine_scale: u32,
        centre256: u32,
    ) -> Self {
        Self {
            l,
            coarse_bits,
            fine_bits,
            one_multiply,
            coarse_scale,
            fine_scale,
            centre256,
        }
    }

    pub const fn coarse_words(self) -> u32 {
        2 * self.coarse_bits
    }

    pub const fn words(self) -> u32 {
        self.coarse_words() + 8 * self.fine_bits
    }
}

impl TailBitingTrellisCode {
    pub const ALL: [Self; 9] = [
        Self::Bits1,
        Self::Bits1p5,
        Self::Bits2,
        Self::Bits2p5,
        Self::Bits3,
        Self::Bits3p5,
        Self::Bits4,
        Self::Bits5,
        Self::Bits6,
    ];

    pub const fn spec(self) -> TailBitingTrellisCodeSpec {
        const SPECS: [TailBitingTrellisCodeSpec; 9] = [
            TailBitingTrellisCodeSpec::new(24, 4, 0, false, 0, 0, 32347),
            TailBitingTrellisCodeSpec::new(24, 6, 0, false, 0, 0, 32347),
            TailBitingTrellisCodeSpec::new(32, 8, 0, false, 0, 0, 32347),
            TailBitingTrellisCodeSpec::new(32, 10, 0, false, 0, 0, 32347),
            TailBitingTrellisCodeSpec::new(32, 12, 0, false, 0, 0, 32347),
            TailBitingTrellisCodeSpec::new(24, 6, 2, true, 1, 4, 5376),
            TailBitingTrellisCodeSpec::new(32, 8, 2, false, 1, 4, 7296),
            TailBitingTrellisCodeSpec::new(32, 8, 3, false, 4, 7, 29312),
            TailBitingTrellisCodeSpec::new(32, 8, 4, false, 4, 3, 28800),
        ];
        SPECS[self as usize]
    }

    pub const fn matrix_words(
        self,
        n: u32,
        k: u32,
    ) -> u64 {
        (n as u64 / 16) * (k as u64 / 16) * self.spec().words() as u64
    }
}

pub const GEMV_MAX_ROWS: u32 = 8;
pub const OUTPUT_BLOCK: u32 = 128;

pub fn input_block(columns: u32) -> u32 {
    columns.isolate_lowest_one().min(4096)
}

#[derive(Clone, Copy)]
pub struct TailBitingTrellisMatrix<T> {
    pub codes: T,
    pub row_scales: T,
    pub code: TailBitingTrellisCode,
    pub code_scale: f32,
    pub rows: u32,
    pub columns: u32,
}

/// Four steps of `W x = s_out * H_out(W~ H_in(s_in * x))` over bf16 activations and bit-packed u32 signs.
pub trait TailBitingTrellisKernel<B: Backend>: Sized + Send + Sync {
    fn new(context: &B::Context) -> Result<Self, B::Error>;

    fn encode_rotate_input(
        &self,
        input: impl BufferRef<B>,
        signs: impl BufferRef<B>,
        rotated: impl BufferMut<B>,
        sums: impl BufferMut<B>,
        rows: u32,
        columns: u32,
        command_buffer: &mut Encoder<B>,
    ) -> Result<(), B::Error>;

    fn gemv_takes_any_rows(
        &self,
        columns: u32,
    ) -> bool;

    fn encode_gemv(
        &self,
        matrix: TailBitingTrellisMatrix<impl BufferRef<B>>,
        rotated: impl BufferRef<B>,
        sums: impl BufferRef<B>,
        output_signs: impl BufferRef<B>,
        output: impl BufferMut<B>,
        rows: u32,
        row_stride: u32,
        command_buffer: &mut Encoder<B>,
    ) -> Result<(), B::Error>;

    fn encode_decode(
        &self,
        matrix: TailBitingTrellisMatrix<impl BufferRef<B>>,
        weights: impl BufferMut<B>,
        command_buffer: &mut Encoder<B>,
    ) -> Result<(), B::Error>;

    fn encode_rotate_output(
        &self,
        values: impl BufferMut<B>,
        signs: impl BufferRef<B>,
        rows: u32,
        columns: u32,
        row_stride: u32,
        command_buffer: &mut Encoder<B>,
    ) -> Result<(), B::Error>;
}

#[cfg(any(backend = "webgpu", backend = "vulkan"))]
impl<B: Backend> TailBitingTrellisKernel<B> for Unsupported<B> {
    fn new(_context: &B::Context) -> Result<Self, B::Error> {
        panic!("tail-biting trellis matrices are only supported on Metal and CPU")
    }

    fn encode_rotate_input(
        &self,
        _input: impl BufferRef<B>,
        _signs: impl BufferRef<B>,
        _rotated: impl BufferMut<B>,
        _sums: impl BufferMut<B>,
        _rows: u32,
        _columns: u32,
        _command_buffer: &mut Encoder<B>,
    ) -> Result<(), B::Error> {
        match self.never {}
    }

    fn gemv_takes_any_rows(
        &self,
        _columns: u32,
    ) -> bool {
        match self.never {}
    }

    fn encode_gemv(
        &self,
        _matrix: TailBitingTrellisMatrix<impl BufferRef<B>>,
        _rotated: impl BufferRef<B>,
        _sums: impl BufferRef<B>,
        _output_signs: impl BufferRef<B>,
        _output: impl BufferMut<B>,
        _rows: u32,
        _row_stride: u32,
        _command_buffer: &mut Encoder<B>,
    ) -> Result<(), B::Error> {
        match self.never {}
    }

    fn encode_decode(
        &self,
        _matrix: TailBitingTrellisMatrix<impl BufferRef<B>>,
        _weights: impl BufferMut<B>,
        _command_buffer: &mut Encoder<B>,
    ) -> Result<(), B::Error> {
        match self.never {}
    }

    fn encode_rotate_output(
        &self,
        _values: impl BufferMut<B>,
        _signs: impl BufferRef<B>,
        _rows: u32,
        _columns: u32,
        _row_stride: u32,
        _command_buffer: &mut Encoder<B>,
    ) -> Result<(), B::Error> {
        match self.never {}
    }
}
