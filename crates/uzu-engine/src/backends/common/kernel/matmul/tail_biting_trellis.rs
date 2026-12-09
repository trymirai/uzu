//! Tail-biting trellis matrices: 16 x 16 tiles in row-major tile order, each one tail-biting trellis path stored as a
//! circular MSB-first stream of the code's words, plus f16 row scales and one `code_scale` per matrix.
//!
//! Step `t` (0..64) of tile `(i, j)` holds values `4t..4t+3`: row `16i + t / 4`, columns `16j + 4 (t % 4)..+3`. It
//! reads the `L`-bit state window that ends just before stream bit `(t + 1) * coarse_bits`, modulo the stream length;
//! its phase is `t % 4`. A weight in the stored (rotated) basis is `(q - centre) * code_scale * row_scale`.
//!
//! [`decode_tile`] is the reference decoder for one tile: the CPU backend's oracle, and what the Metal decode is
//! tested against.

use serde::{Deserialize, Serialize};

use crate::{
    backends::common::{Backend, BufferMut, BufferRef, CommandBuffer, Kernels},
    utils::strict_serde::DeserializeStrict,
};

/// The seven codes, keyed by bits per weight (a JSON number in the spec), in the order the kernels index them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "f32", into = "f32")]
pub enum TailBitingTrellisCode {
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
            .ok_or_else(|| format!("no tail-biting trellis code has {bits_per_weight} bits per weight"))
    }
}

impl From<TailBitingTrellisCode> for f32 {
    fn from(code: TailBitingTrellisCode) -> f32 {
        [2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0][code as usize]
    }
}

impl<'de> DeserializeStrict<'de> for TailBitingTrellisCode {}

/// One code's constants.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TailBitingTrellisCodeSpec {
    /// State window bits.
    pub l: u32,
    /// Path bits per step: the whole step for hash codes, the coarse part for split codes.
    pub coarse_bits: u32,
    /// Uncoded fine bits per value; 0 for hash codes, which hash the whole state into four values.
    pub fine_bits: u32,
    /// The split code's coarse values take one multiply rather than two.
    pub one_multiply: bool,
    pub coarse_scale: u32,
    pub fine_scale: u32,
    /// `centre * 256`.
    pub centre256: u32,
}

impl TailBitingTrellisCodeSpec {
    /// u32 words per tile: coarse words then fine words.
    pub const fn words(self) -> u32 {
        self.coarse_words() + 8 * self.fine_bits
    }

    pub const fn coarse_words(self) -> u32 {
        2 * self.coarse_bits
    }
}

impl TailBitingTrellisCode {
    pub const ALL: [TailBitingTrellisCode; 7] = [
        TailBitingTrellisCode::Bits2,
        TailBitingTrellisCode::Bits2p5,
        TailBitingTrellisCode::Bits3,
        TailBitingTrellisCode::Bits3p5,
        TailBitingTrellisCode::Bits4,
        TailBitingTrellisCode::Bits5,
        TailBitingTrellisCode::Bits6,
    ];

    pub const fn spec(self) -> TailBitingTrellisCodeSpec {
        let (l, coarse_bits, fine_bits, one_multiply, coarse_scale, fine_scale, centre256) = match self {
            TailBitingTrellisCode::Bits2 => (32, 8, 0, false, 0, 0, 32347),
            TailBitingTrellisCode::Bits2p5 => (32, 10, 0, false, 0, 0, 32347),
            TailBitingTrellisCode::Bits3 => (32, 12, 0, false, 0, 0, 32347),
            TailBitingTrellisCode::Bits3p5 => (24, 6, 2, true, 1, 4, 5376),
            TailBitingTrellisCode::Bits4 => (32, 8, 2, false, 1, 4, 7296),
            TailBitingTrellisCode::Bits5 => (32, 8, 3, false, 4, 7, 29312),
            TailBitingTrellisCode::Bits6 => (32, 8, 4, false, 4, 3, 28800),
        };
        TailBitingTrellisCodeSpec {
            l,
            coarse_bits,
            fine_bits,
            one_multiply,
            coarse_scale,
            fine_scale,
            centre256,
        }
    }

    /// Stored code words of an `n x k` matrix.
    pub const fn matrix_words(
        self,
        n: u32,
        k: u32,
    ) -> u64 {
        (n as u64 / 16) * (k as u64 / 16) * self.spec().words() as u64
    }
}

const HASH_MULTIPLIERS: [u32; 4] = [0x229C_08B7, 0x1721_C301, 0x1CBE_79B1, 0xEF93_FDED];
const SPLIT_MULTIPLIERS_0: [u32; 4] = [0xA4B0_A0D3, 0x56A3_8BFB, 0x67BC_822D, 0xED74_4423];
const SPLIT_MULTIPLIERS_1: [u32; 4] = [0xCA26_0199, 0xE0A3_BAE7, 0x3054_1CA5, 0x6764_AA37];

/// MSB-first stream bit `x` of a circular stream of `bits` bits.
fn stream_bit(
    words: &[u32],
    bits: i64,
    x: i64,
) -> u32 {
    let x = x.rem_euclid(bits);
    (words[(x >> 5) as usize] >> (31 - (x & 31))) & 1
}

/// The four `q` of step `t` of a 256-value tile, packed little-endian.
fn step_word(
    code: TailBitingTrellisCode,
    tile: &[u32],
    t: u32,
) -> u32 {
    let spec = code.spec();
    let bits = i64::from(64 * spec.coarse_bits);
    let end = i64::from((t + 1) * spec.coarse_bits);
    let x = (end - i64::from(spec.l)..end).fold(0u32, |s, b| (s << 1) | stream_bit(tile, bits, b));
    let phase = (t & 3) as usize;
    if spec.fine_bits == 0 {
        let r1 = x.wrapping_mul(HASH_MULTIPLIERS[phase]);
        return (r1 & 0x8787_8787).wrapping_mul(0x11).wrapping_add(r1);
    }
    let a = x.wrapping_mul(SPLIT_MULTIPLIERS_0[phase]);
    let mut coarse = (a & 0x0F0F_0F0F) + ((a >> 4) & 0x0F0F_0F0F);
    if !spec.one_multiply {
        coarse += x.wrapping_mul(SPLIT_MULTIPLIERS_1[phase]) & 0x0F0F_0F0F;
    }
    let fine_words = &tile[spec.coarse_words() as usize..];
    let t = t as usize;
    let fine = match spec.fine_bits {
        2 => (fine_words[t >> 2] >> (2 * (t & 3))) & 0x0303_0303,
        3 => {
            let [u0, u1, u2] = [fine_words[3 * (t >> 3)], fine_words[3 * (t >> 3) + 1], fine_words[3 * (t >> 3) + 2]];
            match t & 7 {
                0 => u0 & 0x0707_0707,
                1 => (u0 >> 3) & 0x0707_0707,
                2 => u1 & 0x0707_0707,
                3 => (u1 >> 3) & 0x0707_0707,
                4 => u2 & 0x0707_0707,
                5 => (u2 >> 3) & 0x0707_0707,
                6 => ((u0 >> 6) & 0x0303_0303) | ((u1 >> 4) & 0x0404_0404),
                _ => ((u1 >> 7) & 0x0101_0101) | ((u2 >> 5) & 0x0606_0606),
            }
        },
        4 => (fine_words[t >> 1] >> (4 * (t & 1))) & 0x0F0F_0F0F,
        bits => panic!("no tail-biting trellis code has {bits} fine bits"),
    };
    spec.coarse_scale.wrapping_mul(coarse).wrapping_add(spec.fine_scale.wrapping_mul(fine))
}

/// The 256 `q` of one tile in tile order (row-major).
pub fn decode_tile(
    code: TailBitingTrellisCode,
    tile: &[u32],
) -> [u8; 256] {
    assert_eq!(tile.len(), code.spec().words() as usize);
    let mut q = [0u8; 256];
    for t in 0..64u32 {
        q[4 * t as usize..4 * t as usize + 4].copy_from_slice(&step_word(code, tile, t).to_le_bytes());
    }
    q
}

/// The `[n][k]` stored-basis weights of an `n x k` matrix: `((q - centre) * code_scale) * row_scale`, in f32.
pub fn decode_matrix(
    code: TailBitingTrellisCode,
    codes: &[u32],
    row_scales: &[half::f16],
    code_scale: f32,
    n: u32,
    k: u32,
) -> Vec<f32> {
    let words = code.spec().words() as usize;
    let tiles_per_row = (k / 16) as usize;
    assert_eq!(codes.len() as u64, code.matrix_words(n, k));
    assert_eq!(row_scales.len(), n as usize);
    let centre = code.spec().centre256 as f32 / 256.0;
    let mut weights = vec![0f32; (n * k) as usize];
    for (index, tile) in codes.chunks_exact(words).enumerate() {
        let (i, j) = (index / tiles_per_row, index % tiles_per_row);
        for (p, &q) in decode_tile(code, tile).iter().enumerate() {
            let row = 16 * i + p / 16;
            weights[row * k as usize + 16 * j + p % 16] =
                (f32::from(q) - centre) * code_scale * row_scales[row].to_f32();
        }
    }
    weights
}

/// Above this many activation rows a linear decodes its weights to bf16 and runs the dense GEMM instead of the GEMV.
pub const GEMV_MAX_ROWS: u32 = 8;

/// The output Hadamard block: min(128, the largest power of two dividing the rows), and rows are a multiple of 128.
pub const OUTPUT_BLOCK: u32 = 128;

/// The input Hadamard block of a matrix with `columns` columns: the largest power of two dividing it, at most 4096.
pub const fn input_block(columns: u32) -> u32 {
    let block = columns.isolate_lowest_one();
    if block < 4096 {
        block
    } else {
        4096
    }
}

/// One tail-biting trellis matrix on the device: `rows x columns` stored-basis weights.
pub struct TailBitingTrellisMatrix<T> {
    pub codes: T,
    /// f16, one per row.
    pub row_scales: T,
    pub code: TailBitingTrellisCode,
    pub code_scale: f32,
    pub rows: u32,
    pub columns: u32,
}

/// The four steps of a tail-biting trellis linear: `W x = s_out * H_out(W~ H_in(s_in * x))`.
/// Rows of activations are bf16; signs are bit-packed u32 words (a set bit is -1).
pub trait TailBitingTrellisKernel: Sized + Send + Sync {
    type Backend: Backend<Kernels: Kernels<TailBitingTrellisKernel = Self>>;

    fn new(context: &<Self::Backend as Backend>::Context) -> Result<Self, <Self::Backend as Backend>::Error>;

    /// `rotated[r] = H_block(s_in * input[r])` with `block = input_block(columns)`. `sums` (f32 `[rows, columns / 32]`)
    /// is the GEMV's scratch: a backend may store partial sums of `rotated` there for `encode_gemv` to read.
    fn encode_rotate_input(
        &self,
        input: impl BufferRef<Backend = Self::Backend>,
        signs: impl BufferRef<Backend = Self::Backend>,
        rotated: impl BufferMut<Backend = Self::Backend>,
        sums: impl BufferMut<Backend = Self::Backend>,
        rows: u32,
        columns: u32,
        command_buffer: &mut <<Self::Backend as Backend>::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), <Self::Backend as Backend>::Error>;

    /// `output[r][n] = sum_k W~[n][k] rotated[r][k]` for `rows <= GEMV_MAX_ROWS`, output rows `row_stride` apart.
    fn encode_gemv(
        &self,
        matrix: TailBitingTrellisMatrix<impl BufferRef<Backend = Self::Backend>>,
        rotated: impl BufferRef<Backend = Self::Backend>,
        sums: impl BufferRef<Backend = Self::Backend>,
        output: impl BufferMut<Backend = Self::Backend>,
        rows: u32,
        row_stride: u32,
        command_buffer: &mut <<Self::Backend as Backend>::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), <Self::Backend as Backend>::Error>;

    /// `weights[n][k] = W~[n][k]` in bf16, for a dense GEMM on the rotated input.
    fn encode_decode(
        &self,
        matrix: TailBitingTrellisMatrix<impl BufferRef<Backend = Self::Backend>>,
        weights: impl BufferMut<Backend = Self::Backend>,
        command_buffer: &mut <<Self::Backend as Backend>::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), <Self::Backend as Backend>::Error>;

    /// `values[r][n] = s_out[n] * H_128(values[r])[n]` in place for `n < columns`, rows `row_stride` apart.
    fn encode_rotate_output(
        &self,
        values: impl BufferMut<Backend = Self::Backend>,
        signs: impl BufferRef<Backend = Self::Backend>,
        rows: u32,
        columns: u32,
        row_stride: u32,
        command_buffer: &mut <<Self::Backend as Backend>::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), <Self::Backend as Backend>::Error>;
}

#[cfg(any(backend = "webgpu", backend = "vulkan"))]
impl<B: Backend<Kernels: Kernels<TailBitingTrellisKernel = super::super::Unsupported<B>>>> TailBitingTrellisKernel
    for super::super::Unsupported<B>
{
    type Backend = B;

    fn new(_context: &B::Context) -> Result<Self, B::Error> {
        panic!("tail-biting trellis matrices run on the Metal and CPU backends only")
    }

    fn encode_rotate_input(
        &self,
        _input: impl BufferRef<Backend = B>,
        _signs: impl BufferRef<Backend = B>,
        _rotated: impl BufferMut<Backend = B>,
        _sums: impl BufferMut<Backend = B>,
        _rows: u32,
        _columns: u32,
        _command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), B::Error> {
        unreachable!()
    }

    fn encode_gemv(
        &self,
        _matrix: TailBitingTrellisMatrix<impl BufferRef<Backend = B>>,
        _rotated: impl BufferRef<Backend = B>,
        _sums: impl BufferRef<Backend = B>,
        _output: impl BufferMut<Backend = B>,
        _rows: u32,
        _row_stride: u32,
        _command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), B::Error> {
        unreachable!()
    }

    fn encode_decode(
        &self,
        _matrix: TailBitingTrellisMatrix<impl BufferRef<Backend = B>>,
        _weights: impl BufferMut<Backend = B>,
        _command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), B::Error> {
        unreachable!()
    }

    fn encode_rotate_output(
        &self,
        _values: impl BufferMut<Backend = B>,
        _signs: impl BufferRef<Backend = B>,
        _rows: u32,
        _columns: u32,
        _row_stride: u32,
        _command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), B::Error> {
        unreachable!()
    }
}
