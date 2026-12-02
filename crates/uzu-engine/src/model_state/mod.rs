use std::io::{self, Read, Write};

use derive_more::Debug;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::backends::Backend;

pub(crate) mod layout;
mod transfer;
pub(crate) use transfer::StateTransfer;

#[derive(Debug, Error)]
pub enum StateAllocationError<B: Backend> {
    #[error("Invalid state capacity: {0}")]
    InvalidCapacity(&'static str),
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
}

impl<B: Backend> From<StateAllocationError<B>> for StateError<B> {
    fn from(error: StateAllocationError<B>) -> Self {
        match error {
            StateAllocationError::InvalidCapacity(message) => Self::Format(invalid(message)),
            StateAllocationError::Backend(source) => Self::Backend(source),
        }
    }
}

#[derive(Debug, Error)]
pub enum StateError<B: Backend> {
    #[error("State file error: {0}")]
    Format(#[from] std::io::Error),
    #[error("Incompatible model state layout")]
    Incompatible,
    #[error("The supplied state is not a prefix of this state")]
    NotPrefix,
    #[error("The model state has unfinished work")]
    Incomplete,
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
}

pub const STATE_VERSION: u8 = 1;
const MAGIC: &[u8; 3] = b"uzs";

pub(crate) fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn read_array<const N: usize>(reader: &mut impl Read) -> io::Result<[u8; N]> {
    let mut bytes = [0; N];
    reader.read_exact(&mut bytes)?;
    Ok(bytes)
}

fn bytes(
    reader: &mut impl Read,
    len: u64,
) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    reader.take(len).read_to_end(&mut bytes)?;
    if bytes.len() as u64 != len {
        return Err(io::ErrorKind::UnexpectedEof.into());
    }
    Ok(bytes)
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct ImagePrefix {
    pub token_offset: usize,
    pub context_offset: u32,
    pub rows: u32,
    pub digest: [u8; 32],
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Position {
    pub context: u32,
    pub tokens: usize,
    pub images: usize,
    pub digest: [u8; 32],
}

impl Position {
    fn read_from(reader: &mut impl Read) -> io::Result<Self> {
        let count = |reader: &mut _| {
            usize::try_from(u64::from_le_bytes(read_array(reader)?))
                .map_err(|_| invalid("state count exceeds the platform limit"))
        };
        Ok(Self {
            context: u32::from_le_bytes(read_array(reader)?),
            tokens: count(reader)?,
            images: count(reader)?,
            digest: read_array(reader)?,
        })
    }

    fn write_to(
        &self,
        writer: &mut impl Write,
    ) -> io::Result<()> {
        writer.write_all(&self.context.to_le_bytes())?;
        writer.write_all(&(self.tokens as u64).to_le_bytes())?;
        writer.write_all(&(self.images as u64).to_le_bytes())?;
        writer.write_all(&self.digest)
    }

    pub fn new(
        context: u32,
        tokens: &[u64],
        images: &[ImagePrefix],
    ) -> Self {
        if tokens.is_empty() && images.is_empty() && context == 0 {
            return Self::default();
        }
        let mut hash = blake3::Hasher::new();
        hash.update(&context.to_le_bytes());
        hash.update(&(tokens.len() as u64).to_le_bytes());
        for token in tokens {
            hash.update(&token.to_le_bytes());
        }
        for image in images {
            hash.update(&(image.token_offset as u64).to_le_bytes());
            hash.update(&image.context_offset.to_le_bytes());
            hash.update(&image.rows.to_le_bytes());
            hash.update(&image.digest);
        }
        Self {
            context,
            tokens: tokens.len(),
            images: images.len(),
            digest: hash.finalize().into(),
        }
    }
}

/// Identifies the serialized state layout and both ends of a piece. The v1 header occupies 140 bytes, including the magic and version.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StatePieceHeader {
    pub(crate) layout: [u8; 32],
    pub(crate) base: Position,
    pub(crate) end: Position,
}

impl StatePieceHeader {
    pub fn read_from(mut reader: impl Read) -> io::Result<Self> {
        let mut magic = [0; MAGIC.len()];
        match reader.read_exact(&mut magic) {
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Err(invalid("missing Uzu state magic")),
            result => result?,
        }
        if &magic != MAGIC {
            return Err(invalid("expected Uzu state magic"));
        }
        let mut version = [0];
        reader.read_exact(&mut version)?;
        if version[0] != STATE_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported Uzu state version {} (expected {STATE_VERSION})", version[0]),
            ));
        }
        let header = Self {
            layout: read_array(&mut reader)?,
            base: Position::read_from(&mut reader)?,
            end: Position::read_from(&mut reader)?,
        };
        if header.base.context > header.end.context
            || header.base.tokens > header.end.tokens
            || header.base.images > header.end.images
        {
            return Err(invalid("reversed state piece range"));
        }
        Ok(header)
    }

    /// Continues reading from the same reader after a successful compatibility check.
    pub fn read_body(
        self,
        mut reader: impl Read,
    ) -> io::Result<StatePiece> {
        let header = self;
        let manifest_len = u64::from_le_bytes(read_array(&mut reader)?);
        let manifest: Manifest = serde_json::from_slice(&bytes(&mut reader, manifest_len)?)?;
        if manifest.images.len() != header.end.images - header.base.images
            || manifest.capacity.is_some_and(|n| n < header.end.context)
        {
            return Err(invalid("invalid state piece dimensions"));
        }
        let tokens = (0..header.end.tokens - header.base.tokens)
            .map(|_| read_array(&mut reader).map(u64::from_le_bytes))
            .collect::<io::Result<Vec<_>>>()?;
        let mut blocks = Vec::new();
        for (rows, len) in manifest.blocks {
            if let Some(rows) = rows
                && rows.size(header.base.context, header.end.context)? as u64 != len
            {
                return Err(invalid("incorrect attention row count"));
            }
            blocks.push(Block {
                rows,
                data: bytes(&mut reader, len)?,
            });
        }
        let piece = StatePiece {
            header,
            seed: manifest.seed,
            capacity: manifest.capacity,
            images: manifest.images,
            tokens,
            blocks,
        };
        piece.validate_endpoint()?;
        Ok(piece)
    }

    pub fn is_full(&self) -> bool {
        self.base == Position::default()
    }

    pub fn context_range(&self) -> std::ops::Range<u32> {
        self.base.context..self.end.context
    }

    pub fn follows(
        &self,
        previous: &Self,
    ) -> bool {
        self.layout == previous.layout && self.base == previous.end
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Rows {
    pub stride: usize,
    pub window: Option<u32>,
    pub divisor: u32,
}

impl Rows {
    pub fn range(
        self,
        base: u32,
        end: u32,
    ) -> std::ops::Range<u32> {
        let end = end / self.divisor;
        let first = self.window.map_or(0, |window| end.saturating_sub(window));
        first.max(base / self.divisor)..end
    }

    pub(crate) fn size(
        self,
        base: u32,
        end: u32,
    ) -> io::Result<usize> {
        if self.stride == 0 || self.divisor == 0 || self.window == Some(0) {
            return Err(invalid("invalid state row layout"));
        }
        self.range(base, end).len().checked_mul(self.stride).ok_or_else(|| invalid("state row size overflow"))
    }
}

#[derive(Clone)]
pub(crate) struct Block {
    pub rows: Option<Rows>,
    pub data: Vec<u8>,
}

#[derive(Serialize, Deserialize)]
struct Manifest {
    seed: u64,
    capacity: Option<u32>,
    images: Vec<ImagePrefix>,
    blocks: Vec<(Option<Rows>, u64)>,
}

/// The state for an accepted language-model prefix or its incremental suffix.
/// A suffix carries new attention rows and the recurrent state at its endpoint.
#[derive(Clone, Debug)]
#[debug("StatePiece {header:?}")]
pub struct StatePiece {
    pub(crate) header: StatePieceHeader,
    pub(crate) seed: u64,
    pub(crate) capacity: Option<u32>,
    pub(crate) tokens: Vec<u64>,
    pub(crate) images: Vec<ImagePrefix>,
    pub(crate) blocks: Vec<Block>,
}

impl StatePiece {
    pub fn header(&self) -> &StatePieceHeader {
        &self.header
    }

    pub fn write_to(
        &self,
        mut writer: impl Write,
    ) -> io::Result<()> {
        writer.write_all(MAGIC)?;
        writer.write_all(&[STATE_VERSION])?;
        writer.write_all(&self.header.layout)?;
        self.header.base.write_to(&mut writer)?;
        self.header.end.write_to(&mut writer)?;
        let manifest = serde_json::to_vec(&Manifest {
            seed: self.seed,
            capacity: self.capacity,
            images: self.images.clone(),
            blocks: self.blocks.iter().map(|block| (block.rows, block.data.len() as u64)).collect(),
        })?;
        writer.write_all(&(manifest.len() as u64).to_le_bytes())?;
        writer.write_all(&manifest)?;
        for token in &self.tokens {
            writer.write_all(&token.to_le_bytes())?;
        }
        for block in &self.blocks {
            writer.write_all(&block.data)?;
        }
        Ok(())
    }

    /// Reads exactly one piece, leaving any following data in the reader.
    pub fn read_from(mut reader: impl Read) -> io::Result<Self> {
        let header = StatePieceHeader::read_from(&mut reader)?;
        header.read_body(reader)
    }

    fn validate_endpoint(&self) -> io::Result<()> {
        if self.header.is_full()
            && Position::new(self.header.end.context, &self.tokens, &self.images) != self.header.end
        {
            return Err(invalid("state prefix digest mismatch"));
        }
        Ok(())
    }

    pub fn to_bytes(&self) -> io::Result<Vec<u8>> {
        let mut bytes = Vec::new();
        self.write_to(&mut bytes)?;
        Ok(bytes)
    }

    pub fn from_bytes(mut bytes: &[u8]) -> io::Result<Self> {
        let piece = Self::read_from(&mut bytes)?;
        if !bytes.is_empty() {
            return Err(invalid("trailing bytes after state piece"));
        }
        Ok(piece)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn save(
        &self,
        path: impl AsRef<std::path::Path>,
    ) -> io::Result<()> {
        let path = path.as_ref();
        let mut file = tempfile::NamedTempFile::new_in(
            path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(std::path::Path::new(".")),
        )?;
        let mut writer = io::BufWriter::new(file.as_file_mut());
        self.write_to(&mut writer)?;
        writer.flush()?;
        drop(writer);
        file.persist(path)?;
        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn load(path: impl AsRef<std::path::Path>) -> io::Result<Self> {
        let mut reader = io::BufReader::new(std::fs::File::open(path)?);
        let piece = Self::read_from(&mut reader)?;
        if !io::BufRead::fill_buf(&mut reader)?.is_empty() {
            return Err(invalid("trailing bytes after state piece"));
        }
        Ok(piece)
    }

    /// Writes the piece to the browser's origin-private file system.
    #[cfg(target_arch = "wasm32")]
    pub async fn save(
        &self,
        path: impl AsRef<std::path::Path>,
    ) -> io::Result<()> {
        crate::utils::file::write(path, &self.to_bytes()?).await
    }

    /// Reads a piece from the browser's origin-private file system.
    #[cfg(target_arch = "wasm32")]
    pub async fn load(path: impl AsRef<std::path::Path>) -> io::Result<Self> {
        Self::from_bytes(&crate::utils::file::read(path).await?)
    }

    /// Joins adjacent pieces, retaining the latest recurrent buffers and each attention layer's live window.
    pub fn join(
        mut self,
        next: Self,
    ) -> io::Result<Self> {
        if !next.header.follows(&self.header) {
            return Err(invalid("state pieces do not share a matching prefix"));
        }
        if self.blocks.len() != next.blocks.len() {
            return Err(invalid("state block counts differ"));
        }
        for (block, suffix) in self.blocks.iter_mut().zip(next.blocks) {
            if block.rows != suffix.rows {
                return Err(invalid("state block layouts differ"));
            }
            if let Some(rows) = block.rows {
                let old = rows.range(self.header.base.context, self.header.end.context);
                let joined = rows.range(self.header.base.context, next.header.end.context);
                let skip = (joined.start.min(old.end) - old.start) as usize * rows.stride;
                block.data.drain(..skip);
                block.data.extend(suffix.data);
            } else {
                block.data = suffix.data;
            }
        }
        self.tokens.extend(next.tokens);
        self.images.extend(next.images);
        self.seed = next.seed;
        self.capacity = next.capacity;
        self.header.end = next.header.end;
        self.validate_endpoint()?;
        Ok(self)
    }
}
