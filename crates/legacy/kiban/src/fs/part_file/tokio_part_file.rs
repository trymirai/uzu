use std::{
    io::{self, SeekFrom},
    path::Path,
};

use tokio::{
    fs::{File, OpenOptions},
    io::{AsyncSeekExt, AsyncWriteExt},
};

use super::PartFile;

pub struct TokioPartFile {
    file: File,
}

impl TokioPartFile {
    pub async fn new(
        path: impl AsRef<Path>,
        resume_from_bytes: u64,
    ) -> io::Result<Self> {
        let mut file = OpenOptions::new().create(true).write(true).truncate(false).open(path.as_ref()).await?;
        file.set_len(resume_from_bytes).await?;
        file.seek(SeekFrom::End(0)).await?;
        Ok(Self {
            file,
        })
    }
}

#[async_trait::async_trait]
impl PartFile for TokioPartFile {
    async fn write_all(
        &mut self,
        buf: &[u8],
    ) -> io::Result<()> {
        self.file.write_all(buf).await
    }

    async fn sync(&mut self) -> io::Result<()> {
        self.file.flush().await?;
        self.file.sync_all().await
    }
}
