use std::sync::Arc;

use bytesize::ByteSize;

use crate::{
    Behavior, Error, Request, Result, bytes,
    server::{Route, Server},
};

const FILES: &[(&str, ByteSize)] = &[
    ("config.json", ByteSize::b(55_559)),
    ("tokenizer.json", ByteSize::b(17_209_920)),
    ("model.safetensors", ByteSize::mib(32)),
    ("traces.safetensors", ByteSize::b(31_050_840)),
];

#[derive(Clone, Debug)]
pub struct ServedFile {
    pub name: String,
    pub url: String,
    pub size: u64,
    pub bytes: Arc<[u8]>,
}

/// Serves a fixed set of model-sized files.
pub struct MockFiles {
    server: Server,
    pub files: Box<[ServedFile]>,
}

impl MockFiles {
    pub async fn start() -> Result<Self> {
        Self::start_with(Behavior::empty()).await
    }

    pub async fn start_with(behavior: Behavior) -> Result<Self> {
        let server = Server::start(behavior).await?;
        let files = FILES
            .iter()
            .map(|(name, size)| {
                let bytes = bytes::generate(name, size.as_u64() as usize);
                server.route(
                    &format!("/{name}"),
                    Route::File {
                        bytes: bytes.clone(),
                    },
                );
                ServedFile {
                    name: (*name).to_string(),
                    url: format!("{}/{name}", server.url),
                    size: size.as_u64(),
                    bytes,
                }
            })
            .collect();
        Ok(Self {
            server,
            files,
        })
    }

    /// The requests received for the file called `name`, oldest first.
    pub fn requests(
        &self,
        name: &str,
    ) -> Vec<Request> {
        let path = format!("/{name}");
        self.server.requests().into_iter().filter(|request| request.path == path).collect()
    }

    pub fn file(
        &self,
        name: &str,
    ) -> Result<&ServedFile> {
        self.files.iter().find(|served_file| served_file.name == name).ok_or_else(|| Error::FileNotFound {
            name: name.to_string(),
        })
    }
}
