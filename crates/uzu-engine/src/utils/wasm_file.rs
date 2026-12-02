use std::{
    io::{self, Error, ErrorKind},
    path::{Component, Path},
};

use wasm_bindgen::{JsCast, JsValue};
use web_sys::{
    DomException, FileSystemDirectoryHandle, FileSystemFileHandle, FileSystemGetFileOptions,
    FileSystemWritableFileStream, js_sys::Uint8Array,
};

use crate::utils::wasm_future::JsFuture;

pub struct File(web_sys::File);

impl File {
    pub async fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let handle = file_handle(path.as_ref(), false).await?;
        let file = JsFuture::from(handle.get_file()).await.map_err(io_error)?.into();
        Ok(Self(file))
    }

    pub async fn read_exact_at(
        &self,
        buffer: &mut [u8],
        offset: u64,
    ) -> io::Result<()> {
        let mut offset = offset;
        for chunk in buffer.chunks_mut(16 * 1024 * 1024) {
            let end = offset + chunk.len() as u64;
            let blob = self.0.slice_with_f64_and_f64(offset as f64, end as f64).map_err(io_error)?;
            let bytes = Uint8Array::new(&JsFuture::from(blob.array_buffer()).await.map_err(io_error)?);
            if bytes.length() as usize != chunk.len() {
                return Err(Error::from(ErrorKind::UnexpectedEof));
            }
            bytes.copy_to(chunk);
            offset = end;
        }
        Ok(())
    }
}

async fn file_handle(
    path: &Path,
    create: bool,
) -> io::Result<FileSystemFileHandle> {
    let name = path.file_name().and_then(|name| name.to_str()).ok_or(ErrorKind::InvalidInput)?;
    let directory = directory(path.parent().ok_or(ErrorKind::InvalidInput)?).await?;
    let options = FileSystemGetFileOptions::new();
    options.set_create(create);
    Ok(JsFuture::from(directory.get_file_handle_with_options(name, &options)).await.map_err(io_error)?.into())
}

pub async fn write(
    path: impl AsRef<Path>,
    bytes: &[u8],
) -> io::Result<()> {
    let handle = file_handle(path.as_ref(), true).await?;
    let stream = FileSystemWritableFileStream::from(JsFuture::from(handle.create_writable()).await.map_err(io_error)?);
    for chunk in bytes.chunks(16 * 1024 * 1024) {
        let result = match stream.write_with_u8_array(chunk) {
            Ok(promise) => JsFuture::from(promise).await,
            Err(error) => Err(error),
        };
        if let Err(error) = result {
            let _ = JsFuture::from(stream.abort()).await;
            return Err(io_error(error));
        }
    }
    JsFuture::from(stream.close()).await.map_err(io_error)?;
    Ok(())
}

pub async fn read(path: impl AsRef<Path>) -> io::Result<Vec<u8>> {
    let file = File::open(path).await?;
    let buffer = JsFuture::from(file.0.array_buffer()).await.map_err(io_error)?;
    Ok(Uint8Array::new(&buffer).to_vec())
}

pub async fn exists(path: impl AsRef<Path>) -> bool {
    directory(path.as_ref()).await.is_ok() || File::open(path).await.is_ok()
}

async fn directory(path: &Path) -> io::Result<FileSystemDirectoryHandle> {
    let window = web_sys::window().ok_or_else(|| Error::new(ErrorKind::Unsupported, "OPFS requires a window"))?;
    let mut directory = FileSystemDirectoryHandle::from(
        JsFuture::from(window.navigator().storage().get_directory()).await.map_err(io_error)?,
    );
    for component in path.components() {
        match component {
            Component::Normal(name) => {
                let name = name.to_str().ok_or_else(|| Error::from(ErrorKind::InvalidInput))?;
                directory = JsFuture::from(directory.get_directory_handle(name)).await.map_err(io_error)?.into();
            },
            Component::RootDir | Component::CurDir => {},
            _ => return Err(Error::new(ErrorKind::InvalidInput, "OPFS paths cannot contain parent components")),
        }
    }
    Ok(directory)
}

fn io_error(error: JsValue) -> Error {
    if let Some(exception) = error.dyn_ref::<DomException>() {
        let kind = match exception.name().as_str() {
            "NotFoundError" => ErrorKind::NotFound,
            "NotAllowedError" | "SecurityError" => ErrorKind::PermissionDenied,
            "TypeMismatchError" | "TypeError" => ErrorKind::InvalidInput,
            _ => ErrorKind::Other,
        };
        Error::new(kind, exception.message())
    } else {
        Error::other(format!("{error:?}"))
    }
}
