use std::{io, path::Path, time::Duration};

const ACQUIRE_POLL_INTERVAL: Duration = Duration::from_millis(100);

/// Any number of shared holders may coexist; an exclusive holder excludes everyone else.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileLockMode {
    Shared,
    Exclusive,
}

/// An advisory lock on a path, held until dropped and released by the OS if the process dies.
/// Every acquisition contends with every other one, including those made by the same process.
pub struct FileLock {
    #[cfg(not(target_family = "wasm"))]
    file: std::fs::File,
    #[cfg(target_family = "wasm")]
    path: std::path::PathBuf,
    #[cfg(target_family = "wasm")]
    release: web_sys::js_sys::Function,
}

impl FileLock {
    pub async fn try_acquire(path: &Path) -> Result<Option<Self>, io::Error> {
        Self::try_acquire_with(path, FileLockMode::Exclusive).await
    }

    /// Waits until the lock can be taken. Dropping the future abandons the wait.
    pub async fn acquire(
        path: &Path,
        mode: FileLockMode,
    ) -> Result<Self, io::Error> {
        loop {
            if let Some(lock) = Self::try_acquire_with(path, mode).await? {
                return Ok(lock);
            }
            crate::time::sleep(ACQUIRE_POLL_INTERVAL).await;
        }
    }

    pub async fn try_acquire_with(
        path: &Path,
        mode: FileLockMode,
    ) -> Result<Option<Self>, io::Error> {
        if let Some(parent) = path.parent() {
            super::asyn::create_dir_all(parent).await?;
        }

        #[cfg(target_family = "wasm")]
        {
            use std::io::ErrorKind;

            use futures_util::future::{Either, select};
            use wasm_bindgen_futures::JsFuture;
            use web_sys::{
                js_sys::{Function, Object, Promise, Reflect},
                wasm_bindgen::{JsCast, JsValue, closure::Closure},
            };

            use super::asyn_opfs::js_value_to_io_error;

            let to_io = |value: JsValue| js_value_to_io_error(&value, ErrorKind::Other);
            let navigator =
                web_sys::window().ok_or_else(|| io::Error::other("no window object available"))?.navigator();
            let locks = Reflect::get(&navigator, &JsValue::from_str("locks")).map_err(to_io)?;
            let request = Reflect::get(&locks, &JsValue::from_str("request"))
                .map_err(to_io)?
                .dyn_into::<Function>()
                .map_err(to_io)?;
            let options = Object::new();
            Reflect::set(&options, &JsValue::from_str("ifAvailable"), &JsValue::TRUE).map_err(to_io)?;
            let mode = match mode {
                FileLockMode::Shared => "shared",
                FileLockMode::Exclusive => "exclusive",
            };
            Reflect::set(&options, &JsValue::from_str("mode"), &JsValue::from_str(mode)).map_err(to_io)?;
            let (granted_sender, granted_receiver) = tokio::sync::oneshot::channel();
            let callback = Closure::once_into_js(move |lock: JsValue| -> JsValue {
                if lock.is_null() {
                    let _ = granted_sender.send(None);
                    return JsValue::UNDEFINED;
                }
                let mut release = None;
                let held = Promise::new(&mut |resolve, _reject| release = Some(resolve));
                let _ = granted_sender.send(release);
                held.into()
            });
            let requested = request
                .call3(&locks, &JsValue::from_str(&path.to_string_lossy()), &options, &callback)
                .map_err(to_io)?;
            let release = match select(granted_receiver, JsFuture::from(Promise::from(requested))).await {
                Either::Left((Ok(release), _)) => release,
                Either::Left((Err(_), _)) | Either::Right((Ok(_), _)) => None,
                Either::Right((Err(error), _)) => return Err(to_io(error)),
            };
            Ok(release.map(|release| Self {
                path: path.to_path_buf(),
                release,
            }))
        }

        #[cfg(not(target_family = "wasm"))]
        {
            let file = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(false).open(path)?;
            let locked = match mode {
                FileLockMode::Shared => file.try_lock_shared(),
                FileLockMode::Exclusive => file.try_lock(),
            };
            match locked {
                Ok(()) => Ok(Some(Self {
                    file,
                })),
                Err(std::fs::TryLockError::WouldBlock) => Ok(None),
                Err(std::fs::TryLockError::Error(error)) => Err(error),
            }
        }
    }

    pub async fn write(
        &self,
        contents: &[u8],
    ) -> Result<(), io::Error> {
        #[cfg(target_family = "wasm")]
        {
            super::asyn::write(&self.path, contents).await
        }

        #[cfg(not(target_family = "wasm"))]
        {
            use std::io::{Seek, SeekFrom, Write};

            self.file.set_len(0)?;
            (&self.file).seek(SeekFrom::Start(0))?;
            (&self.file).write_all(contents)
        }
    }
}

#[cfg(target_family = "wasm")]
impl Drop for FileLock {
    fn drop(&mut self) {
        let _ = self.release.call0(&web_sys::wasm_bindgen::JsValue::NULL);
    }
}

// Single-threaded wasm has no other thread to send the lock to.
#[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
unsafe impl Send for FileLock {}
#[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
unsafe impl Sync for FileLock {}
