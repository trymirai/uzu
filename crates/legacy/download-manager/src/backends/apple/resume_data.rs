use std::{
    io,
    path::{Path, PathBuf},
};

use kiban::fs::asyn as fs;
use objc2::{AnyThread, rc::Retained, runtime::AnyObject};
use objc2_foundation::{
    NSData, NSDictionary, NSKeyedUnarchiver, NSNumber, NSPropertyListFormat, NSPropertyListMutabilityOptions,
    NSPropertyListSerialization, NSString,
};

use crate::backends::apple::boot_session;

/// What URLSession hands out when a download is paused, for continuing it later.
pub struct ResumeData(Vec<u8>);

impl ResumeData {
    pub fn new(bytes: Vec<u8>) -> Self {
        Self(bytes)
    }

    pub fn into_bytes(self) -> Vec<u8> {
        self.0
    }

    /// The resume data stored at `path`, unless the system has restarted since it was stored:
    /// it points at a file of URLSession's that is only as good as the system run that wrote it.
    pub async fn load(path: &Path) -> Option<Self> {
        let stored = fs::read(path).await.ok()?;
        Some(Self(written_in(&stored, boot_session()?)?.to_vec()))
    }

    /// Replaces what is stored at `path` in one step, so that it is never read half written.
    pub async fn store(
        &self,
        path: &Path,
    ) -> io::Result<()> {
        let boot_session = boot_session().unwrap_or_default();
        let temporary = PathBuf::from(format!("{}.tmp", path.display()));
        match fs::remove_file(&temporary).await {
            Err(error) if error.kind() != io::ErrorKind::NotFound => return Err(error),
            _ => {},
        }
        fs::write_with_sync_all(&temporary, [boot_session.as_bytes(), b"\n", &self.0].concat()).await?;
        fs::rename(&temporary, path).await
    }

    pub fn bytes_received(&self) -> Option<u64> {
        let dictionary = self.dictionary()?;
        let value = dictionary.objectForKey(&NSString::from_str("NSURLSessionResumeBytesReceived"))?;
        Some(value.downcast::<NSNumber>().ok()?.unsignedLongLongValue())
    }

    pub fn url(&self) -> Option<String> {
        let dictionary = self.dictionary()?;
        let value = dictionary.objectForKey(&NSString::from_str("NSURLSessionDownloadURL"))?;
        Some(value.downcast::<NSString>().ok()?.to_string())
    }

    fn dictionary(&self) -> Option<Retained<NSDictionary>> {
        if self.0.is_empty() {
            return None;
        }
        let data = NSData::with_bytes(&self.0);
        Self::keyed_archive(&data).or_else(|| Self::property_list(&data))?.downcast::<NSDictionary>().ok()
    }

    fn keyed_archive(data: &NSData) -> Option<Retained<AnyObject>> {
        unsafe {
            let unarchiver = NSKeyedUnarchiver::initForReadingFromData_error(NSKeyedUnarchiver::alloc(), data).ok()?;
            unarchiver.setRequiresSecureCoding(false);
            let object = unarchiver.decodeObjectForKey(&NSString::from_str("NSKeyedArchiveRootObjectKey"));
            unarchiver.finishDecoding();
            object
        }
    }

    fn property_list(data: &NSData) -> Option<Retained<AnyObject>> {
        unsafe {
            NSPropertyListSerialization::propertyListWithData_options_format_error(
                data,
                NSPropertyListMutabilityOptions::MutableContainersAndLeaves,
                std::ptr::null_mut::<NSPropertyListFormat>(),
            )
            .ok()
        }
    }
}

/// The resume data inside `stored`, if it was stored during `boot_session`.
fn written_in<'a>(
    stored: &'a [u8],
    boot_session: &str,
) -> Option<&'a [u8]> {
    let separator = stored.iter().position(|byte| *byte == b'\n')?;
    let (stored_session, data) = (&stored[..separator], &stored[separator + 1..]);
    (!boot_session.is_empty() && stored_session == boot_session.as_bytes()).then_some(data)
}

#[cfg(test)]
mod tests {
    use super::written_in;

    #[test]
    fn resume_data_is_only_read_back_by_the_system_run_that_stored_it() {
        assert_eq!(written_in(b"boot-1\nresume\ndata", "boot-1"), Some(&b"resume\ndata"[..]));
        assert_eq!(written_in(b"boot-1\n", "boot-1"), Some(&b""[..]));
        assert_eq!(written_in(b"boot-1\nresume data", "boot-2"), None);
        // Resume data stored before it carried a boot session, or stored without one.
        assert_eq!(written_in(b"bplist00 resume data", "boot-1"), None);
        assert_eq!(written_in(b"\nresume data", ""), None);
        assert_eq!(written_in(b"", "boot-1"), None);
    }
}
