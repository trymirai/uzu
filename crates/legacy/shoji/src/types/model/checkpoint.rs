use std::{
    any::Any,
    path::{Path, PathBuf},
    sync::Arc,
};

/// A directory of model files that stays in place for as long as any clone of this value is alive.
#[derive(Clone)]
pub struct Checkpoint {
    path: PathBuf,
    _hold: Option<Arc<dyn Any + Send + Sync>>,
}

impl Checkpoint {
    /// A directory whose contents the caller keeps in place.
    pub fn unmanaged(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            _hold: None,
        }
    }

    /// A directory that `hold` keeps in place until it is dropped.
    pub fn held(
        path: impl Into<PathBuf>,
        hold: impl Any + Send + Sync,
    ) -> Self {
        Self {
            path: path.into(),
            _hold: Some(Arc::new(hold)),
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}
