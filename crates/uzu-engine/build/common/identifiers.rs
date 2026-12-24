use std::{borrow::Borrow, path::Path};

use anyhow::Context;
use derive_more::{AsRef, Deref, Display, From};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, From, AsRef, Deref, Display)]
#[serde(transparent)]
#[as_ref(str)]
#[deref(forward)]
#[from(forward)]
pub struct KernelName(String);

impl Borrow<str> for KernelName {
    fn borrow(&self) -> &str {
        &self.0
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, From, AsRef, Deref, Display)]
#[serde(transparent)]
#[as_ref(str)]
#[deref(forward)]
#[from(forward)]
pub struct ArgumentName(String);

impl Borrow<str> for ArgumentName {
    fn borrow(&self) -> &str {
        &self.0
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, AsRef, Deref)]
#[serde(transparent)]
#[as_ref([String])]
#[deref(forward)]
pub struct KernelPath(Box<[String]>);

impl KernelPath {
    pub fn from_source(relative_path: &Path) -> anyhow::Result<Self> {
        let segments = relative_path
            .with_extension("")
            .iter()
            .map(|segment| segment.to_str().context("source path is not UTF-8").map(str::to_owned))
            .collect::<anyhow::Result<_>>()?;
        Ok(Self(segments))
    }
}
