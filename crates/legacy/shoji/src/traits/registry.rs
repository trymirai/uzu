use std::{error::Error, future::Future, pin::Pin};

use crate::types::model::Model;

/// A source of models. The engine lists a registry once and keeps that listing for its lifetime.
pub trait Registry: Send + Sync {
    type Error: Error;

    fn identifier(&self) -> String;

    fn models(&self) -> Pin<Box<dyn Future<Output = Result<Vec<Model>, Self::Error>> + Send + '_>>;
}
