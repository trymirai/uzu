use tokio_util::sync::CancellationToken as TokioCancellationToken;

#[mirai_bindings::export(Class)]
#[derive(Debug, Clone, Default)]
pub struct CancelToken {
    inner: TokioCancellationToken,
}

impl CancelToken {
    pub fn new() -> Self {
        Self {
            inner: TokioCancellationToken::new(),
        }
    }
}

#[mirai_bindings::export(Implementation)]
impl CancelToken {
    #[mirai_bindings::export(Method(Factory))]
    pub fn create() -> Self {
        Self::new()
    }

    #[mirai_bindings::export(Method)]
    pub fn cancel(&self) {
        self.inner.cancel();
    }

    #[mirai_bindings::export(Method(Getter))]
    pub fn is_cancelled(&self) -> bool {
        self.inner.is_cancelled()
    }
}

impl CancelToken {
    pub fn inner(&self) -> &TokioCancellationToken {
        &self.inner
    }

    pub fn into_inner(self) -> TokioCancellationToken {
        self.inner
    }
}

impl From<TokioCancellationToken> for CancelToken {
    fn from(inner: TokioCancellationToken) -> Self {
        Self {
            inner,
        }
    }
}

impl From<CancelToken> for TokioCancellationToken {
    fn from(token: CancelToken) -> Self {
        token.inner
    }
}
