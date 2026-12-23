use std::any::Any;

/// Coerce to `dyn Any` on the concrete type so callers can accept `T: AsAny + ?Sized`.
pub trait AsAny: Any {
    fn as_any(&self) -> &dyn Any;
}

impl<T: Any> AsAny for T {
    fn as_any(&self) -> &dyn Any {
        self
    }
}
