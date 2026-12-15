use std::sync::Arc;

pub const DUMMY_REGION: usize = 0;

pub struct Region<T> {
    pub backing_buffer_when_free: Option<Arc<T>>,
    pub backing_buffer_offset: usize,
    pub size: usize,

    pub previous_in_backing_buffer: usize,
    pub next_in_backing_buffer: usize,

    pub previous_in_free_list: usize,
    pub next_in_free_list: usize,

    pub previous_empty_backing_buffer: usize,
    pub next_empty_backing_buffer: usize,
}
