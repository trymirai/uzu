use std::sync::Arc;

pub const DUMMY_REGION: usize = 0;

pub struct Region<T> {
    pub page_when_free: Option<Arc<T>>,
    pub page_offset: usize,
    pub size: usize,

    pub previous_on_page: usize,
    pub next_on_page: usize,

    pub previous_in_bin: usize,
    pub next_in_bin: usize,

    pub previous_empty_page: usize,
    pub next_empty_page: usize,
}
