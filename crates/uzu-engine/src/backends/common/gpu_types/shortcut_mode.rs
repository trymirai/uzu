#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ShortcutMode {
    None = 0,
    Copy = 1,
    AddBeforeNorm = 2,
    AddAfterNorm = 3,
}
