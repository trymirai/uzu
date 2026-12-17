use metal::MTLSparsePageSize;

pub trait SparsePageSizeExt {
    fn in_bytes(&self) -> usize;
}

impl SparsePageSizeExt for MTLSparsePageSize {
    fn in_bytes(&self) -> usize {
        match *self {
            MTLSparsePageSize::SIZE_16 => 16 * 1024,
            MTLSparsePageSize::SIZE_64 => 64 * 1024,
            MTLSparsePageSize::SIZE_256 => 256 * 1024,
            page_size => panic!("unknown sparse page size: {page_size:?}"),
        }
    }
}
