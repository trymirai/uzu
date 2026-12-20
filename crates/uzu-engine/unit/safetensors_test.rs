use std::path::{Path, PathBuf};

use uzu_engine_macros::uzu_test;

use crate::{
    backends::cpu::Cpu,
    safetensors::{MAX_HEADER_SIZE, ParameterLoader, ParameterLoaderError},
    tests::helpers::create_context,
};

/// A file whose first 8 bytes claim a header of `header_size` bytes, followed by `header`.
fn write_file(
    name: &str,
    header_size: u64,
    header: &[u8],
) -> PathBuf {
    let path = std::env::temp_dir().join(format!("uzu-{name}-{}.safetensors", std::process::id()));
    std::fs::write(&path, [header_size.to_le_bytes().as_slice(), header].concat()).expect("write safetensors");
    path
}

fn open(path: &Path) -> Result<(), ParameterLoaderError<Cpu>> {
    let context = create_context::<Cpu>();
    let runtime = tokio::runtime::Runtime::new().expect("tokio runtime");
    let result = runtime.block_on(ParameterLoader::<Cpu>::new(path, &context)).map(|_| ());
    std::fs::remove_file(path).expect("remove safetensors");
    result
}

#[uzu_test]
fn header_larger_than_the_limit_is_refused_before_it_is_allocated() {
    // A size no buffer can have: without the limit, allocating it fails outright.
    let path = write_file("header-huge", u64::MAX, b"{}");
    assert!(matches!(
        open(&path),
        Err(ParameterLoaderError::HeaderTooLarge {
            size: u64::MAX
        })
    ));

    let path = write_file("header-over-limit", MAX_HEADER_SIZE + 1, b"{}");
    assert!(matches!(
        open(&path),
        Err(ParameterLoaderError::HeaderTooLarge { size }) if size == MAX_HEADER_SIZE + 1
    ));
}

#[uzu_test]
fn header_within_the_limit_is_read() {
    let header = b"{}";
    let path = write_file("header-small", header.len() as u64, header);
    open(&path).expect("a small header loads");
}

#[uzu_test]
fn header_within_the_limit_but_past_the_end_of_the_file_is_an_io_error() {
    let path = write_file("header-short", 1024, b"{}");
    assert!(matches!(open(&path), Err(ParameterLoaderError::IO(_))));
}
