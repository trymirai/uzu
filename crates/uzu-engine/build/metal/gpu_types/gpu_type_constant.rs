use std::iter::once;

use itertools::Itertools;

use crate::{
    common::gpu_types::{GpuTypeConstant, format_doc_comments},
    metal::gpu_types::rust_to_metal,
};

/// `ColumnLimit` of the repository `.clang-format`.
const COLUMN_LIMIT: usize = 120;

pub fn gpu_type_gen_constant(constant: &GpuTypeConstant) -> anyhow::Result<String> {
    let ty = rust_to_metal(&constant.ty)?;
    let array_suffix = constant.array_length.as_ref().map(|length| format!("[{length}]")).unwrap_or_default();
    let head = format!("static constant constexpr {ty} {}{array_suffix} =", constant.name);
    let value = &constant.value_expression;
    // Match clang-format, which only breaks an array declaration that overflows the column limit.
    let separator = if constant.array_length.is_some() && head.len() + value.len() + 2 > COLUMN_LIMIT {
        "\n    "
    } else {
        " "
    };
    let decl = format!("{head}{separator}{value};");
    Ok(format_doc_comments(&constant.docs, "").chain(once(decl)).join("\n"))
}
