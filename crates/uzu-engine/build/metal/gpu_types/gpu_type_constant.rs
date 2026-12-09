use std::iter::once;

use itertools::Itertools;

use crate::{
    common::gpu_types::{GpuTypeConstant, format_doc_comments},
    metal::gpu_types::rust_to_metal,
};

pub fn gpu_type_gen_constant(constant: &GpuTypeConstant) -> anyhow::Result<String> {
    let ty = rust_to_metal(&constant.ty)?;
    let array_suffix = constant.array_length.as_ref().map(|length| format!("[{length}]")).unwrap_or_default();
    let separator = if constant.array_length.is_some() {
        "\n    "
    } else {
        " "
    };
    let decl = format!(
        "static constant constexpr {ty} {}{array_suffix} ={separator}{};",
        constant.name, constant.value_expression
    );
    Ok(format_doc_comments(&constant.docs, "").chain(once(decl)).join("\n"))
}
