use std::iter::once;

use anyhow::Context;
use itertools::Itertools;

use crate::{
    common::gpu_types::{GpuTypeConstant, format_doc_comments},
    slang::types::rust2slang,
};

pub fn gpu_type_gen_constant(constant: &GpuTypeConstant) -> anyhow::Result<String> {
    let ty = rust2slang(&constant.ty).with_context(|| format!("cannot convert {} to slang type", constant.ty))?;
    let array_suffix = constant.array_length.as_ref().map(|length| format!("[{length}]")).unwrap_or_default();
    let decl = format!("static const {ty} {}{array_suffix} = {};", constant.name, constant.value_expression);
    Ok(format_doc_comments(&constant.docs, "").chain(once(decl)).join("\n"))
}
