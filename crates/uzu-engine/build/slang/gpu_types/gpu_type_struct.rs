use std::iter::once;

use anyhow::Context;
use itertools::Itertools;

use crate::{
    common::gpu_types::{GpuTypeStruct, GpuTypeStructFieldType, format_doc_comments},
    slang::types::rust2slang,
};

pub fn gpu_type_gen_struct(gpu_type_struct: &GpuTypeStruct) -> anyhow::Result<String> {
    format_doc_comments(&gpu_type_struct.docs, "")
        .map(Ok)
        .chain(once(Ok(format!("struct {} {{", gpu_type_struct.name.as_ref()))))
        .chain(gpu_type_struct.fields.iter().flat_map(|field| {
            let docs = format_doc_comments(&field.docs, "  ").map(Ok);
            let decl = match &field.ty {
                GpuTypeStructFieldType::Scalar(ty) => rust2slang(ty.as_ref())
                    .with_context(|| format!("cannot convert {} to slang type", ty.as_ref()))
                    .map(|ty| format!("  {ty} {};", field.name)),
                GpuTypeStructFieldType::Array {
                    element,
                    length,
                } => rust2slang(element.as_ref())
                    .with_context(|| format!("cannot convert {} to slang type", element.as_ref()))
                    .map(|ty| format!("  {ty} {}[{}];", field.name, *length)),
                GpuTypeStructFieldType::Buffer {
                    element: _,
                    access: _,
                    coherent: _,
                    atomic: _,
                    optional: _,
                } => Err(anyhow::anyhow!("Buffer pointer fields in gpu_types structs are not supported in Slang")),
            };
            docs.chain(once(decl))
        }))
        .chain(once(Ok("};".to_string())))
        .process_results(|mut it| it.join("\n"))
}
