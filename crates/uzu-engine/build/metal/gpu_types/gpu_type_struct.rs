use std::iter::once;

use itertools::Itertools;

use crate::{
    common::{
        gpu_types::{GpuTypeStruct, GpuTypeStructFieldType, format_doc_comments},
        kernel::KernelBufferAccess,
    },
    metal::gpu_types::{rust_to_metal, rust_to_metal_atomic},
};

pub fn gpu_type_gen_struct(gpu_type_struct: &GpuTypeStruct) -> anyhow::Result<String> {
    format_doc_comments(&gpu_type_struct.docs, "")
        .map(Ok)
        .chain(once(Ok("typedef struct {".into())))
        .chain(gpu_type_struct.fields.iter().flat_map(|field| {
            let docs = format_doc_comments(&field.docs, "  ").map(Ok);
            let decl = match &field.ty {
                GpuTypeStructFieldType::Scalar(ty) => {
                    rust_to_metal(ty.as_ref()).map(|ty| format!("  {ty} {};", field.name))
                },
                GpuTypeStructFieldType::Array {
                    element,
                    length,
                } => rust_to_metal(element.as_ref()).map(|ty| format!("  {ty} {}[{}];", field.name, *length)),
                GpuTypeStructFieldType::Buffer {
                    element,
                    access,
                    coherent,
                    atomic,
                    optional,
                } => {
                    let coherent_prefix = if *coherent {
                        "coherent(device) "
                    } else {
                        ""
                    };
                    let const_prefix = match access {
                        KernelBufferAccess::Read => "const ",
                        KernelBufferAccess::ReadWrite => "",
                    };
                    let nullability = if *optional {
                        "_Nullable"
                    } else {
                        "_Nonnull"
                    };
                    let metal_element = if *atomic {
                        rust_to_metal_atomic(element.as_ref())
                    } else if element.as_ref() == "void" {
                        Ok("void")
                    } else {
                        rust_to_metal(element.as_ref())
                    };
                    metal_element.map(|el| {
                        format!("  {coherent_prefix}{const_prefix}device {el}* {nullability} {};", field.name)
                    })
                },
            };
            docs.chain(once(decl))
        }))
        .chain(once(Ok(format!("}} {};", gpu_type_struct.name.as_ref()))))
        .process_results(|mut it| it.join("\n"))
}
