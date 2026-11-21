use std::iter::once;

use itertools::Itertools;

use crate::{
    common::{
        gpu_types::{GpuTypeStruct, GpuTypeStructFieldType},
        kernel::KernelBufferAccess,
    },
    metal::gpu_types::{rust_to_metal, rust_to_metal_atomic},
};

pub fn gpu_type_gen_struct(gpu_type_struct: &GpuTypeStruct) -> anyhow::Result<String> {
    once(Ok("typedef struct {".into()))
        .chain(gpu_type_struct.fields.iter().map(|field| match &field.ty {
            GpuTypeStructFieldType::Scalar(ty) => Ok(format!("  {} {};", rust_to_metal(ty.as_ref())?, field.name)),
            GpuTypeStructFieldType::Array {
                element,
                length,
            } => Ok(format!("  {} {}[{}];", rust_to_metal(element.as_ref())?, field.name, *length)),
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
                let metal_element = if *atomic {
                    rust_to_metal_atomic(element.as_ref())?
                } else {
                    rust_to_metal(element.as_ref())?
                };
                let nullability = if *optional {
                    "_Nullable"
                } else {
                    "_Nonnull"
                };
                Ok(format!("  {coherent_prefix}{const_prefix}device {metal_element}* {nullability} {};", field.name))
            },
        }))
        .chain(once(Ok(format!("}} {};", gpu_type_struct.name.as_ref()))))
        .process_results(|mut it| it.join("\n"))
}
