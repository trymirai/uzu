use std::{
    collections::{BTreeMap, HashSet},
    fs,
    path::Path,
};

use anyhow::Context;
use itertools::Itertools;

use crate::common::gpu_types::{GpuType, GpuTypes, format_doc_comments};

mod gpu_type_constant;
mod gpu_type_enum;
mod gpu_type_option_set;
mod gpu_type_struct;

use gpu_type_constant::gpu_type_gen_constant;
use gpu_type_enum::gpu_type_gen_enum;
use gpu_type_option_set::gpu_type_gen_option_set;
use gpu_type_struct::gpu_type_gen_struct;

pub fn gpu_type_gen(
    gpu_types_dir: &Path,
    gpu_types: &[&GpuTypes],
) -> anyhow::Result<()> {
    let mut files: BTreeMap<&str, (Vec<Box<str>>, Vec<&GpuType>)> = BTreeMap::new();
    for gpu_type_file in gpu_types.iter().flat_map(|gpu_types| &gpu_types.files) {
        let non_buffer_types: Vec<&GpuType> =
            gpu_type_file.types.iter().filter(|ty| !matches!(ty, GpuType::Struct(s) if s.has_buffers())).collect();
        if !non_buffer_types.is_empty() {
            let (docs, types) = files.entry(&gpu_type_file.name).or_default();
            docs.extend(gpu_type_file.docs.iter().cloned());
            types.extend(non_buffer_types);
        }
    }

    fs::create_dir_all(gpu_types_dir).context("cannot create output directory")?;
    let mut written = HashSet::new();
    for (name, (docs, types)) in files {
        let file_path = gpu_types_dir.join(name).with_extension("slang");
        gpu_type_gen_file(&file_path, &docs, &types)
            .with_context(|| format!("Cannot generate gpu types for {name}"))?;
        written.insert(file_path);
    }

    for entry in fs::read_dir(gpu_types_dir).context("cannot list generated gpu types")? {
        let path = entry?.path();
        if !written.contains(&path) {
            fs::remove_file(&path).with_context(|| format!("cannot remove {}", path.display()))?;
        }
    }

    Ok(())
}

fn gpu_type_gen_file(
    file_path: &Path,
    file_docs: &[Box<str>],
    types: &[&GpuType],
) -> anyhow::Result<()> {
    let body = types
        .iter()
        .map(|gpu_type| match gpu_type {
            GpuType::Constant(gpu_type_constant) => gpu_type_gen_constant(gpu_type_constant)
                .with_context(|| format!("Failed to generate bindings for {gpu_type_constant:?}")),
            GpuType::Enum(gpu_type_enum) => gpu_type_gen_enum(gpu_type_enum)
                .with_context(|| format!("Failed to generate bindings for {gpu_type_enum:?}")),
            GpuType::Struct(gpu_type_struct) => gpu_type_gen_struct(gpu_type_struct)
                .with_context(|| format!("Failed to generate bindings for {gpu_type_struct:?}")),
            GpuType::OptionSet(gpu_type_option_set) => gpu_type_gen_option_set(gpu_type_option_set)
                .with_context(|| format!("Failed to generate bindings for {gpu_type_option_set:?}")),
        })
        .process_results(|mut it| it.join("\n\n"))?;

    let new_contents = if file_docs.is_empty() {
        body
    } else {
        format!("{}\n\n{body}", format_doc_comments(file_docs, "").join("\n"))
    };

    // Avoid advancing mtime if the contents are the same
    if !fs::read(file_path).is_ok_and(|old_contents| old_contents == new_contents.as_bytes()) {
        fs::write(file_path, new_contents).context("cannot write output")?;
    }

    Ok(())
}
