use std::collections::BTreeMap;

use anyhow::{Context, bail, ensure};
use itertools::Itertools;
use shader_slang::{
    ParameterCategory, ScalarType, TypeKind,
    reflection::{EntryPoint, Shader},
};

#[derive(Debug, PartialEq)]
pub struct SlangEntryPointAbi {
    pub name: String,
    pub group_size: [u32; 3],
    pub block_size: usize,
    pub fields: Vec<SlangFieldAbi>,
}

#[derive(Debug, PartialEq)]
pub struct SlangFieldAbi {
    pub name: String,
    pub offset: usize,
    pub size: usize,
    pub layout: Option<SlangPointeeAbi>,
}

#[derive(Debug, PartialEq)]
pub struct SlangPointeeAbi {
    pub name: String,
    pub stride: usize,
    pub alignment: usize,
}

pub struct SlangEntryPointVariant {
    pub types: Vec<String>,
    pub abi: SlangEntryPointAbi,
    pub spirv: String,
    pub native_bf16: Option<String>,
}

pub fn specialization_ids(
    program: &Shader,
    declared: &BTreeMap<String, ScalarType>,
) -> anyhow::Result<BTreeMap<String, u32>> {
    let mut ids = BTreeMap::new();
    for parameter in program.parameters() {
        let name = parameter.name().context("Slang global parameter has no name")?;
        let layout = parameter.type_layout().context("Slang global parameter has no layout")?;
        let wire = declared
            .get(name)
            .with_context(|| format!("global '{name}' is not a specialization of a kernel in this module"))?;
        let mut categories = layout.categories();
        ensure!(
            matches!((categories.next(), categories.next()), (Some(ParameterCategory::SpecializationConstant), None))
                && layout.scalar_type() == Some(*wire),
            "global '{name}' is not a {wire:?} specialization constant"
        );
        let id = u32::try_from(parameter.offset(ParameterCategory::SpecializationConstant))?;
        ensure!(
            ids.insert(name.to_owned(), id).is_none(),
            "global '{name}' is linked as more than one specialization constant"
        );
    }
    Ok(ids)
}

impl SlangEntryPointAbi {
    pub fn from_reflection(entry_point: &EntryPoint) -> anyhow::Result<Self> {
        let name = entry_point.name().context("Slang entry point has no name")?.to_owned();
        let block = entry_point.type_layout().context("Slang entry point has no layout")?;
        let block_size = if block.categories().any(|category| matches!(category, ParameterCategory::PushConstantBuffer))
        {
            ensure!(matches!(block.kind(), TypeKind::ConstantBuffer), "'{name}': push constants are not a block");
            block
                .element_type_layout()
                .context("push-constant block has no element layout")?
                .size(ParameterCategory::Uniform)
        } else {
            0
        };

        let mut fields = Vec::new();
        for parameter in entry_point.parameters() {
            let parameter_name = parameter.name().context("Slang entry point parameter has no name")?;
            let layout = parameter.type_layout().context("Slang entry point parameter has no layout")?;
            let mut categories = layout.categories();
            match (categories.next(), categories.next()) {
                (None, None) if parameter.semantic_name().is_some() => continue,
                (Some(ParameterCategory::Uniform), None) => {},
                _ => bail!("'{name}': parameter '{parameter_name}' has unsupported categories"),
            }
            let described = match layout.kind() {
                TypeKind::Pointer => Some(layout.element_type_layout().context("pointer has no pointee layout")?),
                TypeKind::Struct => Some(layout),
                TypeKind::Scalar | TypeKind::Enum => None,
                kind => bail!("'{name}': parameter '{parameter_name}' has unsupported kind {kind:?}"),
            };
            let described = described
                .map(|pointee| {
                    let stride = pointee.stride(ParameterCategory::Uniform);
                    let alignment = usize::try_from(pointee.alignment(ParameterCategory::Uniform))?;
                    ensure!(
                        alignment > 0 && stride > 0 && stride.is_multiple_of(alignment),
                        "'{name}': pointee of '{parameter_name}' has stride {stride} and alignment {alignment}"
                    );
                    Ok(SlangPointeeAbi {
                        name: pointee.name().context("pointee has no name")?.to_owned(),
                        stride,
                        alignment,
                    })
                })
                .transpose()?;
            fields.push(SlangFieldAbi {
                name: parameter_name.to_owned(),
                offset: parameter.offset(ParameterCategory::Uniform),
                size: layout.size(ParameterCategory::Uniform),
                layout: described,
            });
        }
        let mut end = 0;
        for field in fields.iter().sorted_by_key(|field| field.offset) {
            ensure!(field.size > 0 && field.offset >= end, "'{name}': argument '{}' overlaps another", field.name);
            end = field.offset + field.size;
        }
        ensure!(end <= block_size && block_size.is_multiple_of(4), "'{name}': block of {block_size} bytes holds {end}");

        let [x, y, z] = entry_point.compute_thread_group_size();
        Ok(Self {
            name,
            group_size: [u32::try_from(x)?, u32::try_from(y)?, u32::try_from(z)?],
            block_size,
            fields,
        })
    }
}
