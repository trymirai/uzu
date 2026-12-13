use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    iter::once,
    path::{Path, PathBuf},
};

use anyhow::{Context, bail, ensure};
use itertools::Itertools;
use proc_macro2::{Span, TokenStream, TokenTree};
use quote::{ToTokens, format_ident, quote};
use syn::{Expr, Ident, LitCStr, Type, parse_quote};

use crate::{
    common::{
        expr_rewrite::{qualify_enum_path, rewrite_paths_with},
        gpu_type_paths::{GpuTypeKind, GpuTypePaths},
        gpu_types::{GpuType, GpuTypes},
        identifiers::KernelName,
        kernel::{Kernel, KernelArgumentType, KernelBufferAccess, KernelParameterType},
    },
    slang::{SlangArgumentType, SlangKernel, SlangParameterType, slang2rust, specialization_name},
    vulkan::{
        slang_entry_point_abi::{SlangEntryPointAbi, SlangEntryPointVariant, SlangFieldAbi},
        vulkan_target::AXIS_FOLD_GROUPS,
    },
};

pub fn binding_file(
    output_base: &Path,
    kernel_name: &str,
) -> PathBuf {
    output_base.with_file_name(binding_module(kernel_name).to_string()).with_extension("rs")
}

pub fn bindgen_umbrella(modules: &[(PathBuf, &[Kernel], &[KernelName])]) -> anyhow::Result<TokenStream> {
    let mut bindings = Vec::new();
    let mut kernel_types = Vec::new();
    for (output_base, public, private) in modules {
        let names = public.iter().map(|kernel| (&kernel.name, true)).chain(private.iter().map(|name| (name, false)));
        for (kernel_name, is_public) in names {
            let file = binding_file(output_base, kernel_name);
            let file = file.to_str().context("binding path is not UTF-8")?;
            let module = binding_module(kernel_name);
            let ty = format_ident!("{kernel_name}VulkanKernel");
            bindings.push(quote! {
                #[path = #file]
                mod #module;
                pub use #module::#ty;
            });
            if is_public {
                let kernel_trait = format_ident!("{kernel_name}Kernel");
                kernel_types.push(quote! { type #kernel_trait = #ty; });
            }
        }
    }
    Ok(quote! {
        #(#bindings)*

        macro_rules! autogen_kernels {
            () => {
                #(#kernel_types)*
            }
        }
    })
}

pub fn bindgen(
    info: &SlangKernel,
    kernel: &Kernel,
    variants: &[SlangEntryPointVariant],
    spec_ids: &BTreeMap<String, u32>,
    gpu_type_paths: &GpuTypePaths,
    gpu_types: &[&GpuTypes],
) -> anyhow::Result<TokenStream> {
    let kernel_name: &str = &kernel.name;
    let struct_name = format_ident!("{kernel_name}VulkanKernel");
    let first = variants.first().context("kernel has no entry points")?;
    let abi = &first.abi;
    ensure!(
        variants.iter().all(|variant| {
            let other = &variant.abi;
            other.block_size == abi.block_size
                && other
                    .fields
                    .iter()
                    .map(|field| (&field.name, field.offset, field.size))
                    .eq(abi.fields.iter().map(|field| (&field.name, field.offset, field.size)))
        }),
        "{kernel_name}: variants differ in push-constant layout"
    );
    ensure!(abi.block_size <= 256, "{kernel_name}: push-constant block of {} bytes exceeds 256", abi.block_size);

    let specializations = specialization_constants(info, spec_ids, gpu_type_paths)?;
    let pipeline_variants = pipeline_variant_argument(info, spec_ids, gpu_types, gpu_type_paths)?;
    let mut layout_checks = stride_checks(kernel, variants, gpu_type_paths)?;
    ensure!(
        kernel.arguments.len() == abi.fields.len() + usize::from(pipeline_variants.is_some()),
        "{kernel_name}: arguments and reflected fields differ"
    );
    let ArgumentEncoding {
        parameters,
        packing,
        reads,
        writes,
    } = encode_arguments(
        kernel_name,
        kernel,
        variants,
        abi,
        pipeline_variants.as_ref(),
        gpu_type_paths,
        &mut layout_checks,
    )?;
    let (conditions, specialization_conditions) = presence_checks(kernel_name, info, gpu_type_paths)?;
    let (new_preconditions, encode_preconditions) = preconditions(kernel_name, info, gpu_type_paths)?;
    let Dispatch {
        grid,
        group_sizes,
        dimensions,
    } = dispatch_plan(kernel_name, info, variants, gpu_type_paths)?;
    let grid_count = grid.len();

    let mut used_idents = HashSet::new();
    collect_idents(quote! { #(#conditions)* #(#encode_preconditions)* #(#grid)* #dimensions }, &mut used_idents);
    let (referenced, referenced_types): (Vec<_>, Vec<_>) = kernel
        .parameters
        .iter()
        .filter_map(|parameter| match &parameter.ty {
            KernelParameterType::Value(text) if used_idents.contains(parameter.name.as_ref()) => {
                Some((format_ident!("{}", parameter.name.as_ref()), text))
            },
            _ => None,
        })
        .map(|(name, text)| Ok((name, gpu_type_paths.resolve_type(text)?)))
        .collect::<anyhow::Result<Vec<_>>>()?
        .into_iter()
        .unzip();

    let required_subgroup_size = match info
        .required_subgroup_size
        .as_deref()
        .map(|text| host_expression(kernel_name, gpu_type_paths, text))
        .transpose()?
    {
        Some(size) => quote! { Some(#size) },
        None => quote! { None },
    };
    let kernel_cstr =
        LitCStr::new(&std::ffi::CString::new(kernel_name).context("kernel name contains NUL")?, Span::call_site());
    let subgroup_size = quote! { __dsl_subgroup_size };
    let (pipeline_keys, pipeline) =
        pipeline_code(pipeline_variants.as_ref(), &specializations, abi.block_size, &subgroup_size)?;
    let pipeline_count = pipeline_keys.len();
    let block_size = abi.block_size;
    let read_count = reads.len();
    let write_count = writes.len();

    let entry_selection = select_entry(info, variants)?;
    let new_parameters = kernel
        .parameters
        .iter()
        .map(|parameter| {
            let name = format_ident!("{}", parameter.name.as_ref());
            Ok(match &parameter.ty {
                KernelParameterType::Type => quote! { #name: crate::data_type::DataType },
                KernelParameterType::Value(text) => {
                    let ty: Type = gpu_type_paths.resolve_type(text)?;
                    quote! { #name: #ty }
                },
            })
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    let kernel_trait = format_ident!("{kernel_name}Kernel");
    let trait_for = info.public.then(|| quote! { crate::backends::common::kernel::#kernel_trait for });
    let backend = info.public.then(|| quote! { type Backend = crate::backends::vulkan::Vulkan; });
    let visibility = (!info.public).then(|| quote! { pub });

    Ok(quote! {
        use crate::backends::vulkan::{
            Error, VkBuffer, VkCommandBufferEncoding, VkComputePipeline, VkComputePipelineKey, VkContext,
        };

        #(#layout_checks)*

        #[allow(non_snake_case)]
        pub struct #struct_name {
            pipelines: [std::sync::Arc<VkComputePipeline>; #pipeline_count],
            #(#referenced: #referenced_types,)*
        }

        #[allow(non_snake_case)]
        impl #trait_for #struct_name {
            #backend

            #visibility fn new(context: &VkContext #(, #new_parameters)*) -> Result<Self, Error> {
                let (entry_point, spirv) = #entry_selection;
                #(#specialization_conditions)*
                #(#new_preconditions)*
                let __dsl_group_size = [#(#group_sizes),*];
                let __dsl_subgroup_size =
                    context.device().physical_device.preferred_subgroup_size(__dsl_group_size, #required_subgroup_size);
                context.device().physical_device.limits.check_work_group(
                    #kernel_name,
                    __dsl_group_size,
                    __dsl_subgroup_size,
                )?;
                let pipelines = [#(context.pipelines().get(#pipeline_keys)?),*];
                Ok(Self {
                    pipelines,
                    #(#referenced,)*
                })
            }

            #visibility fn encode(
                &self,
                #(#parameters,)*
                command_buffer: &mut VkCommandBufferEncoding,
            ) {
                #(let #referenced = self.#referenced;)*
                #(#conditions)*
                #(#encode_preconditions)*
                let __dsl_grid: [u32; #grid_count] = [#(#grid),*];
                if __dsl_grid.contains(&0) {
                    return;
                }
                let mut __dsl_block = [0u8; #block_size];
                #(#packing)*
                let __dsl_reads: [Option<(&std::sync::Arc<VkBuffer>, std::ops::Range<u64>)>; #read_count] = [#(#reads),*];
                let __dsl_writes: [Option<(&std::sync::Arc<VkBuffer>, std::ops::Range<u64>)>; #write_count] = [#(#writes),*];
                command_buffer.encode_dispatch(
                    #kernel_cstr,
                    #pipeline,
                    &__dsl_block,
                    #dimensions,
                    &__dsl_reads,
                    &__dsl_writes,
                )
            }
        }
    })
}

struct PipelineVariants {
    selector: Ident,
    paths: Vec<TokenStream>,
    id: u32,
}

struct ArgumentEncoding {
    parameters: Vec<TokenStream>,
    packing: Vec<TokenStream>,
    reads: Vec<TokenStream>,
    writes: Vec<TokenStream>,
}

struct Dispatch {
    grid: Vec<Expr>,
    group_sizes: Vec<Expr>,
    dimensions: TokenStream,
}

fn specialization_constants(
    info: &SlangKernel,
    spec_ids: &BTreeMap<String, u32>,
    gpu_type_paths: &GpuTypePaths,
) -> anyhow::Result<Vec<(u32, TokenStream)>> {
    info.arguments
        .iter()
        .filter_map(|arg| match &arg.argument_type {
            SlangArgumentType::Specialize {
                condition,
            } => Some((arg, condition.is_some())),
            _ => None,
        })
        .map(|(arg, optional)| {
            let name = format_ident!("{}", arg.name);
            let id = specialization_id(&info.name, spec_ids, &arg.name)?;
            let value = match (arg.slang_type.as_str(), optional) {
                ("uint", false) => quote! { #name },
                ("uint", true) => quote! { #name.unwrap_or(0) },
                ("bool", false) => quote! { u32::from(#name) },
                (ty, false) if gpu_type_paths.kind_for(ty) == Some(GpuTypeKind::Enum) => quote! { (#name as u32) },
                (ty, true) if gpu_type_paths.kind_for(ty) == Some(GpuTypeKind::Enum) => {
                    quote! { #name.map_or(0, |value| value as u32) }
                },
                (other, _) => bail!("{}: unsupported specialization type '{other}' for '{}'", info.name, arg.name),
            };
            Ok((id, value))
        })
        .collect()
}

fn pipeline_variant_argument(
    info: &SlangKernel,
    spec_ids: &BTreeMap<String, u32>,
    gpu_types: &[&GpuTypes],
    gpu_type_paths: &GpuTypePaths,
) -> anyhow::Result<Option<PipelineVariants>> {
    let Some(argument) = info.arguments.iter().find(|arg| arg.pipeline_variants) else {
        return Ok(None);
    };
    let short = argument.slang_type.as_str();
    ensure!(
        gpu_type_paths.kind_for(short) == Some(GpuTypeKind::Enum),
        "{}: PipelineVariants argument '{}' has type '{short}', not a canonical GPU enum",
        info.name,
        argument.name
    );
    let ty = gpu_type_paths.resolve_type(short)?;
    let canonical = gpu_types
        .iter()
        .flat_map(|types| types.files.iter())
        .flat_map(|file| &file.types)
        .find_map(|candidate| match candidate {
            GpuType::Enum(candidate) if candidate.name.as_ref() == short => Some(candidate),
            _ => None,
        })
        .with_context(|| format!("{}: no canonical enum '{short}'", info.name))?;
    let paths = canonical
        .variants
        .iter()
        .map(|variant| {
            let variant = format_ident!("{}", variant.name.as_ref());
            quote! { #ty::#variant }
        })
        .collect();
    Ok(Some(PipelineVariants {
        selector: format_ident!("{}", argument.name),
        paths,
        id: specialization_id(&info.name, spec_ids, &argument.name)?,
    }))
}

fn stride_checks(
    kernel: &Kernel,
    variants: &[SlangEntryPointVariant],
    gpu_type_paths: &GpuTypePaths,
) -> anyhow::Result<Vec<TokenStream>> {
    let mut strides = BTreeSet::new();
    for variant in variants {
        for field in &variant.abi.fields {
            let buffer = kernel.arguments.iter().any(|argument| {
                argument.name.as_ref() == field.name && matches!(argument.ty, KernelArgumentType::Buffer(_))
            });
            if buffer
                && let Some(pointee) = &field.layout
                && gpu_type_paths.kind_for(&pointee.name) != Some(GpuTypeKind::Struct)
            {
                strides.insert((data_type(&pointee.name)?.to_string(), pointee.stride));
            }
        }
    }
    Ok(strides
        .iter()
        .map(|(data_type, stride)| {
            let data_type = format_ident!("{data_type}");
            quote! { const _: () = assert!(crate::data_type::DataType::#data_type.size_in_bytes() == #stride); }
        })
        .collect())
}

fn canonical_pointee<'a>(
    kernel_name: &str,
    variants: &[SlangEntryPointVariant],
    gpu_type_paths: &'a GpuTypePaths,
    field: &SlangFieldAbi,
    checked: &mut HashSet<&'a str>,
    layout_checks: &mut Vec<TokenStream>,
) -> anyhow::Result<Option<(&'a str, Type, usize, usize)>> {
    let Some(layout) = &field.layout else {
        return Ok(None);
    };
    let pointee = &layout.name;
    if pointee == "uint" {
        ensure!(
            layout.stride == 4 && layout.alignment == 4,
            "{kernel_name}: '{}' does not have the layout of u32",
            field.name
        );
        return Ok(Some(("u32", parse_quote! { u32 }, 4, 4)));
    }
    let Some(path) =
        gpu_type_paths.full_path_for(pointee).filter(|_| gpu_type_paths.kind_for(pointee) == Some(GpuTypeKind::Struct))
    else {
        return Ok(None);
    };
    ensure!(
        variants.iter().all(|variant| variant.abi.fields.iter().any(|other| other == field)),
        "{kernel_name}: variants differ in the layout of '{}'",
        field.name
    );
    let ty: Type = syn::parse_str(path)?;
    if !checked.insert(path) {
        return Ok(Some((path, ty, layout.stride, layout.alignment)));
    }
    let message = format!("{kernel_name}: {path} does not have the layout Slang reflects");
    let stride = layout.stride;
    let alignment = layout.alignment;
    layout_checks.push(quote! {
        const _: () = assert!(size_of::<#ty>() == #stride && align_of::<#ty>() == #alignment, #message);
    });
    Ok(Some((path, ty, stride, alignment)))
}

fn encode_arguments(
    kernel_name: &str,
    kernel: &Kernel,
    variants: &[SlangEntryPointVariant],
    abi: &SlangEntryPointAbi,
    pipeline_variants: Option<&PipelineVariants>,
    gpu_type_paths: &GpuTypePaths,
    layout_checks: &mut Vec<TokenStream>,
) -> anyhow::Result<ArgumentEncoding> {
    let mut parameters = Vec::new();
    let mut packing = Vec::new();
    let mut reads = Vec::new();
    let mut writes = Vec::new();
    let mut checked = HashSet::new();
    for argument in &kernel.arguments {
        let name = format_ident!("{}", argument.name.as_ref());
        if let Some(PipelineVariants {
            selector,
            ..
        }) = pipeline_variants
            && let KernelArgumentType::Value(text) = &argument.ty
            && *selector == name
        {
            let ty: Type = gpu_type_paths.resolve_type(text)?;
            parameters.push(quote! { #name: #ty });
            continue;
        }
        let field = abi
            .fields
            .iter()
            .find(|field| field.name == argument.name.as_ref())
            .with_context(|| format!("{kernel_name}: no reflected field for '{name}'"))?;
        let start = field.offset;
        let end = start + field.size;
        let canonical = canonical_pointee(kernel_name, variants, gpu_type_paths, field, &mut checked, layout_checks)?;
        let (argument_type, bytes) = match (&argument.ty, canonical) {
            (KernelArgumentType::Buffer(access), _) => {
                ensure!(field.size == 8 && field.layout.is_some(), "{kernel_name}: '{name}' is not a device address");
                let (reference, list) = match access {
                    KernelBufferAccess::Read => (quote! { crate::backends::common::BufferRef }, &mut reads),
                    KernelBufferAccess::ReadWrite => (quote! { crate::backends::common::BufferMut }, &mut writes),
                };
                let resolve = quote! {{
                    let (buffer, range) = #reference::parts(#name);
                    VkBuffer::resolve(buffer, range)
                }};
                let (pack, declared, address) = if argument.conditional {
                    (
                        quote! { let #name = #name.map(|#name| #resolve); },
                        quote! { #name.as_ref().map(|(buffer, range)| (*buffer, range.clone())) },
                        quote! { #name.as_ref().map_or(0, |(buffer, range)| buffer.device_address() + range.start) },
                    )
                } else {
                    (
                        quote! { let #name = #resolve; },
                        quote! { Some((#name.0, #name.1.clone())) },
                        quote! { (#name.0.device_address() + #name.1.start) },
                    )
                };
                packing.push(pack);
                list.push(declared);
                (
                    quote! { impl #reference<Backend = crate::backends::vulkan::Vulkan> },
                    quote! { #address.to_ne_bytes() },
                )
            },
            (KernelArgumentType::Value(text), Some((path, ty, stride, _)))
                if gpu_type_paths.full_path_for(text) == Some(path) =>
            {
                ensure!(field.size == stride, "{kernel_name}: '{name}' of {} bytes is not one {path}", field.size);
                let cast = quote! { bytemuck::cast::<#ty, [u8; #stride]> };
                let bytes = if argument.conditional {
                    quote! { #name.map_or([0; #stride], #cast) }
                } else {
                    quote! { #cast(#name) }
                };
                (quote! { #ty }, bytes)
            },
            (KernelArgumentType::Value(text), Some((path, ty, _, alignment))) => {
                ensure!(
                    field.size == 8
                        && !argument.conditional
                        && gpu_type_paths.resolve_type(text)? == parse_quote! { &[#ty] },
                    "{kernel_name}: '{name}' of type '{text}' is not a device address of a canonical '{path}' slice"
                );
                ensure!(alignment <= 64, "{kernel_name}: '{path}' needs alignment {alignment} above 64");
                packing.push(quote! { let #name = command_buffer.upload(#name); });
                reads.push(quote! { #name.as_ref().map(|(buffer, range)| (buffer, range.clone())) });
                let address =
                    quote! { #name.as_ref().map_or(0, |(buffer, range)| buffer.device_address() + range.start) };
                (quote! { &[#ty] }, quote! { #address.to_ne_bytes() })
            },
            (KernelArgumentType::Value(text), _) => {
                ensure!(field.size == 4 && field.layout.is_none(), "{kernel_name}: '{name}' is not a 4-byte {text}");
                let ty: Type = gpu_type_paths.resolve_type(text)?;
                let value = match text.as_ref() {
                    "u32" | "i32" | "f32" => quote! { #name },
                    "bool" => quote! { u32::from(#name) },
                    short if gpu_type_paths.kind_for(short) == Some(GpuTypeKind::Enum) => quote! { (#name as u32) },
                    other => bail!("{kernel_name}: unsupported type '{other}' for '{name}'"),
                };
                let bytes = if argument.conditional {
                    quote! { #name.map_or([0; 4], |#name| #value.to_ne_bytes()) }
                } else {
                    quote! { #value.to_ne_bytes() }
                };
                (quote! { #ty }, bytes)
            },
        };
        parameters.push(if argument.conditional {
            quote! { #name: Option<#argument_type> }
        } else {
            quote! { #name: #argument_type }
        });
        packing.push(quote! { __dsl_block[#start..#end].copy_from_slice(&#bytes); });
    }
    Ok(ArgumentEncoding {
        parameters,
        packing,
        reads,
        writes,
    })
}

fn presence_checks(
    kernel_name: &str,
    info: &SlangKernel,
    gpu_type_paths: &GpuTypePaths,
) -> anyhow::Result<(Vec<TokenStream>, Vec<TokenStream>)> {
    let mut conditions = Vec::new();
    let mut specialization_conditions = Vec::new();
    for argument in &info.arguments {
        let (SlangArgumentType::Buffer {
            condition,
            ..
        }
        | SlangArgumentType::Uniform {
            condition,
        }
        | SlangArgumentType::Specialize {
            condition,
        }) = &argument.argument_type
        else {
            continue;
        };
        let Some(condition) = condition else {
            continue;
        };
        let name = format_ident!("{}", argument.name);
        let condition = host_expression(kernel_name, gpu_type_paths, condition)?;
        let message =
            format!("{kernel_name}: argument '{name}' must be present exactly when {}", quote! { #condition });
        let check = quote! { assert_eq!(#name.is_some(), #condition, "{}", #message); };
        match argument.argument_type {
            SlangArgumentType::Specialize {
                ..
            } => specialization_conditions.push(check),
            _ => conditions.push(check),
        }
    }
    Ok((conditions, specialization_conditions))
}

fn preconditions(
    kernel_name: &str,
    info: &SlangKernel,
    gpu_type_paths: &GpuTypePaths,
) -> anyhow::Result<(Vec<TokenStream>, Vec<TokenStream>)> {
    let mut new_preconditions = Vec::new();
    let mut encode_preconditions = Vec::new();
    for (phase, text) in &info.preconditions {
        let condition = host_expression(kernel_name, gpu_type_paths, text)?;
        match phase.as_str() {
            "new" => new_preconditions.push(quote! {
                if !(#condition) {
                    return Err(crate::backends::vulkan::VkKernelError::KernelPrecondition {
                        kernel: #kernel_name,
                        condition: #text,
                    }.into());
                }
            }),
            _ => {
                let message = format!("{kernel_name}: precondition {text} violated");
                encode_preconditions.push(quote! { assert!(#condition, "{}", #message); });
            },
        }
    }
    Ok((new_preconditions, encode_preconditions))
}

fn dispatch_plan(
    kernel_name: &str,
    info: &SlangKernel,
    variants: &[SlangEntryPointVariant],
    gpu_type_paths: &GpuTypePaths,
) -> anyhow::Result<Dispatch> {
    let mut axes = Vec::new();
    let mut groups = Vec::new();
    let mut group_sizes = Vec::new();
    for argument in &info.arguments {
        match &argument.argument_type {
            SlangArgumentType::Axis {
                threads: total,
                threads_in_group: size,
            } => {
                axes.push(host_expression(kernel_name, gpu_type_paths, total)?);
                group_sizes.push(host_expression(kernel_name, gpu_type_paths, size)?);
            },
            SlangArgumentType::Groups {
                groups: count,
            } => groups.push(host_expression(kernel_name, gpu_type_paths, count)?),
            SlangArgumentType::Threads {
                threads: size,
            } => group_sizes.push(host_expression(kernel_name, gpu_type_paths, size)?),
            SlangArgumentType::Buffer {
                ..
            }
            | SlangArgumentType::Uniform {
                ..
            }
            | SlangArgumentType::Specialize {
                ..
            }
            | SlangArgumentType::ThreadContext => {},
        }
    }
    let axis = !axes.is_empty();
    let grid = if axis {
        axes
    } else {
        groups
    };
    while group_sizes.len() < 3 {
        group_sizes.push(parse_quote! { 1u32 });
    }
    if axis {
        for variant in variants {
            for (index, &size) in variant.abi.group_size.iter().enumerate().skip(grid.len()) {
                ensure!(
                    size == 1,
                    "{kernel_name}: reflected group size {size} on undispatched axis {index} for {}",
                    variant.abi.name
                );
            }
        }
    }
    let counts: Vec<_> = (0..3)
        .map(|index| match (index < grid.len(), axis) {
            (true, true) => {
                let size = &group_sizes[index];
                quote! { __dsl_grid[#index].div_ceil(#size) }
            },
            (true, false) => quote! { __dsl_grid[#index] },
            (false, _) => quote! { 1 },
        })
        .collect();
    let dimensions = if axis && grid.len() == 1 {
        let groups = &counts[0];
        let fold = AXIS_FOLD_GROUPS;
        quote! {{
            let __dsl_groups: u32 = #groups;
            if __dsl_groups > #fold { [#fold, __dsl_groups.div_ceil(#fold), 1] } else { [__dsl_groups, 1, 1] }
        }}
    } else {
        quote! { [#(#counts),*] }
    };
    Ok(Dispatch {
        grid,
        group_sizes,
        dimensions,
    })
}

// Pipeline keys, one per pipeline variant, and the expression selecting the encoded pipeline.
fn pipeline_code(
    pipeline_variants: Option<&PipelineVariants>,
    specializations: &[(u32, TokenStream)],
    block_size: usize,
    required_subgroup_size: &TokenStream,
) -> anyhow::Result<(Vec<TokenStream>, TokenStream)> {
    let block_size = u32::try_from(block_size)?;
    let specialization = specializations.iter().map(|(id, value)| quote! { (#id, #value) }).collect::<Vec<_>>();
    let key = |variant: Option<TokenStream>| {
        quote! {
            VkComputePipelineKey {
                spirv,
                entry_point,
                specialization: vec![#(#specialization,)* #variant],
                push_constant_size: #block_size,
                required_subgroup_size: #required_subgroup_size,
            }
        }
    };
    Ok(match pipeline_variants {
        None => (vec![key(None)], quote! { &self.pipelines[0] }),
        Some(PipelineVariants {
            selector,
            paths,
            id,
        }) => {
            let indices = 0..paths.len();
            (
                paths.iter().map(|path| key(Some(quote! { (#id, #path as u32) }))).collect(),
                quote! { match #selector { #(#paths => &self.pipelines[#indices],)* } },
            )
        },
    })
}

fn select_entry(
    info: &SlangKernel,
    variants: &[SlangEntryPointVariant],
) -> anyhow::Result<TokenStream> {
    let entry = |variant: &SlangEntryPointVariant| {
        let entry_point = &variant.abi.name;
        let object = &variant.spirv;
        let spirv = match &variant.native_bf16 {
            Some(native) => quote! {
                if context.device().physical_device.capabilities.contains(crate::backends::vulkan::VkDeviceCapabilities::BF16_TYPE) {
                    include_bytes!(#native) as &[u8]
                } else {
                    include_bytes!(#object) as &[u8]
                }
            },
            None => quote! { include_bytes!(#object) as &[u8] },
        };
        quote! { (#entry_point, #spirv) }
    };
    if info.parameters.is_empty() {
        return Ok(entry(&variants[0]));
    }
    let kernel_name = info.name.as_str();
    let names: Vec<_> = info.parameters.iter().map(|p| format_ident!("{}", p.name)).collect();
    let mut types = Vec::new();
    let mut values = Vec::new();
    for (parameter, name) in info.parameters.iter().zip(&names) {
        match &parameter.ty {
            SlangParameterType::Type {
                ..
            } => types.push(quote! { #name }),
            SlangParameterType::Value {
                value_type,
                ..
            } if value_type == "bool" => {
                values.push(quote! { u32::from(#name) });
            },
            SlangParameterType::Value {
                ..
            } => values.push(quote! { #name }),
            SlangParameterType::GroupShared {
                ..
            } => unreachable!(),
        }
    }
    let entry_arms =
        variants
            .iter()
            .map(|variant| {
                let patterns = info
                .parameters
                .iter()
                .zip_eq(&variant.types)
                .map(|(parameter, value)| match &parameter.ty {
                    SlangParameterType::Type { .. } => {
                        let dt = data_type(value)?;
                        Ok(quote! { crate::data_type::DataType::#dt })
                    },
                    SlangParameterType::Value { value_type, .. } => match value_type.as_str() {
                        "uint" => Ok(syn::parse_str::<syn::LitInt>(value)?.into_token_stream()),
                        "bool" => Ok(syn::parse_str::<syn::LitBool>(value)?.into_token_stream()),
                        other => bail!(
                            "{kernel_name}: value generic '{}' is {other}; entry points are selected by uint and bool",
                            parameter.name
                        ),
                    },
                    SlangParameterType::GroupShared { .. } => unreachable!(),
                })
                .collect::<anyhow::Result<Vec<_>>>()?;
                let entry = entry(variant);
                Ok(quote! { (#(#patterns,)*) => #entry })
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
    Ok(quote! {
        match (#(#names,)*) {
            #(#entry_arms,)*
            _ => return Err(crate::backends::vulkan::VkKernelError::KernelVariant {
                kernel: #kernel_name,
                data_types: Box::new([#(#types),*]),
                values: Box::new([#(#values),*]),
            }.into()),
        }
    })
}

fn specialization_id(
    kernel_name: &str,
    spec_ids: &BTreeMap<String, u32>,
    argument: &str,
) -> anyhow::Result<u32> {
    let constant = specialization_name(kernel_name, argument);
    spec_ids.get(&constant).copied().with_context(|| format!("{kernel_name}: no specialization constant '{constant}'"))
}

pub fn device_capability(path: &syn::Path) -> bool {
    path.segments.len() == 2 && path.segments[0].ident == "VkDeviceCapabilities"
}

fn host_expression(
    kernel_name: &str,
    gpu_type_paths: &GpuTypePaths,
    text: &str,
) -> anyhow::Result<Expr> {
    let mut expr =
        syn::parse_str::<Expr>(text).with_context(|| format!("{kernel_name}: malformed host expression '{text}'"))?;
    rewrite_paths_with(&mut expr, |path| {
        qualify_enum_path(path, gpu_type_paths)
            .or_else(|| device_capability(path).then(|| parse_quote! { crate::backends::vulkan::#path }))
    });
    Ok(expr)
}

fn data_type(slang_type: &str) -> anyhow::Result<Ident> {
    slang2rust(slang_type, &HashMap::new())
        .map(|rust_type| format_ident!("{}", rust_type.to_uppercase()))
        .with_context(|| format!("no DataType for GPU type '{slang_type}'"))
}

fn binding_module(kernel_name: &str) -> Ident {
    let snake: String = kernel_name
        .chars()
        .enumerate()
        .flat_map(|(i, c)| {
            (i > 0 && c.is_ascii_uppercase()).then_some('_').into_iter().chain(once(c.to_ascii_lowercase()))
        })
        .collect();
    format_ident!("{snake}_vulkan_kernel")
}

fn collect_idents(
    tokens: TokenStream,
    out: &mut HashSet<String>,
) {
    for token in tokens {
        match token {
            TokenTree::Ident(ident) => {
                out.insert(ident.to_string());
            },
            TokenTree::Group(group) => collect_idents(group.stream(), out),
            _ => {},
        }
    }
}
