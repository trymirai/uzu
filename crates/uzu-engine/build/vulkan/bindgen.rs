use std::{
    collections::{BTreeSet, HashMap},
    iter::once,
    path::{Path, PathBuf},
};

use anyhow::{Context, bail, ensure};
use itertools::Itertools;
use proc_macro2::{TokenStream, TokenTree};
use quote::{ToTokens, format_ident, quote};
use shader_slang::ScalarType;
use syn::{Expr, GenericArgument, Ident, PathArguments, Type, parse_quote};

use crate::{
    common::{
        expr_rewrite::{qualify_enum_path, rewrite_paths_with},
        gpu_type_paths::{GpuTypeKind, GpuTypePaths},
        gpu_types::{GpuType, GpuTypeEnum, GpuTypeStructFieldType, GpuTypes},
        identifiers::KernelName,
        kernel::{Kernel, KernelArgumentType, KernelBufferAccess, KernelParameter, KernelParameterType},
    },
    slang::{SlangArgumentType, SlangKernel, slang2rust, specialization_name},
    vulkan::{SlangEntryPointAbi, SlangEntryPointVariant, SlangFieldAbi, vulkan_target::AXIS_FOLD_GROUPS},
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
                kernel_types.push(quote! { type #kernel_trait = crate::backends::vulkan::#ty; });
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
    gpu_type_paths: &GpuTypePaths,
    gpu_types: &[&GpuTypes],
) -> anyhow::Result<TokenStream> {
    let kernel_name: &str = &kernel.name;
    let struct_name = format_ident!("{kernel_name}VulkanKernel");
    let first = variants.first().context("kernel has no entry points")?;
    let abi = &first.abi;
    let layout = |abi: &SlangEntryPointAbi| {
        let fields = abi.fields.iter().map(|field| (field.name.clone(), field.offset, field.size)).collect::<Vec<_>>();
        (abi.block_size, abi.group_size, abi.specialization_ids.clone(), fields)
    };
    ensure!(
        variant_abis(variants).all(|other| layout(other) == layout(abi)),
        "{kernel_name}: variants differ in layout"
    );
    ensure!(abi.block_size <= 256, "{kernel_name}: push-constant block of {} bytes exceeds 256", abi.block_size);

    // Generics select a compiled entry point; the remaining parameters are specialization constants.
    let (generics, specialized): (Vec<_>, Vec<_>) = kernel
        .parameters
        .iter()
        .partition(|parameter| info.parameters.iter().any(|generic| *generic.name == *parameter.name));
    let specializations = specialization_constants(kernel_name, &specialized, abi, gpu_type_paths)?;
    let pipeline_variants = pipeline_variant_argument(kernel_name, info, kernel, abi, gpu_types, gpu_type_paths)?;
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
        gpu_types,
        gpu_type_paths,
        &mut layout_checks,
        info.public,
    )?;
    let (conditions, specialization_conditions) = presence_checks(kernel_name, info, gpu_type_paths)?;
    let (new_preconditions, encode_preconditions) = preconditions(kernel_name, info, gpu_type_paths)?;
    let Dispatch {
        grid,
        group_sizes,
        dimensions,
    } = dispatch_plan(kernel_name, info, abi, gpu_type_paths)?;
    let grid_count = grid.len();

    let host_expressions = quote! { #(#conditions)* #(#encode_preconditions)* #(#grid)* #dimensions };
    let references = |name: &Ident| find_ident(host_expressions.clone(), &|ident| ident == name).is_some();
    let (referenced, referenced_types): (Vec<_>, Vec<_>) = kernel
        .parameters
        .iter()
        .filter_map(|parameter| match &parameter.ty {
            KernelParameterType::Value(text) => Some((format_ident!("{}", parameter.name.as_ref()), text)),
            KernelParameterType::Type => None,
        })
        .filter(|(name, _)| references(name))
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
    let PipelineCode {
        field: pipeline_field,
        construction,
        lookup: pipeline,
    } = pipeline_code(
        pipeline_variants.as_ref(),
        &specializations,
        &referenced,
        abi.block_size,
        &required_subgroup_size,
    )?;
    let block_size = abi.block_size;
    let read_count = reads.len();
    let write_count = writes.len();

    let entry_selection = select_entry(kernel_name, &generics, first, variants)?;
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
            #pipeline_field,
            #(#referenced: #referenced_types,)*
        }

        #[allow(non_snake_case)]
        impl #trait_for #struct_name {
            #backend

            #visibility fn new(context: &VkContext #(, #new_parameters)*) -> Result<Self, Error> {
                let (entry_point, spirv) = #entry_selection;
                #(#specialization_conditions)*
                #(#new_preconditions)*
                context.device().physical_device.limits.check_work_group(
                    #kernel_name,
                    [#(#group_sizes),*],
                    #required_subgroup_size,
                )?;
                #construction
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
                let command_buffer =
                    &mut *crate::backends::common::CommandBufferEncoding::debug_group(command_buffer, #kernel_name);
                let mut __dsl_block = [0u8; #block_size];
                #(#packing)*
                let __dsl_reads: [Option<(&std::sync::Arc<VkBuffer>, std::ops::Range<u64>)>; #read_count] = [#(#reads),*];
                let __dsl_writes: [Option<(&std::sync::Arc<VkBuffer>, std::ops::Range<u64>)>; #write_count] = [#(#writes),*];
                command_buffer.encode_dispatch(
                    #kernel_name,
                    #pipeline,
                    &__dsl_block,
                    #dimensions,
                    __dsl_reads.into_iter().flatten(),
                    __dsl_writes.into_iter().flatten(),
                )
            }
        }
    })
}

struct Specialization {
    value: TokenStream,
    id: u32,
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

struct PipelineCode {
    field: TokenStream,
    construction: TokenStream,
    lookup: TokenStream,
}

fn specialization_constants(
    kernel_name: &str,
    parameters: &[&KernelParameter],
    abi: &SlangEntryPointAbi,
    gpu_type_paths: &GpuTypePaths,
) -> anyhow::Result<Vec<Specialization>> {
    let mut specializations = Vec::new();
    for parameter in parameters {
        let KernelParameterType::Value(text) = &parameter.ty else {
            bail!("{kernel_name}: specialization '{}' is not a value", parameter.name);
        };
        let name = format_ident!("{}", parameter.name.as_ref());
        let ty: Type = gpu_type_paths.resolve_type(text)?;
        let value = match option_inner(&ty) {
            Some(inner) => match syn::parse2(word(kernel_name, gpu_type_paths, &name, inner, &["u32"])?)? {
                Expr::Paren(inner) => {
                    let inner = inner.expr;
                    quote! { #name.map_or(0, |#name| #inner) }
                },
                _ => quote! { #name.unwrap_or(0) },
            },
            None => word(kernel_name, gpu_type_paths, &name, &ty, &["u32", "bool"])?,
        };
        let id = specialization_id(kernel_name, abi, &parameter.name)?;
        specializations.push(Specialization {
            value,
            id,
        });
    }
    Ok(specializations)
}

fn pipeline_variant_argument(
    kernel_name: &str,
    info: &SlangKernel,
    kernel: &Kernel,
    abi: &SlangEntryPointAbi,
    gpu_types: &[&GpuTypes],
    gpu_type_paths: &GpuTypePaths,
) -> anyhow::Result<Option<PipelineVariants>> {
    let mut pipeline_variants = None;
    for argument in info.arguments.iter().filter(|argument| argument.pipeline_variants) {
        let name = argument.name.as_str();
        let Some(KernelArgumentType::Value(text)) =
            kernel.arguments.iter().find(|candidate| candidate.name.as_ref() == name).map(|argument| &argument.ty)
        else {
            bail!("{kernel_name}: PipelineVariants argument '{name}' is not a uniform");
        };
        let ty = gpu_type_paths.resolve_type(text)?;
        let short =
            (gpu_type_paths.kind_for(text) == Some(GpuTypeKind::Enum)).then_some(&**text).with_context(|| {
                format!("{kernel_name}: PipelineVariants argument '{name}' has type '{text}', not a canonical GPU enum")
            })?;
        let canonical =
            canonical_enum(gpu_types, short).with_context(|| format!("{kernel_name}: no canonical enum '{short}'"))?;
        let paths = canonical
            .variants
            .iter()
            .map(|variant| {
                let variant = format_ident!("{}", variant.name.as_ref());
                quote! { #ty::#variant }
            })
            .collect::<Vec<_>>();
        pipeline_variants = Some(PipelineVariants {
            selector: format_ident!("{name}"),
            paths,
            id: specialization_id(kernel_name, abi, name)?,
        });
    }
    Ok(pipeline_variants)
}

fn stride_checks(
    kernel: &Kernel,
    variants: &[SlangEntryPointVariant],
    gpu_type_paths: &GpuTypePaths,
) -> anyhow::Result<Vec<TokenStream>> {
    let mut strides = BTreeSet::new();
    for abi in variant_abis(variants) {
        for field in &abi.fields {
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
    gpu_types: &[&GpuTypes],
    gpu_type_paths: &'a GpuTypePaths,
    field: &SlangFieldAbi,
    layout_checks: &mut Vec<TokenStream>,
) -> anyhow::Result<Option<(&'a str, Type, usize, usize)>> {
    let Some(layout) = &field.layout else {
        return Ok(None);
    };
    let pointee = &layout.name;
    if pointee == "uint" {
        ensure!(
            layout.stride == 4 && layout.alignment == 4 && layout.fields.is_empty(),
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
    let name = &field.name;
    ensure!(
        variant_abis(variants).all(|other| other.fields.iter().any(|other| other == field)),
        "{kernel_name}: variants differ in the layout of '{name}'"
    );
    let canonical = canonical_types(gpu_types)
        .find_map(|candidate| match candidate {
            GpuType::Struct(candidate) if candidate.name.as_ref() == pointee => Some(candidate),
            _ => None,
        })
        .with_context(|| format!("{kernel_name}: no canonical struct '{pointee}'"))?;
    let fields = &layout.fields;
    ensure!(
        canonical.fields.iter().map(|canonical| canonical.name.as_ref()).eq(fields.iter().map(|field| &field.name)),
        "{kernel_name}: '{pointee}' fields differ from the canonical struct"
    );
    let scalar = |text: &str| match text {
        "u32" => Some(ScalarType::Uint32),
        "i32" => Some(ScalarType::Int32),
        "f32" => Some(ScalarType::Float32),
        _ => None,
    };
    for (canonical, reflected) in canonical.fields.iter().zip(fields) {
        let (element, length) = match &canonical.ty {
            GpuTypeStructFieldType::Scalar(element) => (element, None),
            GpuTypeStructFieldType::Array {
                element,
                length,
            } => (element, Some((*length, 4))),
            GpuTypeStructFieldType::Buffer {
                ..
            } => {
                bail!("{kernel_name}: buffer pointer fields in {pointee} are not supported in Vulkan")
            },
        };
        ensure!(
            scalar(element) == Some(reflected.scalar) && reflected.array == length,
            "{kernel_name}: field {pointee}.{} is {element} {length:?} in Rust but {:?} {:?} in Slang",
            reflected.name,
            reflected.scalar,
            reflected.array
        );
    }
    let ty: Type = syn::parse_str(path)?;
    let message = format!("{kernel_name}: {path} does not have the layout Slang reflects");
    let stride = layout.stride;
    let alignment = layout.alignment;
    layout_checks.push(quote! {
        const _: () = assert!(size_of::<#ty>() == #stride && align_of::<#ty>() == #alignment, #message);
    });
    for (canonical, reflected) in canonical.fields.iter().zip(fields) {
        let field_type: Type = match &canonical.ty {
            GpuTypeStructFieldType::Scalar(element) => syn::parse_str(element)?,
            GpuTypeStructFieldType::Array {
                element,
                length,
            } => syn::parse_str(&format!("[{element}; {length}]"))?,
            GpuTypeStructFieldType::Buffer {
                ..
            } => {
                bail!("{kernel_name}: buffer pointer fields in {pointee} are not supported in Vulkan")
            },
        };
        let field_name = format_ident!("{}", reflected.name);
        let offset = reflected.offset;
        let size = reflected.size;
        layout_checks.push(quote! {
            const _: () = assert!(
                std::mem::offset_of!(#ty, #field_name) == #offset && size_of::<#field_type>() == #size,
                #message
            );
        });
    }
    Ok(Some((path, ty, stride, alignment)))
}

fn encode_arguments(
    kernel_name: &str,
    kernel: &Kernel,
    variants: &[SlangEntryPointVariant],
    abi: &SlangEntryPointAbi,
    pipeline_variants: Option<&PipelineVariants>,
    gpu_types: &[&GpuTypes],
    gpu_type_paths: &GpuTypePaths,
    layout_checks: &mut Vec<TokenStream>,
    public: bool,
) -> anyhow::Result<ArgumentEncoding> {
    let mut parameters = Vec::new();
    let mut packing = Vec::new();
    let mut reads = Vec::new();
    let mut writes = Vec::new();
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
        let canonical = canonical_pointee(kernel_name, variants, gpu_types, gpu_type_paths, field, layout_checks)?;
        let (argument_type, bytes) = match (&argument.ty, canonical) {
            (KernelArgumentType::Buffer(access), _) => {
                ensure!(field.size == 8 && field.layout.is_some(), "{kernel_name}: '{name}' is not a device address");
                let declared = if argument.conditional {
                    quote! { #name.clone() }
                } else {
                    quote! { Some(#name.clone()) }
                };
                let reference = match access {
                    KernelBufferAccess::Read => {
                        reads.push(declared);
                        quote! { crate::backends::common::BufferRef }
                    },
                    KernelBufferAccess::ReadWrite => {
                        writes.push(declared);
                        quote! { crate::backends::common::BufferMut }
                    },
                };
                let argument_type = if public {
                    let resolve = quote! {{
                        let (buffer, range) = #reference::parts(#name);
                        VkBuffer::resolve(buffer, range)
                    }};
                    packing.push(if argument.conditional {
                        quote! { let #name = #name.map(|#name| #resolve); }
                    } else {
                        quote! { let #name = #resolve; }
                    });
                    quote! { impl #reference<Backend = crate::backends::vulkan::Vulkan> }
                } else {
                    quote! { (&std::sync::Arc<VkBuffer>, std::ops::Range<u64>) }
                };
                let address = if argument.conditional {
                    quote! { #name.as_ref().map_or(0, |(buffer, range)| buffer.device_address() + range.start) }
                } else {
                    quote! { (#name.0.device_address() + #name.1.start) }
                };
                (argument_type, quote! { #address.to_ne_bytes() })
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
                let value = word(kernel_name, gpu_type_paths, &name, &ty, &["u32", "i32", "f32", "bool"])?;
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
        let mut condition = host_expression(kernel_name, gpu_type_paths, text)?;
        rewrite_paths_with(&mut condition, |path| {
            device_capability(path).then(|| parse_quote! { crate::backends::vulkan::#path })
        });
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
    abi: &SlangEntryPointAbi,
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
    ensure!(group_sizes.len() == 3, "{kernel_name}: workgroup has more than three dimensions");
    let counts = (0..3)
        .map(|index| match (index < grid.len(), abi.group_size[index]) {
            (true, _) if axis => {
                let size = &group_sizes[index];
                Ok(quote! { __dsl_grid[#index].div_ceil(#size) })
            },
            (true, _) => Ok(quote! { __dsl_grid[#index] }),
            (false, size) if !axis || size == 1 => Ok(quote! { 1 }),
            (false, size) => bail!("{kernel_name}: reflected group size {size} on undispatched axis {index}"),
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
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

fn pipeline_code(
    pipeline_variants: Option<&PipelineVariants>,
    specializations: &[Specialization],
    referenced: &[Ident],
    block_size: usize,
    required_subgroup_size: &TokenStream,
) -> anyhow::Result<PipelineCode> {
    let block_size = u32::try_from(block_size)?;
    let specialization = specializations
        .iter()
        .map(|specialization| {
            let id = specialization.id;
            let value = &specialization.value;
            quote! { (#id, #value) }
        })
        .collect::<Vec<_>>();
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
        None => {
            let key = key(None);
            PipelineCode {
                field: quote! { pipeline: std::sync::Arc<VkComputePipeline> },
                construction: quote! {
                    let pipeline = context.pipelines().get(#key)?;
                    Ok(Self {
                        pipeline,
                        #(#referenced,)*
                    })
                },
                lookup: quote! { &self.pipeline },
            }
        },
        Some(PipelineVariants {
            selector,
            paths,
            id,
        }) => {
            let count = paths.len();
            let indices = 0..count;
            let keys = paths.iter().map(|path| key(Some(quote! { (#id, #path as u32) })));
            PipelineCode {
                field: quote! { pipelines: [std::sync::Arc<VkComputePipeline>; #count] },
                construction: quote! {
                    let pipelines = [#(context.pipelines().get(#keys)?),*];
                    Ok(Self {
                        pipelines,
                        #(#referenced,)*
                    })
                },
                lookup: quote! { match #selector { #(#paths => &self.pipelines[#indices],)* } },
            }
        },
    })
}

// Each variant's portable ABI and, where it stores BF16, the ABI of its native-BF16 module.
fn variant_abis(variants: &[SlangEntryPointVariant]) -> impl Iterator<Item = &SlangEntryPointAbi> {
    variants.iter().flat_map(|variant| once(&variant.abi).chain(variant.native_bf16.iter().map(|(abi, _)| abi)))
}

// Devices with the BF16 type run the module that converts BF16 natively.
fn entry_spirv(
    object: &str,
    native: &Option<(SlangEntryPointAbi, String)>,
) -> TokenStream {
    match native {
        Some((_, native)) => quote! {
            if context.device().physical_device.capabilities.contains(crate::backends::vulkan::VkDeviceCapabilities::BF16_TYPE) {
                include_bytes!(#native) as &[u8]
            } else {
                include_bytes!(#object) as &[u8]
            }
        },
        None => quote! { include_bytes!(#object) as &[u8] },
    }
}

fn select_entry(
    kernel_name: &str,
    generics: &[&KernelParameter],
    first: &SlangEntryPointVariant,
    variants: &[SlangEntryPointVariant],
) -> anyhow::Result<TokenStream> {
    let entry = |variant: &SlangEntryPointVariant| {
        let entry_point = &variant.abi.name;
        let spirv = entry_spirv(&variant.spirv, &variant.native_bf16);
        quote! { (#entry_point, #spirv) }
    };
    if generics.is_empty() {
        return Ok(entry(first));
    }
    let name = |parameter: &&KernelParameter| format_ident!("{}", parameter.name.as_ref());
    let names = generics.iter().map(name).collect::<Vec<_>>();
    let (types, values): (Vec<_>, Vec<_>) =
        generics.iter().partition(|parameter| matches!(parameter.ty, KernelParameterType::Type));
    let types = types.into_iter().map(name);
    let values = values.into_iter().map(|parameter| {
        let value = name(parameter);
        match &parameter.ty {
            KernelParameterType::Value(text) if &**text == "bool" => quote! { u32::from(#value) },
            _ => quote! { #value },
        }
    });
    let entry_arms = variants
        .iter()
        .map(|variant| {
            let patterns = generics
                .iter()
                .zip_eq(&variant.types)
                .map(|(parameter, variant_value)| match &parameter.ty {
                    KernelParameterType::Type => {
                        let data_type = data_type(variant_value)?;
                        Ok(quote! { crate::data_type::DataType::#data_type })
                    },
                    KernelParameterType::Value(text) => match &**text {
                        "u32" => Ok(syn::parse_str::<syn::LitInt>(variant_value)?.into_token_stream()),
                        "bool" => Ok(syn::parse_str::<syn::LitBool>(variant_value)?.into_token_stream()),
                        _ => bail!(
                            "{kernel_name}: value generic '{}' is {text}; entry points are selected by u32 and bool values",
                            parameter.name
                        ),
                    },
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

fn canonical_types<'a>(gpu_types: &[&'a GpuTypes]) -> impl Iterator<Item = &'a GpuType> {
    gpu_types.iter().flat_map(|types| types.files.iter()).flat_map(|file| &file.types)
}

fn canonical_enum<'a>(
    gpu_types: &[&'a GpuTypes],
    short: &str,
) -> Option<&'a GpuTypeEnum> {
    canonical_types(gpu_types).find_map(|candidate| match candidate {
        GpuType::Enum(candidate) if candidate.name.as_ref() == short => Some(candidate),
        _ => None,
    })
}

fn specialization_id(
    kernel_name: &str,
    abi: &SlangEntryPointAbi,
    argument: &str,
) -> anyhow::Result<u32> {
    let constant = specialization_name(kernel_name, argument);
    abi.specialization_ids
        .iter()
        .find_map(|(name, id)| (*name == constant).then_some(*id))
        .with_context(|| format!("{kernel_name}: no specialization constant '{constant}'"))
}

pub fn device_capability(path: &syn::Path) -> bool {
    path.segments.len() == 2 && path.segments[0].ident == "VkDeviceCapabilities"
}

fn host_expression(
    kernel_name: &str,
    gpu_type_paths: &GpuTypePaths,
    text: &str,
) -> anyhow::Result<Expr> {
    let mut expression =
        syn::parse_str::<Expr>(text).with_context(|| format!("{kernel_name}: malformed host expression '{text}'"))?;
    rewrite_paths_with(&mut expression, |path| qualify_enum_path(path, gpu_type_paths));
    Ok(expression)
}

fn word(
    kernel_name: &str,
    gpu_type_paths: &GpuTypePaths,
    name: &Ident,
    ty: &Type,
    scalars: &[&str],
) -> anyhow::Result<TokenStream> {
    let text = ty.to_token_stream().to_string().replace(" :: ", "::");
    match text.as_str() {
        _ if canonical_enum_name(gpu_type_paths, &text).is_some() => Ok(quote! { (#name as u32) }),
        "bool" if scalars.contains(&"bool") => Ok(quote! { u32::from(#name) }),
        scalar if scalars.contains(&scalar) => Ok(quote! { #name }),
        other => bail!("{kernel_name}: unsupported type '{other}' for '{name}'"),
    }
}

fn data_type(slang_type: &str) -> anyhow::Result<Ident> {
    slang2rust(slang_type, &HashMap::new())
        .map(|rust_type| format_ident!("{}", rust_type.to_uppercase()))
        .with_context(|| format!("no DataType for GPU type '{slang_type}'"))
}

fn binding_module(kernel_name: &str) -> Ident {
    let mut module = String::new();
    for (index, character) in kernel_name.chars().enumerate() {
        if character.is_ascii_uppercase() && index > 0 {
            module.push('_');
        }
        module.push(character.to_ascii_lowercase());
    }
    format_ident!("{module}_vulkan_kernel")
}

fn option_inner(ty: &Type) -> Option<&Type> {
    let Type::Path(path) = ty else {
        return None;
    };
    let segment = path.path.segments.iter().exactly_one().ok().filter(|segment| segment.ident == "Option")?;
    let PathArguments::AngleBracketed(arguments) = &segment.arguments else {
        return None;
    };
    match arguments.args.iter().exactly_one().ok()? {
        GenericArgument::Type(inner) => Some(inner),
        _ => None,
    }
}

fn canonical_enum_name<'a>(
    gpu_type_paths: &GpuTypePaths,
    path: &'a str,
) -> Option<&'a str> {
    let (_, short) = path.rsplit_once("::")?;
    (gpu_type_paths.full_path_for(short) == Some(path) && gpu_type_paths.kind_for(short) == Some(GpuTypeKind::Enum))
        .then_some(short)
}

fn find_ident(
    tokens: TokenStream,
    predicate: &impl Fn(&Ident) -> bool,
) -> Option<Ident> {
    tokens.into_iter().find_map(|token| match token {
        TokenTree::Ident(ident) => Some(ident).filter(predicate),
        TokenTree::Group(group) => find_ident(group.stream(), predicate),
        _ => None,
    })
}
