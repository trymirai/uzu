use anyhow::{Context, Result, ensure};
use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{Expr, Ident, Type};

use crate::{
    common::{
        expr_rewrite::rewrite_paths_with,
        gpu_type_paths::GpuTypePaths,
        gpu_types::{GpuType, GpuTypeStruct, GpuTypeStructFieldType, GpuTypeStructParam, GpuTypes},
        kernel::{KernelArgumentType, KernelBufferAccess},
    },
    metal::{
        ast::{MetalArgument, MetalArgumentType, MetalGroupsType, MetalKernelInfo, shared_element_byte_size},
        bindgen::host_expression_rewriter::HostExpressionRewriter,
        enum_path_rewrite::rewrite_for_rust,
    },
};

pub enum ArgumentEmission {
    Buffer(BufferArgument),
    BufferStruct(BufferStructArgument),
    Value(ValueArgument),
    Shared(SharedArgument),
    IndirectDispatch(IndirectDispatchArgument),
}

pub struct BufferStructArgument {
    name: Ident,
    buffer_index: usize,
    rust_type: TokenStream,
    struct_def: GpuTypeStruct,
    condition: Option<ArgumentCondition>,
}

pub struct EncodeArgument {
    pub name: Ident,
    pub rust_type: TokenStream,
}

pub struct BufferArgument {
    name: Ident,
    buffer_index: usize,
    access: KernelBufferAccess,
    condition: Option<ArgumentCondition>,
}

pub struct ValueArgument {
    name: Ident,
    buffer_index: usize,
    shape: ValueShape,
    condition: Option<ArgumentCondition>,
}

enum ValueShape {
    Scalar(Type),
    UnsizedSlice(Type),
    SizedArray {
        element_type: Type,
        size: Expr,
    },
}

struct ArgumentCondition {
    field_name: Ident,
    rust_expression: TokenStream,
}

pub struct SharedArgument {
    condition: Option<ArgumentCondition>,
    threadgroup_index: usize,
    length_expression: TokenStream,
}

pub struct IndirectDispatchArgument;

pub fn parse(
    kernel: &MetalKernelInfo,
    gpu_types: &[&GpuTypes],
    gpu_type_paths: &GpuTypePaths,
    host_expression_rewriter: &mut HostExpressionRewriter,
) -> Result<Vec<ArgumentEmission>> {
    let mut emissions = Vec::new();
    let mut next_buffer_index = 0usize;
    let mut next_threadgroup_index = 0usize;
    let mut indirect_dispatch_emitted = false;

    for argument in kernel.arguments.iter() {
        match &argument.binding_type {
            Some(KernelArgumentType::Buffer(access)) => {
                let buffer = parse_buffer_argument(argument, *access, next_buffer_index, gpu_type_paths)?;
                emissions.push(ArgumentEmission::Buffer(buffer));
                next_buffer_index += 1;
            },
            Some(KernelArgumentType::Value(rust_type_text)) => {
                let emission = parse_value_or_buffer_struct(
                    argument,
                    rust_type_text,
                    next_buffer_index,
                    gpu_types,
                    gpu_type_paths,
                )?;
                emissions.push(emission);
                next_buffer_index += 1;
            },
            None => {},
        }
        match &argument.argument_type {
            MetalArgumentType::DynamicShared(dimensions) => {
                let shared = parse_shared_argument(
                    argument,
                    dimensions,
                    next_threadgroup_index,
                    gpu_type_paths,
                    host_expression_rewriter,
                )?;
                emissions.push(ArgumentEmission::Shared(shared));
                next_threadgroup_index += 1;
            },
            MetalArgumentType::Groups(MetalGroupsType::Indirect) if !indirect_dispatch_emitted => {
                emissions.push(ArgumentEmission::IndirectDispatch(IndirectDispatchArgument));
                indirect_dispatch_emitted = true;
            },
            _ => {},
        }
    }

    ensure!(next_buffer_index <= 31, "requires {next_buffer_index} buffer slots; maximum is 31");

    Ok(emissions)
}

fn parse_shared_argument(
    argument: &MetalArgument,
    dimensions: &str,
    threadgroup_index: usize,
    gpu_type_paths: &GpuTypePaths,
    host_expression_rewriter: &mut HostExpressionRewriter,
) -> Result<SharedArgument> {
    let condition = parse_argument_condition(argument, gpu_type_paths)?;
    let element_size = shared_element_byte_size(&argument.c_type)?;
    let dimension_factors = dimensions
        .split("][")
        .map(|dimension| host_expression_rewriter.rewrite(dimension))
        .collect::<Result<Vec<TokenStream>>>()?;
    let element_count = dimension_factors
        .into_iter()
        .reduce(|left, right| quote! { (#left) * (#right) })
        .expect("split always yields at least one dimension");
    let length_expression = quote! { (((#element_count) as usize) * #element_size).div_ceil(16) * 16 };
    Ok(SharedArgument {
        condition,
        threadgroup_index,
        length_expression,
    })
}

fn parse_buffer_argument(
    argument: &MetalArgument,
    access: KernelBufferAccess,
    buffer_index: usize,
    gpu_type_paths: &GpuTypePaths,
) -> Result<BufferArgument> {
    let name = format_ident!("{}", argument.name.as_ref());
    let condition = parse_argument_condition(argument, gpu_type_paths)?;
    Ok(BufferArgument {
        name,
        buffer_index,
        access,
        condition,
    })
}

fn find_buffer_struct(
    gpu_types: &[&GpuTypes],
    short_name: &str,
) -> Option<GpuTypeStruct> {
    gpu_types.iter().flat_map(|g| g.files.iter()).flat_map(|f| f.types.iter()).find_map(|ty| match ty {
        GpuType::Struct(s) if s.name.as_ref() == short_name && s.has_buffers() => Some(s.clone()),
        _ => None,
    })
}

fn parse_value_or_buffer_struct(
    argument: &MetalArgument,
    rust_type_text: &str,
    buffer_index: usize,
    gpu_types: &[&GpuTypes],
    gpu_type_paths: &GpuTypePaths,
) -> Result<ArgumentEmission> {
    let name = format_ident!("{}", argument.name.as_ref());
    let ty = gpu_type_paths
        .resolve_type(rust_type_text)
        .with_context(|| format!("value rust type `{}` cannot be parsed", rust_type_text))?;
    let condition = parse_argument_condition(argument, gpu_type_paths)?;

    if let Some(struct_def) = find_buffer_struct(gpu_types, rust_type_text) {
        let args = struct_def.params.iter().map(|param| match param {
            GpuTypeStructParam::Lifetime => quote! { '_ },
            GpuTypeStructParam::Backend => quote! { crate::backends::metal::Metal },
            GpuTypeStructParam::BufferView(access) => buffer_view_type(*access),
            GpuTypeStructParam::Buffer => {
                quote! { impl crate::backends::common::GpuBuffer<crate::backends::metal::Metal> }
            },
        });
        let rust_type = if struct_def.params.is_empty() {
            quote! { #ty }
        } else {
            quote! { #ty<#(#args),*> }
        };
        return Ok(ArgumentEmission::BufferStruct(BufferStructArgument {
            name,
            buffer_index,
            rust_type,
            struct_def,
            condition,
        }));
    }

    let shape = match ty {
        Type::Reference(reference) => match *reference.elem {
            Type::Slice(slice) => ValueShape::UnsizedSlice(*slice.elem),
            Type::Array(array) => ValueShape::SizedArray {
                element_type: *array.elem,
                size: array.len,
            },
            _ => anyhow::bail!("unsupported value reference type `{rust_type_text}`"),
        },
        ty => ValueShape::Scalar(ty),
    };
    Ok(ArgumentEmission::Value(ValueArgument {
        name,
        buffer_index,
        shape,
        condition,
    }))
}

fn parse_argument_condition(
    argument: &MetalArgument,
    gpu_type_paths: &GpuTypePaths,
) -> Result<Option<ArgumentCondition>> {
    match argument.condition.as_deref() {
        Some(condition_text) => {
            let field_name = format_ident!("has_{}", argument.name.as_ref());
            let rust_expression = rewrite_for_rust(gpu_type_paths, condition_text).with_context(|| {
                format!("OPTIONAL condition `{}` cannot be parsed as a rust expression", condition_text)
            })?;
            Ok(Some(ArgumentCondition {
                field_name,
                rust_expression,
            }))
        },
        None => Ok(None),
    }
}

impl ArgumentEmission {
    pub fn struct_field(&self) -> Option<TokenStream> {
        let condition = self.condition()?;
        let field_name = &condition.field_name;
        Some(quote! { #field_name: bool })
    }

    pub fn struct_initializer(
        &self,
        kernel: &MetalKernelInfo,
    ) -> Option<TokenStream> {
        let condition = self.condition()?;
        let field_name = &condition.field_name;
        let mut expression: Expr = syn::parse2(condition.rust_expression.clone()).unwrap();
        rewrite_paths_with(&mut expression, |path| {
            let ident = path.get_ident()?;
            kernel
                .arguments
                .iter()
                .any(|argument| {
                    ident == argument.name.as_ref()
                        && matches!(argument.argument_type, MetalArgumentType::Specialize { .. })
                        && argument.condition.is_some()
                })
                .then(|| syn::parse_quote! { #ident.unwrap() })
        });
        Some(quote! { #field_name: #expression })
    }

    pub fn encode_argument(&self) -> Option<EncodeArgument> {
        let (name, rust_type) = match self {
            ArgumentEmission::Buffer(buffer) => (buffer.name.clone(), emit_buffer_argument_type(buffer)),
            ArgumentEmission::BufferStruct(arg) => {
                let ty = &arg.rust_type;
                let rust_type = if arg.condition.is_some() {
                    quote! { Option<#ty> }
                } else {
                    ty.clone()
                };
                (arg.name.clone(), rust_type)
            },
            ArgumentEmission::Value(value) => (value.name.clone(), emit_value_argument_type(value)),
            ArgumentEmission::Shared(_) => return None,
            ArgumentEmission::IndirectDispatch(_) => (
                format_ident!("__dsl_indirect_dispatch_buffer"),
                quote! { impl crate::backends::common::BufferRef<crate::backends::metal::Metal> },
            ),
        };
        Some(EncodeArgument {
            name,
            rust_type,
        })
    }

    pub fn encode_deconstruct(&self) -> Option<TokenStream> {
        match self {
            ArgumentEmission::Buffer(buffer) => {
                let name = &buffer.name;
                Some(if buffer.condition.is_some() {
                    quote! { let #name = #name.map(|#name| #name.parts()); }
                } else {
                    quote! { let #name = #name.parts(); }
                })
            },
            ArgumentEmission::IndirectDispatch(_) => Some(quote! {
                let __dsl_indirect_dispatch_buffer = __dsl_indirect_dispatch_buffer.parts();
            }),
            ArgumentEmission::BufferStruct(arg) => Some(emit_buffer_struct_deconstruct(arg)),
            ArgumentEmission::Value(value) => {
                let value_name = &value.name;
                let buffer_name = format_ident!("__dsl_argument_buffer_{}", value_name);
                let parts_name = format_ident!("__dsl_argument_buffer_parts_{}", value_name);
                let (buffer_size, buffer_copy) = match &value.shape {
                    ValueShape::Scalar(ty) => (
                        quote! { std::mem::size_of::<#ty>() },
                        quote! { #buffer_name.copyin(unsafe { std::slice::from_raw_parts((&raw const #value_name) as *const u8, std::mem::size_of::<#ty>()) }); },
                    ),
                    ValueShape::UnsizedSlice(ty) => (
                        quote! { std::mem::size_of_val::<[#ty]>(#value_name).max(std::mem::size_of::<#ty>()) },
                        quote! {
                            if !#value_name.is_empty() {
                                #buffer_name.copyin(unsafe { std::slice::from_raw_parts(#value_name.as_ptr() as *const u8, std::mem::size_of_val::<[#ty]>(#value_name)) });
                            }
                        },
                    ),
                    ValueShape::SizedArray {
                        element_type,
                        size,
                    } => (
                        quote! { std::mem::size_of::<[#element_type; #size]>() },
                        quote! { #buffer_name.copyin(unsafe { std::slice::from_raw_parts(#value_name.as_ptr() as *const u8, std::mem::size_of::<[#element_type; #size]>()) }); },
                    ),
                };
                Some(if value.condition.is_none() {
                    quote! {
                        let mut #buffer_name = command_buffer.allocate_constant(#buffer_size).unwrap();
                        #buffer_copy
                        let #parts_name = #buffer_name.parts();
                    }
                } else {
                    quote! {
                        let mut #buffer_name;
                        let #parts_name = if let Some(#value_name) = #value_name {
                            #buffer_name = command_buffer.allocate_constant(#buffer_size).unwrap();
                            #buffer_copy
                            Some(#buffer_name.parts())
                        } else {
                            None
                        };
                    }
                })
            },
            ArgumentEmission::Shared(_) => None,
        }
    }

    pub fn encode_accesses(&self) -> Vec<TokenStream> {
        match self {
            ArgumentEmission::Buffer(buffer) => vec![emit_buffer_access(buffer)],
            ArgumentEmission::BufferStruct(arg) => emit_buffer_struct_accesses(arg),
            ArgumentEmission::IndirectDispatch(_) => vec![quote! {
                Some(crate::backends::metal::command_buffer::Access {
                    range: __dsl_indirect_dispatch_buffer.0.gpu_address_subrange(
                        ((__dsl_indirect_dispatch_buffer.1.start)..(__dsl_indirect_dispatch_buffer.1.start + 12)).into(),
                    ),
                    write: false,
                })
            }],
            ArgumentEmission::Value(value) => vec![emit_value_access(value)],
            ArgumentEmission::Shared(_) => Vec::new(),
        }
    }

    pub fn encode_set(&self) -> Option<TokenStream> {
        match self {
            ArgumentEmission::Buffer(buffer) => Some(emit_buffer_set(buffer)),
            ArgumentEmission::BufferStruct(arg) => {
                Some(emit_constant_buffer_set(&arg.name, arg.buffer_index, arg.condition.as_ref()))
            },
            ArgumentEmission::Value(value) => {
                Some(emit_constant_buffer_set(&value.name, value.buffer_index, value.condition.as_ref()))
            },
            ArgumentEmission::Shared(shared) => Some(emit_shared_set(shared)),
            ArgumentEmission::IndirectDispatch(_) => None,
        }
    }

    fn condition(&self) -> Option<&ArgumentCondition> {
        match self {
            ArgumentEmission::Buffer(buffer) => buffer.condition.as_ref(),
            ArgumentEmission::BufferStruct(arg) => arg.condition.as_ref(),
            ArgumentEmission::Value(value) => value.condition.as_ref(),
            ArgumentEmission::Shared(shared) => shared.condition.as_ref(),
            ArgumentEmission::IndirectDispatch(_) => None,
        }
    }
}

fn buffer_view_type(access: KernelBufferAccess) -> TokenStream {
    match access {
        KernelBufferAccess::Read => quote! {
            impl crate::backends::common::BufferRef<crate::backends::metal::Metal>
        },
        KernelBufferAccess::ReadWrite => quote! {
            impl crate::backends::common::BufferMut<crate::backends::metal::Metal>
        },
    }
}

fn emit_buffer_argument_type(buffer: &BufferArgument) -> TokenStream {
    let buffer_argument_type = buffer_view_type(buffer.access);
    if buffer.condition.is_some() {
        quote! { Option<#buffer_argument_type> }
    } else {
        buffer_argument_type
    }
}

fn emit_value_argument_type(value: &ValueArgument) -> TokenStream {
    let base_type = match &value.shape {
        ValueShape::Scalar(element_type) => quote! { #element_type },
        ValueShape::UnsizedSlice(element_type) => quote! { &[#element_type] },
        ValueShape::SizedArray {
            element_type,
            size,
        } => quote! { &[#element_type; #size] },
    };
    if value.condition.is_some() {
        quote! { Option<#base_type> }
    } else {
        base_type
    }
}

fn emit_buffer_access(buffer: &BufferArgument) -> TokenStream {
    let name = &buffer.name;
    let write = matches!(buffer.access, KernelBufferAccess::ReadWrite);
    let access_expression = quote! {
        crate::backends::metal::command_buffer::Access {
            range: #name.0.gpu_address_subrange(#name.1),
            write: #write,
        }
    };
    if buffer.condition.is_some() {
        quote! { #name.as_ref().map(|#name| #access_expression) }
    } else {
        quote! { Some(#access_expression) }
    }
}

fn emit_value_access(value: &ValueArgument) -> TokenStream {
    let parts_name = format_ident!("__dsl_argument_buffer_parts_{}", value.name);
    let access_expression = quote! {
        crate::backends::metal::command_buffer::Access {
            range: #parts_name.0.gpu_address_subrange(#parts_name.1),
            write: false,
        }
    };
    if value.condition.is_some() {
        quote! { #parts_name.as_ref().map(|#parts_name| #access_expression) }
    } else {
        quote! { Some(#access_expression) }
    }
}

fn emit_buffer_set(buffer: &BufferArgument) -> TokenStream {
    let name = &buffer.name;
    let buffer_index = buffer.buffer_index;
    let unconditional_set = quote! {
        let __dsl_addr = command_buffer.retain_and_address(#name.0) + #name.1.start as u64;
        command_buffer.argument_table.set_address(__dsl_addr, #buffer_index);
    };
    match &buffer.condition {
        Some(condition) => {
            let field_name = &condition.field_name;
            quote! {
                assert!(#name.is_some() == self.#field_name);
                if let Some(#name) = #name {
                    #unconditional_set
                }
            }
        },
        None => unconditional_set,
    }
}

fn emit_buffer_struct_deconstruct(arg: &BufferStructArgument) -> TokenStream {
    let value_name = &arg.name;
    let buffer_name = format_ident!("__dsl_argument_buffer_{}", value_name);
    let parts_name = format_ident!("__dsl_argument_buffer_parts_{}", value_name);
    let packed_struct_name = format_ident!("DslPacked{}", arg.buffer_index);

    let mut buffer_ranges = Vec::new();
    let mut packed_fields = Vec::new();
    let mut packed_inits = Vec::new();
    for field in arg.struct_def.fields.iter() {
        let field_ident = format_ident!("{}", field.name.as_ref());
        match &field.ty {
            GpuTypeStructFieldType::Buffer {
                access,
                optional,
                ..
            } => {
                let field_range = format_ident!("__dsl_range_{}_{}", value_name, field_ident);
                let field_ref = if arg.condition.is_some() {
                    quote! { #value_name.as_ref().map(|value| &value.#field_ident) }
                } else {
                    quote! { Some(&#value_name.#field_ident) }
                };
                let field_ref = if *optional {
                    quote! { (#field_ref).and_then(Option::as_ref) }
                } else {
                    field_ref
                };
                let buffer_ref = match access {
                    KernelBufferAccess::Read => quote! { *buffer },
                    KernelBufferAccess::ReadWrite => quote! { crate::backends::common::BufferMut::as_ref(buffer) },
                };
                buffer_ranges.push(quote! {
                    let #field_range = (#field_ref).map(|buffer| {
                        let (buffer, range) = crate::backends::common::BufferRef::parts(#buffer_ref);
                        let base = command_buffer.retain_and_address(buffer);
                        (base + range.start as u64)..(base + range.end as u64)
                    });
                });
                packed_fields.push(quote! { #field_ident: u64 });
                packed_inits.push(quote! {
                    #field_ident: #field_range.as_ref().map_or(0, |range| range.start)
                });
            },
            GpuTypeStructFieldType::Scalar(ty) => {
                let ty_tokens: TokenStream = ty.parse().expect("valid scalar type");
                packed_fields.push(quote! { #field_ident: #ty_tokens });
                packed_inits.push(quote! { #field_ident: #value_name.#field_ident });
            },
            GpuTypeStructFieldType::Array {
                element,
                length,
            } => {
                let elem_tokens: TokenStream = element.parse().expect("valid array element type");
                packed_fields.push(quote! { #field_ident: [#elem_tokens; #length] });
                packed_inits.push(quote! { #field_ident: #value_name.#field_ident });
            },
        }
    }

    let pack_and_copy = quote! {
        #[repr(C)]
        struct #packed_struct_name {
            #(#packed_fields,)*
        }
        let __dsl_packed = #packed_struct_name {
            #(#packed_inits,)*
        };
        let mut #buffer_name = command_buffer.allocate_constant(std::mem::size_of::<#packed_struct_name>()).unwrap();
        #buffer_name.copyin(unsafe {
            std::slice::from_raw_parts((&raw const __dsl_packed) as *const u8, std::mem::size_of::<#packed_struct_name>())
        });
    };

    if arg.condition.is_none() {
        quote! {
            #(#buffer_ranges)*
            #pack_and_copy
            let #parts_name = #buffer_name.parts();
        }
    } else {
        quote! {
            #(#buffer_ranges)*
            let #buffer_name;
            let #parts_name = if let Some(ref #value_name) = #value_name {
                #pack_and_copy
                Some(#buffer_name.parts())
            } else {
                None
            };
        }
    }
}

fn emit_buffer_struct_accesses(arg: &BufferStructArgument) -> Vec<TokenStream> {
    let value_name = &arg.name;
    let parts_name = format_ident!("__dsl_argument_buffer_parts_{}", value_name);
    let const_access = quote! {
        crate::backends::metal::command_buffer::Access {
            range: #parts_name.0.gpu_address_subrange(#parts_name.1),
            write: false,
        }
    };
    let mut accesses = vec![if arg.condition.is_some() {
        quote! { #parts_name.as_ref().map(|#parts_name| #const_access) }
    } else {
        quote! { Some(#const_access) }
    }];

    for field in arg.struct_def.fields.iter() {
        let GpuTypeStructFieldType::Buffer {
            access,
            ..
        } = &field.ty
        else {
            continue;
        };
        let field_ident = format_ident!("{}", field.name.as_ref());
        let write = matches!(access, KernelBufferAccess::ReadWrite);
        let field_range = format_ident!("__dsl_range_{}_{}", value_name, field_ident);
        let expr = quote! {
            #field_range.map(|range| crate::backends::metal::command_buffer::Access {
                range: range.into(),
                write: #write,
            })
        };
        accesses.push(expr);
    }

    accesses
}

fn emit_constant_buffer_set(
    name: &Ident,
    buffer_index: usize,
    condition: Option<&ArgumentCondition>,
) -> TokenStream {
    let parts_name = format_ident!("__dsl_argument_buffer_parts_{}", name);
    let unconditional_set = quote! {
        command_buffer.argument_table.set_address(#parts_name.0.gpu_address() + #parts_name.1.start as u64, #buffer_index);
    };
    match condition {
        Some(condition) => {
            let field_name = &condition.field_name;
            quote! {
                assert!(#parts_name.is_some() == self.#field_name);
                if let Some(#parts_name) = #parts_name {
                    #unconditional_set
                }
            }
        },
        None => unconditional_set,
    }
}

fn emit_shared_set(shared: &SharedArgument) -> TokenStream {
    let threadgroup_index = shared.threadgroup_index;
    let length = &shared.length_expression;
    let bind = quote! {
        command_buffer.compute_encoder.set_threadgroup_memory_length(#length, #threadgroup_index);
    };
    match &shared.condition {
        Some(condition) => {
            let guard = &condition.field_name;
            quote! {
                if self.#guard {
                    #bind
                }
            }
        },
        None => bind,
    }
}

pub fn encode_accesses_call(arguments: &[ArgumentEmission]) -> TokenStream {
    let access_expressions: Vec<TokenStream> =
        arguments.iter().flat_map(|argument| argument.encode_accesses()).collect();
    if access_expressions.is_empty() {
        quote! {}
    } else {
        quote! {
            command_buffer.access(&[#(#access_expressions),*].into_iter().flatten().collect::<Vec<_>>());
        }
    }
}
