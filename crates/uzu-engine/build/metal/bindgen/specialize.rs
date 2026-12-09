use std::collections::BTreeSet;

use anyhow::{Context, Result};
use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{Ident, Type};

use super::super::{
    ast::{MetalArgumentType, MetalKernelInfo},
    enum_path_rewrite::{gpu_type_kind_for_c_type, rewrite_for_rust},
};
use crate::common::gpu_type_paths::{GpuTypeKind, GpuTypePaths};

enum SpecializeLowering {
    Direct,
    Enum,
    OptionSet,
}

pub struct SpecializeArgument {
    pub name: Ident,
    pub rust_type: Type,
    initializer: Option<TokenStream>,
    function_constant_index: usize,
    lowering: SpecializeLowering,
    optional: bool,
}

pub struct SpecializeEmission {
    arguments: Vec<SpecializeArgument>,
    pub presence_checks: Vec<TokenStream>,
}

pub struct RetainedSpecializations {
    pub wrapper_fields: Vec<TokenStream>,
    pub wrapper_initializers: Vec<TokenStream>,
}

pub fn parse(
    kernel: &MetalKernelInfo,
    base_function_constant_index: Option<usize>,
    kernel_name: &str,
    gpu_type_paths: &GpuTypePaths,
) -> Result<SpecializeEmission> {
    let mut presence_checks = Vec::new();
    let arguments = kernel
        .arguments
        .iter()
        .filter_map(|argument| match &argument.argument_type {
            MetalArgumentType::Specialize {
                ty,
                initializer,
            } => Some((argument, ty, initializer)),
            _ => None,
        })
        .enumerate()
        .map(|(offset, (argument, rust_type_text, initializer))| -> Result<SpecializeArgument> {
            let name = format_ident!("{}", argument.name.as_ref());
            let rust_type = gpu_type_paths.resolve_type(rust_type_text).with_context(|| {
                format!("specialize type `{}` in kernel `{}` cannot be parsed", rust_type_text, kernel_name)
            })?;
            let function_constant_index = base_function_constant_index.unwrap_or(0) + offset;
            let lowering = match gpu_type_kind_for_c_type(gpu_type_paths, &argument.c_type) {
                Some(GpuTypeKind::Enum) => SpecializeLowering::Enum,
                Some(GpuTypeKind::OptionSet) => SpecializeLowering::OptionSet,
                Some(GpuTypeKind::Struct) => anyhow::bail!("cannot specialize struct argument `{name}` in kernel `{kernel_name}`"),
                None => SpecializeLowering::Direct,
            };
            if let Some(condition) = argument.condition.as_deref() {
                let condition = rewrite_for_rust(gpu_type_paths, condition)?;
                presence_checks.push(quote! {
                    assert_eq!(#name.is_some(), #condition, concat!("invalid presence for specialization ", stringify!(#name)));
                });
            }
            Ok(SpecializeArgument {
                name,
                rust_type,
                initializer: initializer.as_deref().map(|expr| rewrite_for_rust(gpu_type_paths, expr)).transpose()?,
                function_constant_index,
                lowering,
                optional: argument.condition.is_some(),
            })
        })
        .collect::<Result<_>>()?;

    Ok(SpecializeEmission {
        arguments,
        presence_checks,
    })
}

impl SpecializeEmission {
    pub fn argument_names(&self) -> Vec<String> {
        self.arguments.iter().map(|argument| argument.name.to_string()).collect()
    }

    pub fn retain_referenced(
        &self,
        referenced: &BTreeSet<String>,
    ) -> RetainedSpecializations {
        let (wrapper_fields, wrapper_initializers) = self
            .arguments
            .iter()
            .filter(|argument| referenced.contains(&argument.name.to_string()))
            .map(|argument| {
                let name = &argument.name;
                let field = format_ident!("specialize_{}", name);
                let rust_type = &argument.rust_type;
                (quote! { #field: #rust_type }, quote! { #field: #name })
            })
            .unzip();

        RetainedSpecializations {
            wrapper_fields,
            wrapper_initializers,
        }
    }

    pub fn constructor_initializers(&self) -> impl Iterator<Item = TokenStream> + '_ {
        self.arguments.iter().filter_map(|argument| {
            let initializer = argument.initializer.as_ref()?;
            let name = &argument.name;
            let ty = &argument.rust_type;
            Some(quote! { let #name: #ty = #initializer; })
        })
    }

    pub fn constructor_arguments(&self) -> impl Iterator<Item = &SpecializeArgument> {
        self.arguments.iter().filter(|argument| argument.initializer.is_none())
    }

    pub fn function_constants_initialization(&self) -> TokenStream {
        if self.arguments.is_empty() {
            return quote! {};
        }
        let value_assignments: Vec<TokenStream> = self
            .arguments
            .iter()
            .map(|argument| {
                let name = &argument.name;
                let index = argument.function_constant_index;
                let assignment = match &argument.lowering {
                    SpecializeLowering::Direct => {
                        quote! { function_constants.set_constant_value(&#name, #index); }
                    },
                    SpecializeLowering::Enum => {
                        quote! { function_constants.set_constant_value(&(#name as u32), #index); }
                    },
                    SpecializeLowering::OptionSet => {
                        quote! { function_constants.set_constant_value(&#name.bits(), #index); }
                    },
                };
                if argument.optional {
                    quote! { if let Some(#name) = #name { #assignment } }
                } else {
                    assignment
                }
            })
            .collect();
        quote! {
            let function_constants = MTLFunctionConstantValues::new();
            #(#value_assignments)*
        }
    }

    pub fn function_constants_argument(&self) -> TokenStream {
        if self.arguments.is_empty() {
            quote! { None }
        } else {
            quote! { Some(&function_constants) }
        }
    }

    pub fn cache_key(&self) -> TokenStream {
        if self.arguments.is_empty() {
            return quote! { &entry_name };
        }
        let argument_names: Vec<&Ident> = self.arguments.iter().map(|argument| &argument.name).collect();
        let format_string = format!("{{}}{}", "_{:?}".repeat(argument_names.len()));
        quote! { &format!(#format_string, &entry_name #(, #argument_names)*) }
    }
}
