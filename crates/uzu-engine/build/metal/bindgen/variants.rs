use std::collections::BTreeSet;

use anyhow::Result;
use proc_macro2::{Span, TokenStream};
use quote::{format_ident, quote};
use syn::{Ident, Type};

use crate::{
    common::{gpu_type_paths::GpuTypePaths, kernel::KernelParameterType},
    metal::{ast::MetalKernelInfo, enum_path_rewrite::rewrite_for_rust},
};

pub struct VariantBind {
    pub parameter_name: Ident,
    pub field_name: Ident,
    parsed_type: Option<Type>,
    pub initializer: Option<TokenStream>,
}

pub fn parse(
    kernel: &MetalKernelInfo,
    gpu_type_paths: &GpuTypePaths,
) -> Result<Vec<VariantBind>> {
    kernel
        .variants
        .as_deref()
        .unwrap_or(&[])
        .iter()
        .map(|variant| {
            let parameter_name = Ident::new(variant.name.as_ref(), Span::call_site());
            let field_name = format_ident!("{}", variant.name.as_ref().to_ascii_lowercase());
            let parsed_type = match &variant.ty {
                KernelParameterType::Type => None,
                KernelParameterType::Value(type_text) => Some(gpu_type_paths.resolve_type(type_text)?),
            };
            Ok(VariantBind {
                parameter_name,
                field_name,
                parsed_type,
                initializer: variant
                    .initializer
                    .as_deref()
                    .map(|expr| rewrite_for_rust(gpu_type_paths, expr))
                    .transpose()?,
            })
        })
        .collect()
}

impl VariantBind {
    fn rust_type(&self) -> TokenStream {
        match &self.parsed_type {
            Some(ty) => quote! { #ty },
            None => quote! { crate::data_type::DataType },
        }
    }

    pub fn constructor_argument(&self) -> Option<TokenStream> {
        if self.initializer.is_some() {
            return None;
        }
        let name = &self.parameter_name;
        let ty = self.rust_type();
        Some(quote! { #[allow(non_snake_case)] #name: #ty })
    }

    pub fn initialize(&self) -> Option<TokenStream> {
        let expr = self.initializer.as_ref()?;
        let name = &self.parameter_name;
        let ty = self.rust_type();
        Some(quote! { #[allow(non_snake_case)] let #name: #ty = #expr; })
    }

    pub fn kernel_format(&self) -> TokenStream {
        let parameter_name = &self.parameter_name;
        match &self.parsed_type {
            None => quote! { #parameter_name.metal_type() },
            Some(_) => quote! { #parameter_name.to_string() },
        }
    }

    pub fn struct_field(
        &self,
        referenced_parameter_names: &BTreeSet<String>,
    ) -> Option<TokenStream> {
        let parsed_type = self.parsed_type.as_ref()?;
        if !referenced_parameter_names.contains(&self.parameter_name.to_string()) {
            return None;
        }
        let field_name = &self.field_name;
        Some(quote! { #field_name: #parsed_type })
    }

    pub fn struct_initializer(
        &self,
        referenced_parameter_names: &BTreeSet<String>,
    ) -> Option<TokenStream> {
        self.parsed_type.as_ref()?;
        if !referenced_parameter_names.contains(&self.parameter_name.to_string()) {
            return None;
        }
        let field_name = &self.field_name;
        let parameter_name = &self.parameter_name;
        Some(quote! { #field_name: #parameter_name })
    }
}
