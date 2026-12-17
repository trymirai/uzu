use std::collections::BTreeSet;

use anyhow::{Context, Result};
use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::Expr;

use crate::{
    common::{
        expr_rewrite::{qualify_enum_path, rewrite_paths_with},
        gpu_type_paths::GpuTypePaths,
    },
    metal::bindgen::variants::VariantBind,
};

pub struct HostExpressionRewriter<'context> {
    variants: &'context [VariantBind],
    gpu_type_paths: &'context GpuTypePaths,
    specialization_names: Vec<String>,
    referenced_parameter_names: BTreeSet<String>,
    kernel_name: &'context str,
}

impl<'context> HostExpressionRewriter<'context> {
    pub fn new(
        variants: &'context [VariantBind],
        gpu_type_paths: &'context GpuTypePaths,
        specialization_names: Vec<String>,
        kernel_name: &'context str,
    ) -> Self {
        Self {
            variants,
            gpu_type_paths,
            specialization_names,
            referenced_parameter_names: BTreeSet::new(),
            kernel_name,
        }
    }

    pub fn rewrite(
        &mut self,
        expression_text: &str,
    ) -> Result<TokenStream> {
        let mut expression: Expr = syn::parse_str(expression_text).with_context(|| {
            format!("rust expression `{}` in kernel `{}` cannot be parsed", expression_text, self.kernel_name)
        })?;

        let variants = self.variants;
        let gpu_type_paths = self.gpu_type_paths;
        let specialization_names = &self.specialization_names;
        let referenced_parameter_names = &mut self.referenced_parameter_names;
        rewrite_paths_with(&mut expression, |path| {
            if let Some(qualified) = qualify_enum_path(path, gpu_type_paths) {
                return Some(qualified);
            }

            if path.leading_colon.is_some()
                || path.segments.len() != 1
                || !matches!(path.segments[0].arguments, syn::PathArguments::None)
            {
                return None;
            }

            let name = path.segments[0].ident.to_string();
            let field_name = if let Some(variant) = variants.iter().find(|variant| variant.parameter_name == name) {
                variant.field_name.clone()
            } else if specialization_names.contains(&name) {
                format_ident!("specialize_{name}")
            } else if name == "context" {
                return Some(syn::parse_quote! { command_buffer.context() });
            } else {
                return None;
            };
            referenced_parameter_names.insert(name);
            Some(syn::parse_quote! { self.#field_name })
        });

        Ok(quote! { #expression })
    }

    pub fn rewrite_static(
        &self,
        expression_text: &str,
    ) -> Result<TokenStream> {
        let mut expression: Expr = syn::parse_str(expression_text).with_context(|| {
            format!("rust expression `{}` in kernel `{}` cannot be parsed", expression_text, self.kernel_name)
        })?;

        let variants = self.variants;
        let gpu_type_paths = self.gpu_type_paths;
        let specialization_names = &self.specialization_names;
        let mut non_static_ident: Option<String> = None;
        rewrite_paths_with(&mut expression, |path| {
            if let Some(qualified) = qualify_enum_path(path, gpu_type_paths) {
                return Some(qualified);
            }

            if path.leading_colon.is_some()
                || path.segments.len() != 1
                || !matches!(path.segments[0].arguments, syn::PathArguments::None)
            {
                return None;
            }

            let name = path.segments[0].ident.to_string();
            let is_static = variants.iter().any(|variant| variant.parameter_name == name)
                || specialization_names.contains(&name)
                || name == "context";
            if !is_static && non_static_ident.is_none() {
                non_static_ident = Some(name);
            }
            None
        });

        if let Some(ident) = non_static_ident {
            anyhow::bail!(
                "PERSISTENT kernel `{}` dispatch expression `{}` must be static (cannot reference `{}`)",
                self.kernel_name,
                expression_text,
                ident
            );
        }

        Ok(quote! { #expression })
    }

    pub fn finish(self) -> BTreeSet<String> {
        self.referenced_parameter_names
    }
}
