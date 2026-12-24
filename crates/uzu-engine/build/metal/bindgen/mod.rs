mod arguments;
mod dispatch;
mod host_expression_rewriter;
mod specialize;
mod trait_wiring;
mod variants;

use anyhow::{Context, Result};
use proc_macro2::TokenStream;
use quote::{format_ident, quote};

use crate::{
    common::{gpu_type_paths::GpuTypePaths, gpu_types::GpuTypes, kernel::Kernel, mangling::dynamic_mangle},
    metal::{
        ast::MetalKernelInfo, bindgen::host_expression_rewriter::HostExpressionRewriter, wrapper::SpecializeBaseIndices,
    },
};

pub fn bindgen(
    kernel: &MetalKernelInfo,
    specialize_indices: &SpecializeBaseIndices,
    gpu_types: &[&GpuTypes],
    gpu_type_paths: &GpuTypePaths,
    library_const: &proc_macro2::Ident,
    num_shards: usize,
    library_compressed: bool,
) -> Result<TokenStream> {
    let kernel_name = kernel.name.as_ref();
    let trait_name = format_ident!("{}Kernel", kernel_name);
    let kernel_struct_name = format_ident!("{}MetalKernel", kernel_name);

    let variant_binds = variants::parse(kernel, gpu_type_paths)?;
    let specialize_emission =
        specialize::parse(kernel, specialize_indices.get(&kernel.name).copied(), kernel_name, gpu_type_paths)?;
    let struct_name = kernel_struct_name;
    let trait_wiring = trait_wiring::build(kernel, &trait_name);
    let mut host_expression_rewriter =
        HostExpressionRewriter::new(&variant_binds, gpu_type_paths, specialize_emission.argument_names(), kernel_name);
    let argument_emissions = arguments::parse(kernel, gpu_types, gpu_type_paths, &mut host_expression_rewriter)?;

    let dispatch_emission = dispatch::parse(kernel, &mut host_expression_rewriter)?;
    let requirement_asserts = kernel
        .requirements
        .iter()
        .map(|requirement| {
            let expression = host_expression_rewriter.rewrite(requirement)?;
            let message = format!("{kernel_name}: {requirement}");
            Ok(quote! { assert!(#expression, "{}", #message); })
        })
        .collect::<Result<Vec<_>>>()?;
    let referenced_parameter_names = host_expression_rewriter.finish();

    let conditional_buffer_fields: Vec<TokenStream> =
        argument_emissions.iter().filter_map(|argument| argument.struct_field()).collect();
    let conditional_buffer_initializers: Vec<TokenStream> =
        argument_emissions.iter().filter_map(|argument| argument.struct_initializer(kernel)).collect();
    let encode_arguments: Vec<_> =
        argument_emissions.iter().filter_map(|argument| argument.encode_argument()).collect();
    let command_buffer_argument = quote! {
        command_buffer: &mut <<crate::backends::metal::Metal as crate::backends::common::Backend>::CommandBuffer as crate::backends::common::CommandBuffer<crate::backends::metal::Metal>>::Encoding
    };
    let encode_argument_definitions = encode_arguments
        .iter()
        .map(|argument| {
            let (name, rust_type) = (&argument.name, &argument.rust_type);
            quote! { #name: #rust_type }
        })
        .chain([command_buffer_argument]);
    let encode_deconstructs: Vec<TokenStream> =
        argument_emissions.iter().filter_map(|argument| argument.encode_deconstruct()).collect();
    let encode_set_calls: Vec<TokenStream> =
        argument_emissions.iter().filter_map(|argument| argument.encode_set()).collect();
    let (encode_before_dispatch, encode_after_dispatch) = if kernel.persistent {
        (quote! { command_buffer.barrier(); }, quote! { command_buffer.barrier(); })
    } else {
        (arguments::encode_accesses_call(&argument_emissions), quote! {})
    };

    let variant_struct_fields: Vec<TokenStream> =
        variant_binds.iter().filter_map(|variant| variant.struct_field(&referenced_parameter_names)).collect();
    let variant_struct_initializers: Vec<TokenStream> =
        variant_binds.iter().filter_map(|variant| variant.struct_initializer(&referenced_parameter_names)).collect();
    let variant_kernel_format: Vec<TokenStream> = variant_binds.iter().map(|variant| variant.kernel_format()).collect();
    let entry_name = dynamic_mangle(kernel_name, variant_kernel_format);

    let specialize_arguments: Vec<TokenStream> = specialize_emission
        .constructor_arguments()
        .map(|argument| {
            let (name, rust_type) = (&argument.name, &argument.rust_type);
            quote! { #name: #rust_type }
        })
        .collect();
    let specialize_initializers = specialize_emission.constructor_initializers();
    let specialization_validation = &specialize_emission.presence_checks;
    let specialize::RetainedSpecializations {
        wrapper_fields: retained_specialization_fields,
        wrapper_initializers: retained_specialization_initializers,
    } = specialize_emission.retain_referenced(&referenced_parameter_names);
    let function_constants_initialization = specialize_emission.function_constants_initialization();
    let function_constants_argument = specialize_emission.function_constants_argument();
    let cache_key = specialize_emission.cache_key();

    let dispatch_code = &dispatch_emission.dispatch_code;
    let empty_dispatch_guards = &dispatch_emission.empty_dispatch_guards;
    let persistent_validation = &dispatch_emission.persistent_validation;

    let library_data = if num_shards == 1 {
        quote! { #library_const[0] }
    } else {
        let num_shards = num_shards as u64;
        quote! { #library_const[(xxhash_rust::xxh3::xxh3_64(entry_name.as_bytes()) % #num_shards) as usize] }
    };

    let trait_implementation_for = &trait_wiring.trait_implementation_for;
    let method_visibility = &trait_wiring.method_visibility;

    let is_persistent = kernel.persistent;
    let variant_arguments = variant_binds.iter().filter_map(|v| v.constructor_argument());
    let variant_initializers = variant_binds.iter().filter_map(|v| v.initialize());
    let kernel_tokens = quote! {
        pub struct #struct_name {
            pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
            #(#conditional_buffer_fields,)*
            #(#variant_struct_fields,)*
            #(#retained_specialization_fields,)*
        }

        #[allow(clippy::style, clippy::complexity, clippy::perf)]
        impl #trait_implementation_for #struct_name {

            #method_visibility fn new(context: &MetalContext #(, #variant_arguments)* #(, #specialize_arguments)*) -> Result<Self, MetalError> {
                #(#variant_initializers)*
                #(#specialize_initializers)*
                #(#specialization_validation)*
                let entry_name = #entry_name;
                #function_constants_initialization
                let pipeline = context.compute_pipeline_state(#library_data, #library_compressed, #cache_key, &entry_name, #function_constants_argument, #is_persistent)?;
                #persistent_validation
                Ok(Self {
                    pipeline
                    #(, #conditional_buffer_initializers)*
                    #(, #variant_struct_initializers)*
                    #(, #retained_specialization_initializers)*
                })
            }

            #method_visibility fn encode(
                &self,
                #(#encode_argument_definitions),*
            ) {
                #(#requirement_asserts)*
                #empty_dispatch_guards
                let command_buffer = &mut *command_buffer.debug_group(#kernel_name);
                #(#encode_deconstructs)*
                #encode_before_dispatch
                command_buffer.compute_encoder.set_compute_pipeline_state(&self.pipeline);
                #(#encode_set_calls)*
                #dispatch_code
                #encode_after_dispatch
            }
        }
    };

    Ok(kernel_tokens)
}

pub fn bindgen_global(kernels: &[(impl AsRef<std::path::Path>, &[Kernel])]) -> Result<TokenStream> {
    let includes = kernels
        .iter()
        .map(|(path, _kernels)| {
            let path = path.as_ref().to_str().context("bindings path is not UTF-8")?;

            anyhow::Ok(quote! {
                include!(#path);
            })
        })
        .collect::<Result<Vec<_>>>()?;

    let associated_types = kernels.iter().flat_map(|(_path, kernels)| kernels.iter()).map(|kernel| {
        let trait_name = format_ident!("{}Kernel", kernel.name.as_ref());
        let struct_name = format_ident!("{}MetalKernel", kernel.name.as_ref());

        quote! {
            type #trait_name = #struct_name;
        }
    });

    let tokens = quote! {
        use metal::{
            MTL4ArgumentTableExt, MTL4ComputeCommandEncoder, MTLComputePipelineState, MTLFunctionConstantValues,
            MTLSize,
        };
        use objc2::{rc::Retained, runtime::ProtocolObject};

        use crate::backends::{
            common::{BufferRef, CommandBufferEncoding, CpuBuffer},
            metal::{
                context::MetalContext,
                error::MetalError,
                metal_extensions::MetalDataTypeExt,
            },
        };

        #(#includes)*

        macro_rules! autogen_kernels {
            () => {
                #(#associated_types)*
            }
        }
    };

    Ok(tokens)
}
