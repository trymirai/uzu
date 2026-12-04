use std::{
    collections::HashMap,
    env, fs,
    path::{Path, PathBuf},
    sync::Arc,
};

use anyhow::Context;
use itertools::{Itertools, izip};
use quote::{format_ident, quote};
use rayon::iter::{IntoParallelIterator, ParallelIterator};
use serde::{Deserialize, Serialize};
use xxhash_rust::xxh3::xxh3_64;

use super::{
    bindgen::bindgen_global,
    toolchain::MetalToolchain,
    wrapper::{KernelWrappers, VariantWrapper, wrappers},
};
use crate::{
    common::{
        caching, codegen::write_tokens, compiler::Compiler, gpu_type_paths::GpuTypePaths, gpu_types::GpuTypes,
        identifiers::KernelPath, kernel::Kernel, sources::source_files,
    },
    debug_log,
    metal::{compression, gpu_types::gpu_type_gen},
};

const MIN_VARIANTS_PER_SHARD: usize = 8;
const MAX_VARIANTS_PER_SHARD: usize = 64;

fn shard_footers(kernel_wrappers: &[KernelWrappers]) -> Vec<String> {
    let total_variants: usize = kernel_wrappers.iter().map(|kernel| kernel.variants.len()).sum();
    let min_shards = total_variants.div_ceil(MAX_VARIANTS_PER_SHARD);
    let ncpu = std::thread::available_parallelism().map(|x| x.get()).unwrap_or(1);
    let num_shards = total_variants.div_ceil(MIN_VARIANTS_PER_SHARD).clamp(min_shards, min_shards.max(ncpu));
    let num_shards = if num_shards >= ncpu {
        num_shards.div_ceil(ncpu) * ncpu
    } else {
        num_shards
    };

    let mut footers = vec![String::new(); num_shards];
    for kernel in kernel_wrappers {
        let mut emit = |index: usize, variants: Vec<&VariantWrapper>| {
            let footer = &mut footers[index];
            footer.push_str(kernel.header.as_deref().unwrap_or(""));
            footer.push_str(&variants.iter().map(|variant| variant.source.as_ref()).join(""));
            footer.push_str(kernel.footer.as_deref().unwrap_or(""));
        };

        if num_shards == 1 {
            emit(0, kernel.variants.iter().collect());
        } else {
            for (index, variants) in kernel
                .variants
                .iter()
                .into_group_map_by(|variant| (xxh3_64(variant.name.as_bytes()) % num_shards as u64) as usize)
                .into_iter()
                .sorted_unstable_by_key(|(index, _)| *index)
            {
                emit(index, variants);
            }
        }
    }
    footers
}

#[derive(Serialize, Deserialize)]
struct Cached {
    cache_key: [u8; blake3::OUT_LEN],
    dependency_hashes: HashMap<String, [u8; blake3::OUT_LEN]>,
    public_kernels: Box<[Kernel]>,
    has_kernels: bool,
}

#[derive(Debug)]
pub struct MetalCompiler {
    source_directory: PathBuf,
    gpu_types_directory: PathBuf,
    output_directory: PathBuf,
    bindgen_file: PathBuf,
    metallib_compressed: bool,
    toolchain: MetalToolchain,
    cache_key: [u8; blake3::OUT_LEN],
    _lock: Option<Arc<fs::File>>,
}

impl MetalCompiler {
    pub fn new() -> anyhow::Result<Self> {
        let source_directory = PathBuf::from(env::var("CARGO_MANIFEST_DIR").context("missing CARGO_MANIFEST_DIR")?)
            .join("src/backends/metal/kernel");
        println!("cargo::rerun-if-changed={}", source_directory.display());

        let gpu_types_directory = source_directory.join("generated");

        let out_dir = PathBuf::from(env::var("OUT_DIR").context("missing OUT_DIR")?);
        let bindgen_file = out_dir.join("metal.rs");
        let modules_cache_path = out_dir.join("metal_modules_cache");

        let metallib_compressed = match env::var("OPT_LEVEL").context("missing OPT_LEVEL")?.as_str() {
            "0" | "1" | "2" => false, // treat opt-level 0/1/2 as debug/test build where size doesn't matter
            _ => true,                // treat everything else (3,s,z) as release build where size matters
        };

        let toolchain =
            MetalToolchain::new(modules_cache_path, gpu_types_directory.clone()).context("cannot create toolchain")?;

        let cache_key = {
            let build_system_hash = caching::build_system_hash().context("cannot get build system hash")?;

            let mut hasher = blake3::Hasher::new();
            hasher.update(build_system_hash.as_bytes());
            hasher.update(toolchain.cache_key());
            hasher.update(&[u8::from(metallib_compressed)]);

            hasher.finalize().into()
        };

        let (output_directory, lock) = caching::shader_output_directory(&out_dir, "metal", &cache_key)?;

        Ok(Self {
            source_directory,
            gpu_types_directory,
            output_directory,
            bindgen_file,
            metallib_compressed,
            toolchain,
            cache_key,
            _lock: lock,
        })
    }

    fn emit_rerun_if_changed_for_dependency(
        &self,
        path: &Path,
    ) {
        if !path.starts_with(&self.source_directory) {
            println!("cargo::rerun-if-changed={}", path.display());
        }
    }

    fn compile(
        &self,
        source_path: PathBuf,
        gpu_type_paths: &GpuTypePaths,
        cache_key: &[u8; blake3::OUT_LEN],
    ) -> anyhow::Result<(KernelPath, Box<[Kernel]>, bool)> {
        let source_path_relative =
            source_path.strip_prefix(&self.source_directory).context("source is not in src_dir")?;
        let source_path_relative_str = source_path_relative.to_str().context("source path is not utf-8")?;
        debug_log!("compile start: {source_path_relative_str}");

        let kernel_path: KernelPath = source_path_relative
            .with_extension("")
            .components()
            .map(|component| component.as_os_str().to_str().unwrap().to_string())
            .collect();

        let output_base_path = self.output_directory.join(source_path_relative).with_extension("");
        fs::create_dir_all(output_base_path.parent().context("cannot get output directory")?)
            .context("cannot create output directory")?;

        let bindgen_file = output_base_path.with_extension("rs");
        let cached_file = output_base_path.with_extension("cached");

        if let Ok(cached_contents) = fs::read(&cached_file)
            && let Ok(cached) = serde_json::from_slice::<Cached>(&cached_contents)
            && cached.cache_key == *cache_key
            && let Ok(resolved_paths) = cached
                .dependency_hashes
                .iter()
                .map(|(stored, hash)| {
                    let resolved = caching::resolve_path(stored)?;
                    let contents = fs::read(&resolved)?;
                    anyhow::ensure!(blake3::hash(&contents).as_bytes() == hash);
                    Ok(resolved)
                })
                .collect::<anyhow::Result<Vec<_>>>()
        {
            for path in &resolved_paths {
                self.emit_rerun_if_changed_for_dependency(path);
            }
            debug_log!("compile cached: {source_path_relative_str}");
            return Ok((kernel_path, cached.public_kernels, cached.has_kernels));
        }

        let (kernel_infos, dependencies) = self
            .toolchain
            .analyze(&source_path)
            .with_context(|| format!("cannot analyze {source_path_relative_str}"))?;

        let dependency_hashes = dependencies
            .into_iter()
            .map(|dependency| {
                let path = Path::new(dependency.as_ref());
                self.emit_rerun_if_changed_for_dependency(path);
                let contents = fs::read(path).with_context(|| format!("cannot read {dependency}"))?;
                Ok((caching::relativize_path(path)?, blake3::hash(&contents).into()))
            })
            .collect::<anyhow::Result<HashMap<String, [u8; blake3::OUT_LEN]>>>()
            .context("cannot hash dependencies")?;

        let mut num_variants = 0;
        let mut num_shards = 0;
        if !kernel_infos.is_empty() {
            let (kernel_wrappers, specialize_indices) =
                wrappers(&kernel_infos, gpu_type_paths).context("cannot generate kernel wrappers")?;

            num_variants = kernel_wrappers.iter().map(|kernel| kernel.variants.len()).sum();
            let footers = shard_footers(&kernel_wrappers);
            num_shards = footers.len();

            let metallib_files: Vec<PathBuf> = match num_shards {
                1 => vec![output_base_path.with_extension("metallib")],
                num_shards => {
                    (0..num_shards).map(|i| output_base_path.with_extension(format!("shard{i}.metallib"))).collect()
                },
            };

            let metallib_maybe_compressed_files: Vec<PathBuf> = metallib_files
                .iter()
                .map(|file| {
                    if self.metallib_compressed {
                        file.with_added_extension("lzfse")
                    } else {
                        file.clone()
                    }
                })
                .collect();

            let compile_outputs: Vec<_> = izip!(&footers, &metallib_files, &metallib_maybe_compressed_files)
                .collect::<Vec<_>>()
                .into_par_iter()
                .map(|(footer, metallib_file, compressed_file)| {
                    let footer_path = metallib_file.with_extension("metal");
                    fs::write(&footer_path, footer)
                        .with_context(|| format!("cannot write generated Metal source {}", footer_path.display()))?;
                    let warnings = self.toolchain.compile(&source_path, &footer_path, metallib_file)?;

                    if self.metallib_compressed {
                        let metallib_source = fs::read(metallib_file)?;
                        fs::write(compressed_file, compression::compress(&metallib_source))?;
                    }

                    anyhow::Ok(warnings)
                })
                .collect::<anyhow::Result<_>>()
                .with_context(|| format!("cannot compile {source_path_relative_str}"))?;

            for warnings in compile_outputs.into_iter().flatten() {
                for line in warnings.lines() {
                    println!("cargo::warning={line}");
                }
            }

            let library_const =
                format_ident!("MTLB_{}", blake3::hash(source_path_relative_str.as_bytes()).to_hex().to_uppercase());
            let metallib_file_strs = metallib_maybe_compressed_files
                .iter()
                .map(|file| {
                    Ok(file
                        .strip_prefix(&self.output_directory)
                        .context("metallib is outside output directory")?
                        .to_str()
                        .context("metallib path is not utf-8")?
                        .replace('\\', "/"))
                })
                .collect::<anyhow::Result<Vec<_>>>()?;

            let bindings = kernel_infos
                .iter()
                .map(|kernel| {
                    super::bindgen::bindgen(
                        kernel,
                        &specialize_indices,
                        gpu_type_paths,
                        &library_const,
                        num_shards,
                        self.metallib_compressed,
                    )
                    .with_context(|| format!("cannot generate bindings for {}", kernel.name))
                })
                .collect::<anyhow::Result<Vec<_>>>()?;

            let tokens = quote! {
                const #library_const: [&[u8]; #num_shards] = [
                    #(include_bytes!(concat!(env!("UZU_METAL_SHADER_DIR"), "/", #metallib_file_strs))),*
                ];

                #(#bindings)*
            };

            write_tokens(tokens, &bindgen_file).context("cannot write bindings")?;
        }

        let public_kernels: Box<[Kernel]> = kernel_infos.iter().filter_map(|kernel| kernel.to_kernel()).collect();
        let has_kernels = !kernel_infos.is_empty();

        let cached = Cached {
            cache_key: *cache_key,
            dependency_hashes,
            public_kernels: public_kernels.clone(),
            has_kernels,
        };
        fs::write(&cached_file, serde_json::to_vec_pretty(&cached).context("cannot serialize cache")?)
            .context("cannot write cache file")?;

        let sharding = if has_kernels {
            format!(" ({num_variants} variants / {num_shards} shards)")
        } else {
            Default::default()
        };
        debug_log!("compile end: {source_path_relative_str}{sharding}");

        Ok((kernel_path, public_kernels, has_kernels))
    }
}

impl Compiler for MetalCompiler {
    fn build(
        &self,
        gpu_types: &GpuTypes,
        gpu_type_paths: &GpuTypePaths,
    ) -> anyhow::Result<HashMap<KernelPath, Box<[Kernel]>>> {
        let private_gpu_types = GpuTypes::scan("metal").context("cannot scan Metal-private gpu types")?;
        let mut gpu_type_paths = gpu_type_paths.clone();
        gpu_type_paths.extend(&private_gpu_types).context("cannot extend Metal GPU type paths")?;
        gpu_type_gen(&self.gpu_types_directory, &[gpu_types, &private_gpu_types])
            .context("cannot generate gpu types")?;

        let cache_key = {
            let mut hasher = blake3::Hasher::new();
            hasher.update(&self.cache_key);
            for path in gpu_type_paths.full_paths().sorted_unstable() {
                hasher.update(path.as_bytes());
                hasher.update(&[0]);
            }
            hasher.finalize().into()
        };

        let metal_sources: Vec<PathBuf> = source_files(&self.source_directory, "metal")?;

        let compiled: Vec<(KernelPath, Box<[Kernel]>, bool)> = metal_sources
            .into_par_iter()
            .map(|path| {
                self.compile(path.clone(), &gpu_type_paths, &cache_key)
                    .with_context(|| format!("cannot compile {}", path.display()))
            })
            .collect::<anyhow::Result<_>>()?;

        let mut kernels_bindgen = compiled
            .iter()
            .filter(|(_path, _kernels, has_kernels)| *has_kernels)
            .map(|(path, kernels, _has_kernels)| {
                (self.output_directory.join(path.join("/")).with_extension("rs"), kernels.as_ref())
            })
            .collect::<Vec<(PathBuf, &[Kernel])>>();
        kernels_bindgen.sort_by(|(a_path, _a_kernels), (b_path, _b_kernels)| a_path.cmp(b_path));

        println!("cargo::rustc-env=UZU_METAL_SHADER_DIR={}", self.output_directory.display());
        let tokens = bindgen_global(&kernels_bindgen).context("cannot generate bindings")?;
        write_tokens(tokens, &self.bindgen_file).context("cannot write bindings")?;

        Ok(compiled.into_iter().map(|(path, kernels, _has_kernels)| (path, kernels)).collect())
    }
}
