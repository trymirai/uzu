{
  pkgs,
  benchmarkZig,
  native,
  sources,
  benchmarksPython,
}: let
  source = sources.mlxserve;
  # Apply each submodule's patches in the same order as scripts/build-mlx.sh.
  patchModule = module: ''
    while read -r dir file; do
      if [[ "$dir" == "lib/${module}" ]]; then
        patch -p1 < "${source}/$file"
      fi
    done < ${source}/scripts/build-mlx-patches.txt
  '';
  mlx = native {
    name = "mlx-serve-mlx";
    src = source + "/lib/mlx-src";
    postPatch = patchModule "mlx-src";
    nativeBuildInputs = [pkgs.cmake pkgs.ninja pkgs.zsh pkgs.darwin.DarwinTools];
    buildInputs = [pkgs.fmt];
    cmakeFlags = [
      "-DFETCHCONTENT_FULLY_DISCONNECTED=ON"
      "-DFETCHCONTENT_SOURCE_DIR_METAL_CPP=${sources.metal-cpp}"
      "-DFETCHCONTENT_SOURCE_DIR_JSON=${sources.json}"
      "-DFETCHCONTENT_SOURCE_DIR_GGUFLIB=${sources.gguf}"
      "-DUSE_SYSTEM_FMT=ON"
      "-DBUILD_SHARED_LIBS=ON"
      "-DMLX_BUILD_TESTS=OFF"
      "-DMLX_BUILD_EXAMPLES=OFF"
      "-DCMAKE_OSX_DEPLOYMENT_TARGET=26.2"
    ];
    postInstall = ''strings "$out/lib/mlx.metallib" | grep _nax > /dev/null'';
  };
  mlxc = native {
    name = "mlx-serve-mlx-c";
    src = source + "/lib/mlxc-src";
    postPatch = patchModule "mlxc-src";
    nativeBuildInputs = [pkgs.cmake pkgs.ninja];
    buildInputs = [mlx];
    cmakeFlags = ["-DBUILD_SHARED_LIBS=ON" "-DMLX_C_USE_SYSTEM_MLX=ON" "-DMLX_C_BUILD_EXAMPLES=OFF" "-DCMAKE_OSX_DEPLOYMENT_TARGET=26.2"];
  };
in
  native {
    name = "engine-mlxserve";
    src = source;
    patches = pkgs.lib.filesystem.listFilesRecursive ./patches;
    nativeBuildInputs = [benchmarkZig pkgs.pkg-config pkgs.makeWrapper];
    buildInputs = [pkgs.libwebp mlxc mlx];
    postPatch = ''
      cp ${./src}/* src/
      cp ${./build.zig} build-benchmarks.zig
    '';
    dontSetZigDefaultFlags = true;
    zigBuildFlags = [
      "--build-file"
      "build-benchmarks.zig"
      "-Drelease-tag=${(pkgs.lib.importJSON ../sources.json).mlxserve.rev}"
      "-Doptimize=ReleaseFast"
      "-Dcommon-dir=${../common-cpp/src}"
      "-Dmlx-dir=${mlx}"
      "-Dmlxc-dir=${mlxc}"
    ];
    postFixup = ''
      mkdir "$out/libexec"
      mv "$out/bin/engine-mlxserve" "$out/libexec/engine-mlxserve"
      makeWrapper ${pkgs.bash}/bin/bash "$out/bin/engine-mlxserve" \
        --add-flags ${./run.sh} \
        --set BENCHMARK_MLXSERVE_BINARY "$out/libexec/engine-mlxserve" \
        --set BENCHMARK_MODEL_PYTHON ${benchmarksPython}/bin/python \
        --prefix PATH : ${pkgs.lib.makeBinPath [pkgs.coreutils]}
    '';
  }
